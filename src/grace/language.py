"""Closed expression language, structural schemas and static checks."""

from __future__ import annotations

import json
from typing import Annotated, Any, Literal, get_args, get_origin

from pydantic import BaseModel, ConfigDict, Field

from .portable import (
    Document,
    Path,
    Refusal,
    Shape,
    kind,
    literal,
    read,
    result_type,
    selector_path,
)

ABI = 2
DEFAULT_OPERATIONS = ("trim", "cents")


class Node(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class Read(Node):
    op: Literal["read"] = "read"
    path: tuple[str, ...] = Field(max_length=8)


class Apply(Node):
    op: Literal["apply"] = "apply"
    source: Read
    steps: tuple[str, ...] = Field(min_length=1, max_length=3)


class Record(Node):
    op: Literal["record"] = "record"
    fields: dict[str, Expr] = Field(min_length=1)


class Map(Node):
    op: Literal["map"] = "map"
    source: Read
    item: Expr


Expr = Annotated[Read | Apply | Record | Map, Field(discriminator="op")]
Record.model_rebuild()
Map.model_rebuild()


def cost(expr: Expr) -> int:
    if isinstance(expr, Read):
        return max(1, len(expr.path))
    if isinstance(expr, Apply):
        return len(expr.steps) + cost(expr.source)
    if isinstance(expr, Map):
        return 1 + cost(expr.source) + cost(expr.item)
    return 1 + sum(cost(child) for child in expr.fields.values())


def _type(expr: Expr, scope: Shape, allowed: tuple[str, ...]) -> Shape:
    if isinstance(expr, Record):
        return {name: _type(child, scope, allowed) for name, child in expr.fields.items()}
    source = expr if isinstance(expr, Read) else expr.source
    src: Shape = read(scope, source.path)
    if isinstance(expr, Map):
        if not isinstance(src, list):
            raise Refusal("map requires an array")
        return [_type(expr.item, src[0], allowed)]
    if isinstance(expr, Read):
        if not isinstance(src, str):
            raise Refusal("copy requires a scalar")
        return src
    dest = result_type(src, expr.steps)
    if dest is None or "|".join(expr.steps) not in allowed:
        raise Refusal("invalid or disabled operation")
    return dest


def field_path(parent: str, key: str) -> str:
    """Distinguish nested paths from literal keys containing dots or brackets."""
    if not key.isidentifier():
        return f"{parent}[{json.dumps(key)}]"
    return f"{parent}.{key}" if parent else key


def _show(expr: Expr, scope: str, depth: int) -> str:
    if isinstance(expr, Read):
        return scope + "".join(f"[{json.dumps(key)}]" for key in expr.path)
    if isinstance(expr, Apply):
        shown = _show(expr.source, scope, depth)
        for name in expr.steps:
            shown = f"{name}({shown})"
        return shown
    if isinstance(expr, Map):
        row = "row" if depth == 0 else f"row{depth + 1}"
        return (
            f"map({_show(expr.source, scope, depth)}, {row} -> {_show(expr.item, row, depth + 1)})"
        )
    fields = ", ".join(
        f"{field_path('', k)} = {_show(v, scope, depth)}" for k, v in expr.fields.items()
    )
    return "{" + fields + "}"


class Program(Node):
    abi: Literal[2] = 2
    body: Expr
    output: Shape

    def render(self) -> str:
        shown = _show(self.body, "input", 0)
        return shown[1:-1] if isinstance(self.body, Record) else shown

    def check(self, shape: Shape, allowed: tuple[str, ...]) -> None:
        if _type(self.body, shape, allowed) != self.output:
            raise Refusal("static output type mismatch")


class Guard(Node):
    shape: Shape
    literals: Document

    @property
    def pinned(self) -> set[Path]:
        return {selector_path(key) for key in self.literals}


def shape_of(value: Any, depth: int = 0) -> Shape:
    if depth > 8:
        raise Refusal("input too deep")
    if type(value) is dict:
        if len(value) > 64 or any(type(k) is not str for k in value):
            raise Refusal("unsupported object keys")
        return {key: shape_of(item, depth + 1) for key, item in value.items()}
    if type(value) is list:
        if not value:
            raise Refusal("empty array supplies no row evidence")
        row = shape_of(value[0], depth + 1)
        for other in value[1:]:
            if shape_of(other, depth + 1) != row:
                raise Refusal("mixed row shapes")
        return [row]
    return kind(value)


def describe(raw: Any, match: tuple[str, ...]) -> Guard:
    return Guard(shape=shape_of(raw), literals={key: literal(raw, key) for key in match})


def _plain(model: type[BaseModel]) -> bool:
    """Only export schemas the standard-library kernel can enforce fully."""
    if model.model_config.keys() - {"extra", "frozen", "strict", "title"}:
        return False
    if model.__bases__ != (BaseModel,):
        return False
    d = model.__pydantic_decorators__
    if any(
        (
            d.validators,
            d.field_validators,
            d.root_validators,
            d.field_serializers,
            d.model_serializers,
            d.model_validators,
        )
    ):
        return False
    return not any(
        name in vars(model)
        for name in (
            "__get_pydantic_core_schema__",
            "model_post_init",
            "model_validate",
            "model_dump",
            "__init__",
        )
    )


def signature(annotation: Any, *, portable: bool = False, depth: int = 0) -> Shape | None:
    """Translate required typed results into a finite structural shape."""
    if depth > 8:
        return None
    if get_origin(annotation) is Annotated:
        # The Python binding retains the full annotation for TypeAdapter.
        # A standalone export cannot enforce arbitrary metadata/validators.
        return None if portable else signature(get_args(annotation)[0], depth=depth)
    if annotation in (str, int, bool, float):
        return str(annotation.__name__)
    if get_origin(annotation) is list and get_args(annotation):
        child = signature(get_args(annotation)[0], portable=portable, depth=depth + 1)
        return [child] if child is not None else None
    if getattr(annotation, "__grace_record__", False):
        result: dict[str, Shape] = {}
        for key, value in annotation.__annotations__.items():
            shape = signature(value, portable=portable, depth=depth + 1)
            if shape is None:
                return None
            result[key] = shape
        return result
    if not isinstance(annotation, type) or not issubclass(annotation, BaseModel):
        return None
    if (
        not annotation.model_fields
        or annotation.model_computed_fields
        or annotation.__pydantic_root_model__
    ):
        return None
    if portable and not _plain(annotation):
        return None
    fields: dict[str, Shape] = {}
    for key, field in annotation.model_fields.items():
        if (
            not field.is_required()
            or field.alias
            or field.validation_alias
            or field.serialization_alias
            or field.exclude
            or (portable and field.metadata)
        ):
            return None
        shape = signature(field.annotation, portable=portable, depth=depth + 1)
        if shape is None:
            return None
        fields[key] = shape
    return fields
