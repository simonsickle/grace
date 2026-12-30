"""Turn a developer's named JSON parameters and result layout into a contract."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, TypedDict, get_args, get_origin

from pydantic import BaseModel, ConfigDict, TypeAdapter

from .portable import Document


def _annotation(spec: Any, name: str, *, inputs: bool, depth: int = 0) -> Any:
    """Closed records and homogeneous lists. No source or string annotations."""
    if depth > 8:
        raise TypeError("layout is too deep")
    if isinstance(spec, dict):
        if not spec or len(spec) > 64 or any(type(k) is not str or not k for k in spec):
            raise TypeError("use a nonempty dictionary of up to 64 named fields")
        fields = {
            key: _annotation(value, f"{name}_{i}", inputs=inputs, depth=depth + 1)
            for i, (key, value) in enumerate(sorted(spec.items()))
        }
        # The types are assembled from the developer's declaration, never from
        # model output. TypedDict preserves ordinary dictionaries at the API.
        make_record: Any = TypedDict
        record = make_record(name, fields)
        record.__pydantic_config__ = ConfigDict(extra="forbid", strict=True)
        record.__grace_record__ = True
        return record
    if inputs and spec in (dict, list, dict[str, Any], list[Any]):
        return spec
    if isinstance(spec, list) or get_origin(spec) is list:
        items = spec if isinstance(spec, list) else get_args(spec)
        if len(items) != 1:
            raise TypeError("describe an array with exactly one element type")
        item = _annotation(items[0], name + "Item", inputs=inputs, depth=depth + 1)
        return list[item]  # type: ignore[valid-type]
    if spec in (str, int, float, bool):
        return spec
    if not inputs and isinstance(spec, type) and issubclass(spec, BaseModel):
        return spec
    raise TypeError("expected a scalar type, a record or a homogeneous array layout")


@dataclass(frozen=True)
class Declaration:
    name: str
    instructions: str
    parameters: TypeAdapter[Document]
    output: Any

    @classmethod
    def create(cls, instructions: str, name: str, inputs: Document, output: Any) -> Declaration:
        if not isinstance(instructions, str) or not instructions.strip():
            raise ValueError("a nonempty prompt is required")
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError("use a function name that is a Python identifier")
        if not isinstance(inputs, dict):
            raise TypeError("inputs must be a dictionary of parameter names and types")
        return cls(
            name,
            instructions.strip(),
            TypeAdapter(_annotation(inputs, "Parameters", inputs=True)),
            _annotation(output, "Result", inputs=False),
        )
