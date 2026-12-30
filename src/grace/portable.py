"""Trusted execution kernel. Also copied verbatim into standalone exports."""

from __future__ import annotations

import json
import math
import re
from collections.abc import Callable, Iterator, Sequence
from typing import Any, NamedTuple

Document = dict[str, Any]
type Value = str | int | float | bool | list[Value] | dict[str, Value] | None
type Shape = str | list[Shape] | dict[str, Shape]
type Path = tuple[str | None, ...]
Runner = Callable[[Any], Any]
_KINDS = {str: "str", int: "int", bool: "bool", float: "float", type(None): "null"}


class Refusal(ValueError):
    """An assumption failed. No partial result should escape."""


def unique_object(pairs: list[tuple[str, Any]]) -> Document:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise Refusal("duplicate JSON key")
    return obj


def parse(text: str) -> Any:
    return json.loads(text, object_pairs_hook=unique_object)


def kind(value: Any) -> str:
    if type(value) is float and not math.isfinite(value):
        raise Refusal("nonfinite number")
    if type(value) is str:
        try:
            value.encode("utf-8")
        except UnicodeError:
            raise Refusal("invalid Unicode") from None
    try:
        return _KINDS[type(value)]
    except KeyError:
        raise Refusal("expected JSON scalar") from None


def read(value: Any, path: Sequence[str]) -> Any:
    for key in path:
        value = value[key]
    return value


def cents(value: str) -> int:
    # Parse base 10 directly. Neither binary floats nor Decimal context rounding.
    parts = re.fullmatch(r"([+-]?)([0-9]+)(?:\.([0-9]{1,2})0*)?", value)
    if parts is None or len(parts[2]) > 1000:
        raise Refusal("expected exact decimal with no fractional cents")
    return int(parts[1] + parts[2] + (parts[3] or "").ljust(2, "0"))


def integer(value: str) -> int:
    if not re.fullmatch(r"[+-]?[0-9]{1,1000}", value):
        raise Refusal("expected base-10 integer")
    return int(value)


class Operation(NamedTuple):
    accepts: str
    returns: str
    function: Runner


# The single allowlist used by enumeration, static checking, lowering and export.
# This module contains only pure, deterministic standard-library operations.
OPERATIONS = {
    "trim": Operation("str", "str", str.strip),
    "cents": Operation("str", "int", cents),
    "lower": Operation("str", "str", str.lower),
    "upper": Operation("str", "str", str.upper),
    "integer": Operation("str", "int", integer),
    "text": Operation("int", "str", str),
    "length": Operation("str", "int", len),
    "count": Operation("list", "int", len),
    "sum_int": Operation("list[int]", "int", sum),
    "invert": Operation("bool", "bool", lambda x: not x),
}


def result_type(shape: Shape, steps: Sequence[str]) -> str | None:
    for name in steps:
        op = OPERATIONS.get(name)
        if op is None:
            raise Refusal("unknown operation")
        if not (
            shape == op.accepts
            or (isinstance(shape, list) and op.accepts == "list")
            or (shape == ["int"] and op.accepts == "list[int]")
        ):
            return None
        shape = op.returns
    return shape if isinstance(shape, str) else None


def check_shape(shape: Any, value: Any) -> None:
    if isinstance(shape, dict):
        if type(value) is not dict or shape.keys() != value.keys():
            raise Refusal("object fields changed")
        for key, child in shape.items():
            check_shape(child, value[key])
    elif isinstance(shape, list):
        if type(value) is not list:
            raise Refusal("expected array")
        for index, row in enumerate(value):
            try:
                check_shape(shape[0], row)
            except Refusal as exc:
                raise Refusal(f"row[{index}] {exc}") from None
    elif kind(value) != shape:
        raise Refusal(f"field type changed (expected {shape})")


def selector_path(name: str) -> Path:
    if not re.fullmatch(r"(?:\[\]|[^.\[\]\r\n]+)(?:\[\]|\.[^.\[\]\r\n]+)*", name):
        raise Refusal("invalid literal selector")
    return tuple(None if part == "[]" else part for part in re.findall(r"\[\]|[^.\[\]]+", name))


def _literals(value: Any, path: Path) -> Iterator[Any]:
    if not path:
        kind(value)
        yield value
        return
    first, tail = path[0], path[1:]
    if first is None:
        if type(value) is not list:
            raise Refusal("literal path expects array")
        for element in value:
            yield from _literals(element, tail)
    else:
        if type(value) is not dict or first not in value:
            raise Refusal("missing literal")
        yield from _literals(value[first], tail)


def literal(value: Any, selector: str) -> Any:
    matches = _literals(value, selector_path(selector))
    try:
        first = next(matches)
    except StopIteration:
        raise Refusal(f"no literal evidence ({selector})") from None
    if any(type(item) is not type(first) or item != first for item in matches):
        raise Refusal(f"mixed literals ({selector})")
    return first


def check_guard(guard: Document, raw: Any) -> None:
    check_shape(guard["shape"], raw)
    for key, expected in guard["literals"].items():
        if literal(raw, key) != expected:
            raise Refusal(f"literal mismatch ({key})")


def select(guards: Sequence[Document], raw: Any) -> int:
    matches = []
    reason = "no learned format"
    for i, guard in enumerate(guards):
        try:
            check_guard(guard, raw)
        except Refusal as exc:
            if reason in ("no learned format", "object fields changed") or "literal" in str(exc):
                reason = str(exc)
        else:
            matches.append(i)
    if not matches:
        raise Refusal(reason)
    if len(matches) != 1:
        raise Refusal("ambiguous guards")
    return matches[0]


def lower_expr(expr: Document) -> Runner:
    op = expr["op"]
    if op == "read":
        path = expr["path"]
        return lambda value: read(value, path)
    if op == "apply":
        source = lower_expr(expr["source"])
        functions = [OPERATIONS[name].function for name in expr["steps"]]

        def apply(value: Any) -> Any:
            result = source(value)
            for fn in functions:
                result = fn(result)
            return result

        return apply
    if op == "record":
        fields = [(key, lower_expr(child)) for key, child in expr["fields"].items()]
        return lambda value: {key: fn(value) for key, fn in fields}
    if op == "map":
        array = lower_expr(expr["source"])
        item = lower_expr(expr["item"])

        def mapped(value: Any) -> list[Any]:
            results = []
            for index, row in enumerate(array(value)):
                try:
                    results.append(item(row))
                except Refusal as exc:
                    raise Refusal(f"row[{index}] {exc}") from None
            return results

        return mapped
    raise Refusal("unknown operation")


def lower(tree: Document) -> Runner:
    """Bind paths and operations once. Expressions are data, never source."""
    fn = lower_expr(tree["body"])
    output = tree["output"]

    def execute(raw: Any) -> Any:
        result = fn(raw)
        check_shape(output, result)
        return result

    return execute
