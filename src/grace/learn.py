"""Bounded enumerative synthesis. Only discovery pairs enter this module."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from math import isfinite
from time import monotonic
from typing import Any, NamedTuple

from .language import Apply, Expr, Guard, Map, Program, Read, Record, cost, field_path
from .portable import Path, Refusal, Shape, kind, lower, lower_expr, read, result_type
from .store import dump

Pair = tuple[Any, Any]
Paths = list[tuple[Read, Shape]]


@dataclass(frozen=True)
class Limits:
    seconds: float = 0.2
    nodes: int = 64
    paths: int = 128
    rows: int = 512
    examples: int = 32

    def __post_init__(self) -> None:
        if self.seconds <= 0 or not isfinite(self.seconds):
            raise ValueError("search time must be finite and positive")
        if any(
            type(n) is not int or n < 1 for n in (self.nodes, self.paths, self.rows, self.examples)
        ):
            raise ValueError("search bounds must be positive integers")


class Fit(NamedTuple):
    body: Expr
    tie: str = ""


class _Search:
    """Fit each output independently, tracking ties instead of expanding products."""

    def __init__(self, limits: Limits, operations: tuple[str, ...], guard: Guard) -> None:
        self.pinned = guard.pinned
        self.deadline = monotonic() + limits.seconds
        self.paths = limits.paths
        self.rows = limits.rows
        self.operations = [tuple(op.split("|")) for op in operations]

    def check(self) -> None:
        if monotonic() >= self.deadline:
            raise Refusal("search time limit")

    def leaves(self, shape: Shape, path: tuple[str, ...] = ()) -> Iterator[tuple[Read, Shape]]:
        self.check()
        self.paths -= 1
        if self.paths < 0:
            raise Refusal("path limit")
        if isinstance(shape, dict):
            for key in sorted(shape):
                yield from self.leaves(shape[key], (*path, key))
        else:
            yield Read(path=path), shape

    def choices(self, paths: Paths, dest: str) -> Iterator[Read | Apply]:
        for source, shape in paths:
            if shape == dest:
                yield source
            for steps in self.operations:
                if result_type(shape, steps) == dest:
                    yield Apply(source=source, steps=steps)

    def scalar(
        self, paths: Paths, dest: str, pairs: Sequence[Pair], name: str, scope: Path
    ) -> Fit | None:
        match = None
        matched_path = None
        for expr in sorted(self.choices(paths, dest), key=cost):
            fn = lower_expr(expr.model_dump())
            for raw, answer in pairs:
                self.check()
                try:
                    value = fn(raw)
                except Refusal:
                    break
                if kind(value) != dest or value != answer:
                    break
            else:
                source = expr if isinstance(expr, Read) else expr.source
                absolute = (*scope, *source.path)
                if match is not None:
                    # On a singleton domain two expressions over the same path
                    # that return the same answer are provably interchangeable.
                    if absolute == matched_path and absolute in self.pinned:
                        continue
                    return Fit(match.body, f"ambiguous expressions for {name}")
                match = Fit(expr)
                matched_path = absolute
        return match

    def array(
        self, paths: Paths, child: Shape, pairs: Sequence[Pair], name: str, scope: Path
    ) -> Fit | None:
        match = None
        for source, shape in paths:
            if not isinstance(shape, list):
                continue
            aligned: list[Pair] = []
            for raw, expected in pairs:
                self.check()
                inputs = read(raw, source.path)
                if len(inputs) != len(expected):
                    break
                self.rows -= len(inputs)
                if self.rows < 0:
                    raise Refusal("row limit")
                aligned.extend(zip(inputs, expected, strict=True))
            else:
                if not aligned:
                    continue
                item = self.fit(
                    list(self.leaves(shape[0])),
                    child,
                    aligned,
                    name + "[]",
                    (*scope, *source.path, None),
                )
                if item is None:
                    continue
                if match is not None:
                    return Fit(match.body, f"ambiguous arrays for {name}")
                match = Fit(Map(source=source, item=item.body), item.tie)
        return match

    def fit(
        self, paths: Paths, dest: Shape, pairs: Sequence[Pair], name: str, scope: Path
    ) -> Fit | None:
        self.check()
        if isinstance(dest, str):
            return self.scalar(paths, dest, pairs, name, scope)
        if isinstance(dest, list):
            return self.array(paths, dest[0], pairs, name, scope)
        fields: dict[str, Expr] = {}
        tie = ""
        for key, shape in dest.items():
            column = [(raw, answer[key]) for raw, answer in pairs]
            child = self.fit(paths, shape, column, field_path(name, key), scope)
            if child is None:
                return None
            fields[key] = child.body
            tie = tie or child.tie
        return Fit(Record(fields=fields), tie)


def explainable(
    guard: Guard, output: Shape | None, example: Pair, limits: Limits, operations: tuple[str, ...]
) -> bool:
    """Could the grammar handle this new discovery case at all?

    A partial operation may reject a value the entire grammar cannot express.
    Such misses go to the teacher without retiring a healthy program.
    This check never returns code or grants promotion credit.
    """
    if output is None:
        return False
    search = _Search(limits, operations, guard)
    fit = search.fit(list(search.leaves(guard.shape)), output, [example], "$", ())
    search.check()
    return fit is not None and cost(fit.body) <= limits.nodes


def synthesize(
    guard: Guard,
    output: Shape | None,
    discovery: Sequence[Pair],
    limits: Limits,
    operations: tuple[str, ...],
) -> Program:
    if output is None:
        raise Refusal("output schema outside language")
    if not discovery or len(discovery) > limits.examples:
        raise Refusal("search size limit")
    search = _Search(limits, operations, guard)
    fit = search.fit(list(search.leaves(guard.shape)), output, discovery, "$", ())
    if fit is None:
        raise Refusal("no consistent program")
    if fit.tie:
        raise Refusal(f"{fit.tie}; supply distinguishing examples")
    if cost(fit.body) > limits.nodes:
        raise Refusal("program size limit")
    tree = Program(body=fit.body, output=output)
    tree.check(guard.shape, operations)
    run = lower(tree.model_dump())
    for raw, expected in discovery:
        search.check()
        if dump(run(raw)) != dump(expected):
            raise Refusal("full output mismatch")
    search.check()
    return tree
