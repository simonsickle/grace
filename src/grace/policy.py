"""Objective promotion criteria, independent of task names and provider prompts."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass, field
from typing import Any, Literal

from .errors import EvidenceError
from .language import (
    DEFAULT_OPERATIONS,
    Apply,
    Expr,
    Guard,
    Map,
    Program,
    Read,
    Record,
    cost,
    field_path,
)
from .learn import Limits, Pair
from .portable import OPERATIONS, Document, Path, read, result_type
from .store import digest, dump


@dataclass(frozen=True)
class Policy:
    min_discovery: int = 3
    min_verified: int = 2
    min_field_values: int = 2
    min_shadow: int = 0
    mode: Literal["auto", "shadow", "teacher"] = "auto"
    operations: tuple[str, ...] = DEFAULT_OPERATIONS
    limits: Limits = field(default_factory=Limits)

    def __post_init__(self) -> None:
        if any(
            type(n) is not int or n < 2
            for n in (self.min_discovery, self.min_verified, self.min_field_values)
        ):
            raise ValueError("discovery, verification and field diversity require at least two")
        if self.min_discovery > self.limits.examples:
            raise ValueError("discovery threshold exceeds search limits")
        if type(self.min_shadow) is not int or self.min_shadow < 0:
            raise ValueError("min_shadow must be a nonnegative integer")
        if self.mode not in ("auto", "shadow", "teacher"):
            raise ValueError("unsupported execution mode")
        if (
            not isinstance(self.operations, tuple)
            or len(set(self.operations)) != len(self.operations)
            or len(self.operations) > 32
        ):
            raise ValueError("use a tuple of up to 32 unique operation names or pipelines")
        for pipeline in self.operations:
            names = pipeline.split("|")
            if len(names) > 3 or any(name not in OPERATIONS for name in names):
                raise ValueError("unknown operation or pipeline too long")
            if result_type(OPERATIONS[names[0]].returns, names[1:]) is None:
                raise ValueError("incompatible pipeline types")


def diversity(value: Any) -> str:
    """Repeated or reordered members of a list do not make a new case."""

    def normalize(x: Any) -> Any:
        if isinstance(x, dict):
            return {k: normalize(child) for k, child in x.items()}
        if isinstance(x, list):
            return sorted({dump(normalize(child)) for child in x})
        return x

    return digest(normalize(value))


def record_sets(value: Any) -> dict[tuple[str | None, ...], set[str]]:
    """Identify complete elements at each array path, independently of order."""
    records: dict[tuple[str | None, ...], set[str]] = {}

    def visit(item: Any, path: tuple[str | None, ...]) -> None:
        if isinstance(item, dict):
            for k, v in item.items():
                visit(v, (*path, k))
        elif isinstance(item, list):
            for child in item:
                records.setdefault(path, set()).add(diversity(child))
                visit(child, (*path, None))

    visit(value, ())
    return records


def validate_holdout(db: sqlite3.Connection, fmt: int, answer: Any) -> None:
    def empty(value: Any) -> bool:
        if isinstance(value, list):
            return not value or any(empty(row) for row in value)
        return isinstance(value, dict) and any(empty(x) for x in value.values())

    if empty(answer):
        raise EvidenceError("empty output provides no row evidence")
    if db.execute(
        "SELECT 1 FROM samples WHERE format_id=? AND diversity=?", (fmt, diversity(answer))
    ).fetchone():
        raise EvidenceError("holdout must provide diverse evidence")
    fresh = record_sets(answer)
    if not fresh:
        return
    # A new wrapper around already seen rows isn't independent evidence.
    for case in db.execute("SELECT answer FROM samples WHERE format_id=?", (fmt,)):
        for path, prior in record_sets(json.loads(case["answer"])).items():
            if path in fresh:
                fresh[path].difference_update(prior)
                if not fresh[path]:
                    raise EvidenceError(
                        "holdout must include fresh records for each mapped collection"
                    )


def coverage(tree: Program, guard: Guard, pairs: list[Pair], minimum: int) -> Document:
    """Measure a fixed tree's output variation and exercised transformations.
    No candidate is generated or ranked here.
    """
    columns: Document = {}
    fixed = guard.pinned

    def visit(expr: Expr, cases: list[Pair], src: Path, dest: str) -> None:
        if isinstance(expr, Record):
            for key, child in expr.fields.items():
                visit(child, [(raw, out[key]) for raw, out in cases], src, field_path(dest, key))
            return
        path = expr.path if isinstance(expr, Read) else expr.source.path
        source = (*src, *path)
        projected = [(read(raw, path), out) for raw, out in cases]
        if isinstance(expr, Map):
            rows = [
                pair for inputs, outputs in projected for pair in zip(inputs, outputs, strict=True)
            ]
            visit(expr.item, rows, (*source, None), dest + "[]")
            return
        pinned = source in fixed
        seen = {dump(value) for _, value in projected}
        required = 1 if pinned else minimum
        missing = []
        if isinstance(expr, Apply):
            inputs = [raw for raw, _ in projected]
            for step in expr.steps:
                outputs = [OPERATIONS[step].function(value) for value in inputs]
                if not any(
                    type(x) is not type(y) or x != y for x, y in zip(inputs, outputs, strict=True)
                ):
                    missing.append(step)
                inputs = outputs
        columns[dest or "$"] = {
            "values": len(seen),
            "required": required,
            "pinned": pinned,
            "unexercised": missing,
        }

    visit(tree.body, pairs, (), "")
    return columns


def gaps(columns: Document, phase: str) -> list[str]:
    blockers = []
    for path, entry in columns.items():
        if entry["values"] < entry["required"]:
            blockers.append(
                f"{phase} needs variation at {path} ({entry['values']}/{entry['required']})"
            )
        for name in entry["unexercised"]:
            blockers.append(f"{phase} must exercise {name} at {path}")
    return blockers


def decision(
    db: sqlite3.Connection, program: sqlite3.Row, guard: Guard, policy: Policy
) -> Document:
    """Derive the same promotion decision for the writer and the inspector."""
    tree = Program.model_validate_json(program["tree"])
    pid = program["id"]
    evidence = db.execute(
        """
        SELECT count(DISTINCT CASE WHEN c.kind='shadow' AND c.passed AND s.role='shadow' AND s.current=1
                                   THEN s.fingerprint END) AS shadow,
               count(CASE WHEN c.passed=0 THEN 1 END) AS mismatches
        FROM checks c JOIN samples s ON s.id=c.sample_id WHERE c.program_id=?""",
        (pid,),
    ).fetchone()
    cases = [
        (json.loads(r["raw"]), json.loads(r["answer"]))
        for r in db.execute(
            """SELECT s.raw,s.answer FROM checks c JOIN samples s ON s.id=c.sample_id
           WHERE c.program_id=? AND c.kind='verified' AND c.passed=1""",
            (pid,),
        )
    ]
    columns = coverage(tree, guard, cases, policy.min_field_values)
    discovery = [
        (json.loads(row["raw"]), json.loads(row["answer"]))
        for row in db.execute(
            """SELECT raw,answer FROM samples WHERE format_id=? AND generation=?
           AND role='discovery' ORDER BY id LIMIT ?""",
            (program["format_id"], program["generation"], program["discovery_count"]),
        )
    ]
    observed = coverage(tree, guard, discovery, policy.min_field_values)
    blockers = []
    if program["status"] == "quarantined" or evidence["mismatches"]:
        blockers.append("quarantined")
    if policy.mode != "auto":
        blockers.append(f"{policy.mode}-only policy")
    if len(discovery) < policy.min_discovery:
        blockers.append("missing discovery evidence")
    blockers.extend(gaps(observed, "discovery"))
    if evidence["shadow"] < policy.min_shadow:
        blockers.append(f"shadow {evidence['shadow']}/{policy.min_shadow}")
    if len(cases) < policy.min_verified:
        blockers.append(f"verified {len(cases)}/{policy.min_verified}")
    if cases:
        blockers.extend(gaps(columns, "verification"))
    return {
        "eligible": not blockers,
        "blockers": blockers,
        "verified": len(cases),
        "unique_shadow": evidence["shadow"],
        "nodes": cost(tree.body),
        "coverage": columns,
        "discovery_coverage": observed,
    }
