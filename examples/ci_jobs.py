"""Teach an unrelated task with labeled pairs and no model or reference code."""

from contextlib import closing
from typing import Any

from pydantic import BaseModel

import grace


class Job(BaseModel):
    id: str
    label: str
    duration_ms: int
    passed: bool


class Run(BaseModel):
    jobs: list[Job]


@grace.compile
def normalize_jobs(raw: dict[str, Any]) -> Run:
    """Normalize CI jobs in order. Preserve job IDs, durations in milliseconds
    and boolean results. Trim whitespace around the display label."""


type Fields = tuple[str, str, int, bool]


def pair(source: Fields, expected: Fields) -> tuple[dict[str, Any], dict[str, Any]]:
    key, title, time, ok = source
    raw = {
        "version": 1,
        "build": {"steps": [{"meta": {"ref": key, "title": title}, "ms": time, "ok": ok}]},
    }
    answer = {"jobs": [dict(zip(("id", "label", "duration_ms", "passed"), expected, strict=True))]}
    return raw, answer


DISCOVERY = [
    pair((" 01 ", "   lint", 14, True), (" 01 ", "lint", 14, True)),
    pair(("02", "types ", 207, False), ("02", "types", 207, False)),
    pair(("03", "smoke", 1201, True), ("03", "smoke", 1201, True)),
]
VERIFIED = [
    pair(("04", " unit  ", 950, False), ("04", "unit", 950, False)),
    pair((" 05", "  package ", 27, True), (" 05", "package", 27, True)),
]
PROBE = pair(("007", "  集成测试 ", 0, True), ("007", "集成测试", 0, True))


def main() -> None:
    with closing(normalize_jobs.bind(db=":memory:", match=("version",))) as fn:
        for case in DISCOVERY:
            print(fn.observe(*case))
        for case in VERIFIED:
            print(fn.verify(*case))
        print(fn.inspect()["formats"][0]["programs"][0]["expression"])
        print(fn(PROBE[0]).model_dump_json())
        print(fn.last)


if __name__ == "__main__":
    main()
