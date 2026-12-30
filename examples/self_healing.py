"""Run a prompt through schema drift, an execution failure, repair and restart."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import grace

type Pair = tuple[dict[str, Any], dict[str, int]]


def count_jobs(db: Path, provider: grace.Provider | None = None) -> grace.Prompt:
    return grace.prompt(
        "Return the current completed job count. Ignore legacy counts.",
        name="count_jobs",
        inputs={"run": dict, "unit": str},
        output={"completed": int},
        match=("unit",),
        policy=grace.Policy(operations=("integer",), min_shadow=1),
        db=db,
        provider=provider,
    )


def case(run: dict[str, Any], label: int) -> Pair:
    return {"run": run, "unit": "jobs"}, {"completed": label}


ORIGINAL = [
    case({"done": 3}, 3),
    case({"done": 7}, 7),
    case({"done": 10}, 10),
    case({"done": 12}, 12),
]

# Two fields have replaced one. The deliberately fallible synthetic teacher
# mistakes the old counter for the current one. The first holdouts miss this.
CHANGED = [
    case({"legacy": "20", "current": 21}, 20),
    case({"legacy": "22", "current": 23}, 22),
    case({"legacy": "24", "current": 25}, 24),
    case({"legacy": "26", "current": 26}, 26),
]

# The type of the legacy field is unchanged, but integer parsing now fails.
# The teacher supplies good labels on the retried request and later traffic.
REPAIR = [
    case({"legacy": "retired", "current": 30}, 30),
    case({"legacy": "retired", "current": 31}, 31),
    case({"legacy": "retired", "current": 32}, 32),
    case({"legacy": "retired", "current": 33}, 33),
]
HOLDOUTS = [
    case({"done": 15}, 15),
    case({"done": 16}, 16),
    case({"legacy": "27", "current": 27}, 27),
    case({"legacy": "28", "current": 28}, 28),
]
FRESH = [
    case({"legacy": "retired", "current": 40}, 40),
    case({"legacy": "41", "current": 42}, 42),
]


def run(fn: grace.Prompt, phase: str, cases: list[Pair]) -> None:
    for raw, label in cases:
        answer = fn(**raw)
        trace = fn.last
        assert trace is not None and answer == label
        print(
            f"{phase:12} {trace.route:8} calls={trace.provider_calls}  "
            f"{trace.reason} → {trace.event.status}  {trace.event.reason}"
        )


def main() -> None:
    with TemporaryDirectory() as folder:
        db = Path(folder) / "job-history.db"
        teacher = grace.Fixture(ORIGINAL + CHANGED + REPAIR)
        with closing(count_jobs(db, teacher)) as fn:
            for pair in HOLDOUTS:
                fn.reserve(*pair)
            run(fn, "original", ORIGINAL)
            run(fn, "new shape", CHANGED)
            run(fn, "still local", [case({"done": 17}, 17)])
            # Pre-authorize independent checks for the next candidate. Nothing
            # in the request path manually chooses a mapping or triggers repair.
            for pair in FRESH:
                fn.reserve(*pair)
            run(fn, "repair", REPAIR)
            for fmt in fn.inspect()["formats"]:
                for p in fmt["programs"]:
                    print(f"#{p['id']} {p['status']:12} {p['expression']}  {p['passed']}")
        with closing(count_jobs(db)) as offline:
            run(
                offline,
                "restart",
                [
                    case({"done": 43}, 43),
                    case({"legacy": "retired", "current": 44}, 44),
                    case({"legacy": "99", "current": 45}, 45),
                ],
            )


if __name__ == "__main__":
    main()
