import json
from contextlib import closing
from copy import deepcopy

import pytest
from pydantic import BaseModel

import grace
from examples.sensors import DISCOVERY, MATCH, POLICY, PROBE, VERIFIED, normalize_batch
from tests.test_guards import standalone


def teach(fn, discovery, verified):
    for raw, answer in discovery:
        candidate = fn.observe(raw, answer)
    assert candidate.status == "shadow", candidate
    for raw, answer in verified:
        event = fn.verify(raw, answer)
    assert event.status == "promoted", event


def test_nested_inputs_outputs_guards_and_operations(tmp_path):
    db = tmp_path / "state"
    path = tmp_path / "sensors.py"
    with closing(normalize_batch.bind(db=db, match=MATCH, policy=POLICY)) as fn:
        teach(fn, DISCOVERY, VERIFIED)
        p = fn.inspect()["formats"][0]["programs"][0]
        assert p["decision"]["eligible"]
        assert p["decision"]["coverage"]["station.version"]["pinned"]
        assert p["decision"]["coverage"]["channels[].readings[]"]["values"] == 3
        assert "sum_int" in p["expression"] and "lower(trim(" in p["expression"]
        fn.export(path)
    with closing(normalize_batch.bind(db=db, match=MATCH, policy=POLICY)) as fn:
        expected = {
            "station": {"name": "hélio", "version": 2},
            "channels": [{"label": "get", "readings": [23, 0]}, {"label": "send", "readings": [4]}],
            "transmitted_bytes": 16,
        }
        assert fn(PROBE).model_dump() == expected
        assert json.loads(standalone(path, PROBE).stdout) == expected
        mixed = deepcopy(PROBE)
        mixed["streams"][-1]["unit"] = "seconds"
        version = deepcopy(PROBE)
        version["header"]["version"] = 3
        malformed = deepcopy(PROBE)
        malformed["streams"][-1]["data"].append("2.3")
        for bad in [mixed, version, malformed, {**PROBE, "streams": []}]:
            with pytest.raises(grace.OfflineMiss):
                fn(bad)
            assert standalone(path, bad).returncode == 2


@grace.compile
def key(raw: str) -> str:
    """Trim and lowercase a text key."""


NAMES = [
    ("  New ", "new"),
    (" BLUE", "blue"),
    ("  green  ", "green"),
    ("  Rose ", "rose"),
    (" Sky", "sky"),
]


def test_native_scalar_task_and_pipeline_restart(tmp_path):
    policy = grace.Policy(operations=("lower", "trim", "trim|lower"))
    db = tmp_path / "state"
    with closing(key.bind(db=db, policy=policy)) as fn:
        teach(fn, NAMES[:3], NAMES[3:])
        fn.export(tmp_path / "key.py")
    with closing(key.bind(db=db, policy=policy)) as fn:
        assert fn("  ÉCLAIR\t") == "éclair"
        assert fn("  ") == ""
        assert fn.last.provider_calls == 0
        with pytest.raises(grace.OfflineMiss):
            fn(3)
        assert json.loads(standalone(tmp_path / "key.py", "  ÉCLAIR ").stdout) == "éclair"
    with closing(key.bind(db=db)) as fn, pytest.raises(grace.OfflineMiss):
        fn("  ÉCLAIR ")


@grace.compile
def readings(raw: list[str]) -> list[int]:
    """Parse each decimal integer, keeping order."""


def test_lists_of_scalars_and_zero_results(tmp_path):
    cases = [([str(n), str(n + 10)], [n, n + 10]) for n in range(5)]
    with closing(readings.bind(db=":memory:", policy=grace.Policy(operations=("integer",)))) as fn:
        teach(fn, cases[:3], cases[3:])
        assert fn(["0003", "+005", "-1"]) == [3, 5, -1]
        assert fn([]) == []
        with pytest.raises(grace.OfflineMiss, match="integer"):
            fn(["3", "1e5"])
        fn.export(tmp_path / "readings.py")
        assert json.loads(standalone(tmp_path / "readings.py", ["007", "-09"]).stdout) == [7, -9]


class Counts(BaseModel):
    length: int
    total: int
    reversed_flag: bool


@grace.compile
def aggregate(raw: dict) -> Counts:
    """Count elements, sum the integer values, and invert the flag."""


def test_type_directed_aggregate_and_boolean_ops():
    cases = [
        (
            {"numbers": [i + 1] * i, "flag": bool(i % 2)},
            {"length": i, "total": (i + 1) * i, "reversed_flag": not i % 2},
        )
        for i in range(1, 6)
    ]
    with closing(
        aggregate.bind(
            db=":memory:", policy=grace.Policy(operations=("count", "sum_int", "invert"))
        )
    ) as fn:
        teach(fn, cases[:3], cases[3:])
        assert fn({"numbers": [], "flag": False}) == Counts(length=0, total=0, reversed_flag=True)
        with pytest.raises(grace.OfflineMiss):
            fn({"numbers": [1, True], "flag": False})


class Person(BaseModel):
    number: int
    display: str


class Directory(BaseModel):
    people: list[Person]
    tags: list[str]


@grace.compile
def directory(raw: dict) -> Directory:
    """Normalize the people list and separately trim each tag."""


def test_multiple_independent_arrays():
    cases = [
        (
            {"users": [{"uid": i, "title": f" User {i} "}], "labels": [f" tag-{i} "]},
            {"people": [{"number": i, "display": f"User {i}"}], "tags": [f"tag-{i}"]},
        )
        for i in range(5)
    ]
    with closing(directory.bind(db=":memory:")) as fn:
        teach(fn, cases[:3], cases[3:])
        assert fn({"users": [], "labels": [" cat ", " dog "]}).model_dump() == {
            "people": [],
            "tags": ["cat", "dog"],
        }


def test_ambiguity_over_source_arrays_resolves_by_length():
    def example(n, mislead):
        return ({"first": [str(n)], "second": [str(n)] if mislead else [str(n), "44"]}, [n])

    @grace.compile
    def numbers(raw: dict) -> list[int]:
        """Parse the first array."""

    with closing(numbers.bind(db=":memory:", policy=grace.Policy(operations=("integer",)))) as fn:
        for i in range(3):
            event = fn.observe(*example(i, True))
        assert "ambiguous arrays" in event.reason
        assert fn.observe(*example(3, False)).status == "shadow"
        fn.verify(*example(4, False))
        assert fn.verify(*example(5, False)).status == "promoted"
        assert fn({"first": ["0019"], "second": ["42"]}) == [19]


def test_repackaged_scalar_arrays_are_not_fresh_verification():
    with closing(readings.bind(db=":memory:", policy=grace.Policy(operations=("integer",)))) as fn:
        for n in range(3):
            fn.observe([str(n), str(n + 10)], [n, n + 10])
        with pytest.raises(grace.EvidenceError, match="fresh records"):
            fn.verify(["0", "11"], [0, 11])
        fn.verify(["0", "14"], [0, 14])
        assert fn.verify(["14", "21"], [14, 21]).status == "promoted"


def test_scalar_constraints_survive_decoration_and_never_weaken_on_export(tmp_path):
    from typing import Annotated

    from pydantic import Field

    @grace.compile
    def positive(raw: int) -> Annotated[int, Field(gt=0)]:
        """Return the value if positive."""

    with closing(positive.bind(db=":memory:")) as fn:
        assert fn.contract.schema["exclusiveMinimum"] == 0
        with pytest.raises(grace.EvidenceError):
            fn.observe(-1, -1)
        teach(fn, [(1, 1), (2, 2), (3, 3)], [(4, 4), (5, 5)])
        assert fn(9) == 9
        with pytest.raises(grace.OfflineMiss, match="validation"):
            fn(0)
        with pytest.raises(grace.GraceError, match="plain"):
            fn.export(tmp_path / "unsafe.py")


def test_discovery_full_comparison_preserves_negative_zero():
    @grace.compile
    def positive_zero(raw: float) -> float:
        """Replace a negative zero with a positive zero."""

    with closing(positive_zero.bind(db=":memory:")) as fn:
        fn.observe(1.0, 1.0)
        fn.observe(2.0, 2.0)
        event = fn.observe(-0.0, 0.0)
        assert event.status == "observing"
        assert not fn.inspect()["formats"][0]["programs"]
