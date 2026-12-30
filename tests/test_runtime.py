import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from copy import deepcopy
from threading import Event

import pytest
from pydantic import BaseModel

import grace
from grace.demo import DOLLARS, fixtures
from grace.menu import MATCH, Menu, normalize_menu
from tests.test_guards import standalone
from tests.test_lifecycle import padded, train


class Summary(BaseModel):
    label: str | None


def task(doc, model=Menu):
    def normalize(raw: dict) -> model:
        raise AssertionError("the body should never execute")

    normalize.__doc__ = doc
    return grace.compile(normalize)


def test_revision_includes_schema_docstring_semantics_and_policy(tmp_path):
    path = tmp_path / "db"
    with closing(task("USD").bind(db=path, match=MATCH, provider=grace.Fixture(fixtures()))) as fn:
        train(fn, DOLLARS)
        original = fn.revision
    with closing(task("USD").bind(db=path, match=tuple(reversed(MATCH)))) as same:
        assert same.revision == original
        assert same(DOLLARS.probe[0]).model_dump() == DOLLARS.probe[1]
    for changed in [
        task("EUR").bind(db=path, match=MATCH),
        task("USD", Summary).bind(db=path, match=MATCH),
        task("USD").bind(db=path, match=("unit",)),
        task("USD").bind(db=path, match=MATCH, revision="v2"),
        task("USD").bind(db=path, match=MATCH, policy=grace.Policy(min_verified=4)),
    ]:
        assert changed.revision != original
        with closing(changed), pytest.raises(grace.OfflineMiss):
            changed(DOLLARS.probe[0])


def test_late_shadow_response_never_trains_the_replacement(tmp_path):
    path = tmp_path / "state"
    entered = Event()
    release = Event()

    class Paused:
        def infer(self, task, raw):
            entered.set()
            if not release.wait(timeout=5):
                raise TimeoutError()
            return DOLLARS.shadow[1]

    with (
        closing(normalize_menu.bind(db=path, match=MATCH, provider=Paused())) as slow,
        closing(normalize_menu.bind(db=path, match=MATCH)) as operator,
        ThreadPoolExecutor(max_workers=1) as executor,
    ):
        for case in DOLLARS.discovery:
            slow.observe(*case)
        response = executor.submit(slow, DOLLARS.shadow[0])
        try:
            assert entered.wait(timeout=5)
            assert operator.correct(*padded(90, True)).status == "quarantined"
        finally:
            release.set()
        assert response.result(timeout=5).model_dump() == DOLLARS.shadow[1]
        report = operator.inspect()
        assert report["excluded"] == 1
        assert report["formats"][0]["samples"] == {
            "developer/discovery": 3,
            "developer/correction": 1,
        }
        with pytest.raises(grace.OfflineMiss, match="counterexample"):
            operator(DOLLARS.probe[0])
        assert operator.observe(*padded(100, True)).reason == "discovery 1/3"


def test_guard_failure_calls_teacher_once_and_keeps_old_route(tmp_path):
    raw, answer = deepcopy(DOLLARS.probe)
    raw["items"][0]["price"] = "2.03e0"  # unsupported by exact-cents operator
    new_format = {**DOLLARS.probe[0], "vendor_version": 2}
    teacher = grace.Fixture([*fixtures(), (raw, answer), (new_format, answer)])
    with closing(normalize_menu.bind(db=tmp_path / "db", match=MATCH, provider=teacher)) as fn:
        train(fn, DOLLARS)
        for payload in [raw, new_format]:
            assert fn(payload).model_dump() == answer
            assert fn.last.route == "teacher" and fn.last.provider_calls == 1
        assert fn.inspect()["excluded"] == 1
        assert fn(DOLLARS.probe[0]).model_dump() == answer
        assert fn.last.route == "local"


def test_shadow_empty_list_still_compared():
    empty = {"currency": "USD", "unit": "dollars", "items": []}
    wrong = DOLLARS.probe[1]
    with closing(
        normalize_menu.bind(db=":memory:", match=MATCH, provider=grace.Fixture([(empty, wrong)]))
    ) as fn:
        for case in DOLLARS.discovery:
            fn.observe(*case)
        assert fn(empty).model_dump() == wrong
        assert fn.last.event.status == "quarantined"


def test_unsupported_inputs_are_observed_but_excluded():
    unlabeled = [
        ({"currency": "USD", "unit": "dollars", "items": []}, {"items": []}),
        ({"currency": "USD", "unit": "dollars", "items": [1, "not a number"]}, {"items": []}),
        ({"currency": "USD", "items": [1]}, {"items": []}),
    ]
    with closing(
        normalize_menu.bind(db=":memory:", match=MATCH, provider=grace.Fixture(unlabeled))
    ) as fn:
        for raw, answer in unlabeled:
            assert fn(raw).model_dump() == answer and fn.last.event.status == "teacher only"
        assert fn.inspect()["excluded"] == 3 and fn.inspect()["formats"] == []
        for invalid in [{"invalid": object()}, {"n": float("nan")}, {"str": "\ud800"}, {1: 0}]:
            with pytest.raises(grace.GraceError):
                fn(invalid)
            assert fn.last.provider_calls == 0


def test_outside_language_stays_teacher_only():
    pairs = [({"rows": [{"x": i}]}, {"label": str(i)}) for i in range(4)]
    with closing(
        task("Describe.", Summary).bind(db=":memory:", provider=grace.Fixture(pairs))
    ) as fn:
        for raw, answer in pairs:
            assert fn(raw).model_dump() == answer
        assert fn.last.event.reason == "output schema outside language"
        assert not fn.inspect()["formats"][0]["programs"]


def test_unknown_sqlite_version_does_not_start_or_modify(tmp_path):
    db = tmp_path / "future.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("PRAGMA user_version=999")
    before = db.read_bytes()
    with pytest.raises(ValueError, match="unsupported"):
        normalize_menu.bind(db=db).inspect()
    assert before == db.read_bytes()


def test_strings_in_promoted_paths_are_data_only(tmp_path):
    sentinel = tmp_path / "should-not-exist"
    hostile = f'''x'"]; __import__("pathlib").Path("{sentinel}").touch() #'''

    def renamed(pair):
        raw, answer = deepcopy(pair)
        for row in raw["items"]:
            row[hostile] = row.pop("title")
        return raw, answer

    with closing(normalize_menu.bind(db=":memory:", match=MATCH)) as fn:
        for case in DOLLARS.discovery:
            fn.observe(*renamed(case))
        for case in DOLLARS.verified:
            fn.verify(*renamed(case))
        raw, answer = renamed(DOLLARS.probe)
        assert fn(raw).model_dump() == answer
        path = tmp_path / "standalone.py"
        fn.export(path)
        assert json.loads(standalone(path, raw).stdout) == answer
        assert not sentinel.exists()


def test_invalid_policies_and_contracts():
    with pytest.raises(ValueError):
        grace.Policy(min_verified=0)
    with pytest.raises(ValueError):
        grace.Policy(min_discovery=33)
    with pytest.raises(ValueError):
        grace.Limits(rows=-1)
    with pytest.raises(ValueError):
        grace.Limits(seconds=float("inf"))
    with pytest.raises(TypeError):
        grace.compile(lambda x: x)
    with pytest.raises(TypeError):
        normalize_menu.bind(match="unit")


def test_do_not_modify_an_unrelated_sqlite_file(tmp_path):
    db = tmp_path / "someone-else.db"
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE unrelated (x TEXT)")
    before = db.read_bytes()
    with pytest.raises(ValueError, match="Grace database"):
        normalize_menu.bind(db=db).inspect()
    assert db.read_bytes() == before


def test_adapter_cannot_mutate_caller_contract_or_recorded_input():
    class Mutating:
        def infer(self, task, raw):
            task.schema.clear()
            raw.clear()
            return DOLLARS.discovery[0][1]

    payload = deepcopy(DOLLARS.discovery[0][0])
    with closing(normalize_menu.bind(db=":memory:", match=MATCH, provider=Mutating())) as fn:
        fn(payload)
        assert payload == DOLLARS.discovery[0][0]
        assert fn.contract.schema
        assert fn.inspect()["formats"][0]["guard"]["literals"] == {
            "unit": "dollars",
            "currency": "USD",
        }
