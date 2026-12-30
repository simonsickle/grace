"""A prompt, parameter types and output layout are a complete declaration."""

import json
from contextlib import closing

import pytest

import grace
from grace.demo import CENTS, DOLLARS
from grace.menu import Menu
from tests.test_guards import standalone


def declare(db, provider=None, **changes):
    spec = {
        "name": "read_menu",
        "inputs": {"menu": dict, "region": str},
        "output": {"items": [{"id": str, "name": str, "price_cents": int}]},
        "match": ("menu.currency", "menu.unit", "region"),
        "provider": provider,
        "db": db,
        "policy": grace.Policy(min_shadow=1),
    }
    return grace.prompt("Normalize menus. Trim names and keep IDs.", **(spec | changes))


def pair(case):
    raw, answer = case
    return {"menu": raw, "region": "west"}, answer


def teacher():
    return grace.Fixture(
        [pair(case) for batch in (DOLLARS, CENTS) for case in (*batch.discovery, batch.shadow)]
    )


def test_evolving_payload_learns_two_programs_without_handwriting_a_function(tmp_path):
    db = tmp_path / "db"
    with closing(declare(db)) as fn:
        for batch in (DOLLARS, CENTS):
            for case in batch.verified:
                assert fn.reserve(*pair(case)).status == "reserved"
        assert fn.inspect()["formats"] == [] and fn.inspect()["reserved"] == 4
    with closing(declare(db, teacher())) as fn:
        for batch in (DOLLARS, CENTS):
            for case in batch.discovery:
                params, out = pair(case)
                assert fn(**params) == out
                assert fn.last.route == "teacher"
                if batch is CENTS:
                    assert fn(pair(DOLLARS.probe)[0]) == DOLLARS.probe[1]
                    assert fn.last.provider_calls == 0
            current = fn.inspect()["formats"][-1]["programs"][-1]
            assert current["status"] == "shadow"
            assert current["decision"]["verified"] == 2
            assert current["decision"]["blockers"] == ["shadow 0/1"]
            params, out = pair(batch.shadow)
            assert fn(**params) == out
            assert fn.last.route == "teacher" and fn.last.event.status == "promoted"
            assert fn(**pair(batch.probe)[0]) == batch.probe[1]
            assert fn.last.provider_calls == fn.last.model_calls == 0
        assert fn.inspect()["reserved"] == 0
        path = tmp_path / "run.py"
        assert fn.export(path) == 2
        assert "Normalize menus." not in path.read_text()
    with closing(declare(db)) as offline:
        for batch in (DOLLARS, CENTS):
            params, out = pair(batch.probe)
            assert offline(params) == out
            assert json.loads(standalone(path, params).stdout) == out
            bad = {**params, "region": "east"}
            with pytest.raises(grace.OfflineMiss, match="region"):
                offline(bad)
            assert standalone(path, bad).returncode == 2


def test_spec_identity_and_rebinding(tmp_path):
    with closing(declare(tmp_path / "store")) as fn:
        with closing(fn.bind(db=":memory:", match=fn.match, policy=fn.policy)) as rebound:
            assert isinstance(rebound, grace.Prompt)
            assert rebound.revision == fn.revision
        with closing(declare(":memory:", inputs={"region": str, "menu": dict})) as shuffled:
            assert shuffled.revision == fn.revision
        for changed in [
            declare(":memory:", inputs={"region": int, "menu": dict}),
            declare(":memory:", output={"items": [{"name": str}]}),
            declare(":memory:", revision="2026-v2"),
            declare(":memory:", name="other_task"),
            grace.prompt(
                "Another rule.",
                name="read_menu",
                inputs={"menu": dict, "region": str},
                output={"items": [{"id": str, "name": str, "price_cents": int}]},
                match=fn.match,
                policy=fn.policy,
                db=":memory:",
            ),
        ]:
            with closing(changed):
                assert changed.revision != fn.revision


def test_input_validation_precedes_cold_or_local_dispatch():
    class Forbidden:
        calls = 0

        def infer(self, task, raw):
            self.calls += 1
            raise AssertionError(raw)

    adapter = Forbidden()
    with closing(
        grace.prompt(
            "Read the counter.",
            name="count",
            inputs={"rows": [{"n": int}], "unit": str},
            output=int,
            provider=adapter,
            db=":memory:",
        )
    ) as fn:
        for invalid in [
            {"unit": "private"},
            {"rows": [{"n": 1}, {"n": True}], "unit": "private"},
            {"rows": [{"n": "1"}], "unit": "private"},
            {"rows": [{"n": 1, "extra": 2}], "unit": "private"},
            {"rows": [{"n": 1}], "unit": "private", "extra": 0},
            {"rows": [{"n": 1}], "unit": None},
        ]:
            with pytest.raises(grace.InputError) as err:
                fn(**invalid)
            assert "private" not in str(err.value) and "private" not in repr(fn.last)
            assert fn.last.provider_calls == 0
            for label in (fn.verify, fn.observe, fn.correct, fn.reserve):
                with pytest.raises(grace.InputError):
                    label(invalid, 1)
        with pytest.raises(TypeError):
            fn({}, unit="private")
        assert adapter.calls == 0 and not fn.inspect()["formats"]


def test_prompt_can_also_return_a_pydantic_result():
    with closing(declare(":memory:", teacher(), output=Menu)) as fn:
        for case in DOLLARS.verified:
            fn.reserve(*pair(case))
        for case in (*DOLLARS.discovery, DOLLARS.shadow, DOLLARS.probe):
            assert fn(**pair(case)[0]).model_dump() == case[1]
        assert fn.last.route == "local"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"name": "bad name"},
        {"inputs": {}},
        {"inputs": ["foo"]},
        {"inputs": {"text": "str"}},
        {"output": []},
        {"output": {}},
        {"output": [int, str]},
        {"output": {"value": "string"}},
        {"retries": -1},
        {"retries": 4},
        {"retries": True},
    ],
)
def test_invalid_declarations_fail_early(kwargs):
    with pytest.raises((ValueError, TypeError)):
        declare(":memory:", **kwargs)


def test_reserved_pairs_are_durable_and_do_not_supply_discovery_or_duplicate_credit():
    with closing(declare(":memory:", teacher())) as fn:
        holdout = pair(DOLLARS.discovery[0])
        fn.reserve(*holdout)
        fn.reserve(*holdout)
        assert fn.inspect()["reserved"] == 1
        with pytest.raises(grace.EvidenceError, match="reserved"):
            fn.observe(*holdout)
        assert fn(holdout[0]) == holdout[1] and fn.last.event.status == "teacher only"
        assert fn.inspect()["formats"] == []
        with pytest.raises(grace.EvidenceError, match="conflict"):
            fn.reserve(holdout[0], DOLLARS.probe[1])
        fn.observe(*pair(DOLLARS.discovery[1]))
        with pytest.raises(grace.EvidenceError, match="fresh"):
            fn.reserve(*pair(DOLLARS.discovery[1]))


def test_all_reserved_checks_run_before_local_dispatch_including_late_mismatch(tmp_path):
    db = tmp_path / "db"
    with closing(declare(db, teacher(), policy=grace.Policy())) as fn:
        for case in DOLLARS.verified:
            fn.reserve(*pair(case))
        bad, _ = pair(DOLLARS.probe)
        fn.reserve(bad, DOLLARS.discovery[1][1])
        for case in DOLLARS.discovery:
            fn(**pair(case)[0])
        assert fn.last.event.status == "quarantined"
        report = fn.inspect()
        p = report["formats"][0]["programs"][0]
        assert p["passed"] == {"verified": 2} and len(p["counterexamples"]) == 1
        assert report["reserved"] == 0
        assert fn.reserve(*pair(DOLLARS.verified[0])).status == "used"
    with closing(declare(db, policy=grace.Policy())) as fn, pytest.raises(grace.OfflineMiss):
        fn(bad)


def test_literal_keys_and_nested_paths_cannot_share_verification_credit():
    with closing(
        grace.prompt(
            "Report both counters.",
            name="counters",
            inputs={"a": int, "b": int},
            output={"x.y": int, "x": {"y": int}},
            db=":memory:",
        )
    ) as fn:

        def example(a, b):
            return {"a": a, "b": b}, {"x": {"y": a}, "x.y": b}

        for i in range(3):
            fn.observe(*example(i, i + 10))
        for j in (50, 51):
            event = fn.verify(*example(9, j))
        assert event.status == "shadow"
        plan = fn.inspect()["formats"][0]["programs"][0]
        coverage = plan["decision"]["coverage"]
        assert coverage["x.y"]["values"] == 1 and coverage['["x.y"]']["values"] == 2
        assert '["x.y"] = input["b"]' in plan["expression"]
        assert fn.verify(*example(12, 52)).status == "promoted"
