from contextlib import closing
from copy import deepcopy

import pytest

import grace
import grace.training as training
from examples.ci_jobs import DISCOVERY, PROBE, VERIFIED, normalize_jobs
from grace.demo import DOLLARS, fixtures
from grace.menu import MATCH, normalize_menu
from tests.test_guards import standalone
from tests.test_lifecycle import padded


def test_jobs_use_the_same_compiler_and_export(tmp_path):
    with closing(normalize_jobs.bind(db=tmp_path / "jobs", match=("version",))) as fn:
        for pair in DISCOVERY:
            fn.observe(*pair)
        for pair in VERIFIED:
            event = fn.verify(*pair)
        assert event.status == "promoted"
        assert fn(PROBE[0]).model_dump() == PROBE[1]
        assert fn.last.model_calls == 0
        assert "meta" in fn.inspect()["formats"][0]["programs"][0]["expression"]
        out = tmp_path / "jobs.py"
        fn.export(out)
        import json

        assert json.loads(standalone(out, PROBE[0]).stdout) == PROBE[1]
        with pytest.raises(grace.OfflineMiss, match="version"):
            fn({**PROBE[0], "version": 2})


def test_copy_trim_tie_and_misleading_columns():
    def case(i, different=False, padded_key=True):
        raw, expected = padded(i, False)
        row = raw["items"][0]
        if not padded_key:
            row["sku"] = expected["items"][0]["id"] = row["sku"].strip()
        # The decoy is alphabetically earlier than the correct path.
        row["alias"] = "ignore" if different else row["sku"]
        return raw, expected

    with closing(normalize_menu.bind(db=":memory:", match=MATCH)) as fn:
        for i in range(3):
            event = fn.observe(*case(i, padded_key=False))
        assert event.status == "observing" and "ambiguous" in event.reason
        event = fn.observe(*case(4))
        assert "ambiguous" in event.reason
        with pytest.raises(grace.EvidenceError):
            fn.verify(*case(5, True))
        assert fn.observe(*case(5, True)).status == "shadow"
        fn.verify(*case(6, True))
        assert fn.verify(*case(7, True)).status == "promoted"
        raw, answer = case(8, True)
        assert fn(raw).model_dump() == answer
        tree = fn.inspect()["formats"][0]["programs"][0]["tree"]
        assert tree["body"]["fields"]["items"]["item"]["fields"]["id"] == {
            "op": "read",
            "path": ["sku"],
        }


def test_model_agreement_never_votes_and_holdouts_never_leak(monkeypatch, tmp_path):
    observed = []
    real = training.synthesize

    def spy(guard, output, discovery, limits, operations):
        observed.append(deepcopy(discovery))
        return real(guard, output, discovery, limits, operations)

    monkeypatch.setattr(training, "synthesize", spy)
    policy = grace.Policy(min_verified=3)
    with closing(
        normalize_menu.bind(
            db=tmp_path / "db", match=MATCH, policy=policy, provider=grace.Fixture(fixtures())
        )
    ) as fn:
        for _ in range(3):
            fn(DOLLARS.discovery[0][0])
        assert fn.inspect()["formats"][0]["programs"] == []
        for raw, _ in DOLLARS.discovery[1:]:
            fn(raw)
        for _ in range(10):
            fn(DOLLARS.shadow[0])
        p = fn.inspect()["formats"][0]["programs"][0]
        assert p["status"] == "shadow" and p["passed"] == {"shadow": 10}
        with pytest.raises(grace.GraceError, match="no promoted"):
            fn.export(tmp_path / "should_not_exist.py")
        with (
            closing(normalize_menu.bind(db=tmp_path / "db", match=MATCH, policy=policy)) as offline,
            pytest.raises(grace.OfflineMiss, match="shadow"),
        ):
            offline(DOLLARS.probe[0])
        for case in (*DOLLARS.discovery, DOLLARS.shadow):
            with pytest.raises(grace.EvidenceError, match="fresh"):
                fn.verify(*case)
        for case in DOLLARS.verified:
            assert fn.verify(*case).status == "shadow"
        with pytest.raises(grace.EvidenceError, match="fresh"):
            fn.verify(*DOLLARS.verified[0])
        raw, answer = deepcopy(DOLLARS.verified[0])
        raw["items"][0]["title"] += " "
        with pytest.raises(grace.EvidenceError, match="diverse"):
            fn.verify(raw, answer)
        with pytest.raises(grace.EvidenceError, match="empty"):
            fn.verify({**raw, "items": []}, {"items": []})
        assert fn.verify(*DOLLARS.probe).status == "promoted"
        assert observed == [DOLLARS.discovery]


def test_failed_holdouts_are_regressions_never_discovery(monkeypatch):
    observed = []
    real = training.synthesize

    def spy(guard, output, discovery, limits, operations):
        observed.extend(discovery)
        return real(guard, output, discovery, limits, operations)

    monkeypatch.setattr(training, "synthesize", spy)
    with closing(normalize_menu.bind(db=":memory:", match=MATCH)) as fn:
        for i in range(3):
            fn.observe(*padded(i, True))
        failed = padded(3, False)
        assert fn.verify(*failed).status == "quarantined"
        assert fn.observe(*failed).reason == "duplicate input"
        for i in range(4, 7):
            event = fn.observe(*padded(i, False))
        assert event.status == "shadow"
        assert failed not in observed
        with pytest.raises(grace.EvidenceError, match="fresh"):
            fn.verify(*failed)
        assert fn.verify(*padded(7, False)).status == "shadow"
        assert fn.verify(*padded(8, False)).status == "promoted"
        assert fn(failed[0]).model_dump() == failed[1]


def test_shadow_compares_complete_output_and_serves_teacher():
    raw, expected = deepcopy(DOLLARS.verified[0])
    expected["items"][-1]["name"] = "changed"
    with closing(
        normalize_menu.bind(db=":memory:", match=MATCH, provider=grace.Fixture([(raw, expected)]))
    ) as fn:
        for case in DOLLARS.discovery:
            fn.observe(*case)
        assert fn(raw).model_dump() == expected
        assert fn.last.event.status == "quarantined"
        program = fn.inspect()["formats"][0]["programs"][0]
        assert program["counterexamples"][0]["kind"] == "shadow"


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        (grace.Limits(seconds=1e-12), "time limit"),
        (grace.Limits(nodes=6), "size limit"),
        (grace.Limits(paths=2), "path limit"),
        (grace.Limits(rows=3), "row limit"),
    ],
)
def test_search_limits_produce_no_partial_program(limits, reason):
    with closing(
        normalize_menu.bind(db=":memory:", match=MATCH, policy=grace.Policy(limits=limits))
    ) as fn:
        for case in DOLLARS.discovery:
            event = fn.observe(*case)
        assert reason in event.reason and event.status == "observing"
        assert fn.inspect()["formats"][0]["programs"] == []
