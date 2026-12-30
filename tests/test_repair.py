"""Repairs follow the same discovery, regression, shadow and holdout gates."""

import json
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Event

import pytest
from pydantic import BaseModel, Field

import grace
from examples.self_healing import CHANGED, FRESH, HOLDOUTS, ORIGINAL, REPAIR, case, count_jobs
from tests.test_guards import standalone


def prepare(db):
    teacher = grace.Fixture(ORIGINAL + CHANGED + REPAIR)
    with closing(count_jobs(db, teacher)) as fn:
        for pair in HOLDOUTS:
            fn.reserve(*pair)
        for payload, expected in ORIGINAL + CHANGED:
            assert fn(payload) == expected
        assert [f["programs"][0]["status"] for f in fn.inspect()["formats"]] == [
            "promoted",
            "promoted",
        ]
    return teacher


def test_auto_repair_is_atomic_uses_fresh_evidence_and_survives_restart(tmp_path, monkeypatch):
    import grace.training as training

    db = tmp_path / "db"
    teacher = prepare(db)
    observed = []
    original = training.synthesize

    def spy(guard, output, pairs, limits, operations):
        observed.extend(pairs)
        return original(guard, output, pairs, limits, operations)

    monkeypatch.setattr(training, "synthesize", spy)
    with closing(count_jobs(db, teacher)) as fn, closing(count_jobs(db)) as reader:
        # Warm the cached plan in another worker.
        assert reader(**CHANGED[-1][0]) == CHANGED[-1][1]
        for pair in FRESH:
            fn.reserve(*pair)
        assert fn(**REPAIR[0][0]) == REPAIR[0][1]
        assert fn.last.route == "teacher" and fn.last.provider_calls == 1
        assert fn.last.event.status == "repairing"
        assert "local execution" in fn.last.reason
        report = reader.inspect()
        old = report["formats"][1]["programs"][0]
        assert old["status"] == "quarantined"
        assert old["counterexamples"][0]["kind"] == "execution"
        assert report["formats"][1]["generation"] == 2
        with pytest.raises(grace.OfflineMiss):
            reader(**CHANGED[-1][0])
        assert reader(unit="jobs", run={"done": 79}) == {"completed": 79}
        assert reader.last.model_calls == 0
        for payload, label in REPAIR[1:3]:
            assert fn(**payload) == label
        # Only the failure and two subsequent discovery inputs reached search.
        assert observed == REPAIR[:3]
        assert fn.last.event.status == "shadow"
        assert fn.inspect()["reserved"] == 0
        assert fn(**REPAIR[3][0]) == REPAIR[3][1]
        assert fn.last.event.status == "promoted"
        p = reader.inspect()["formats"][1]["programs"][1]
        assert p["passed"] == {"regression": 2, "verified": 2, "shadow": 1}
        assert p["expression"] == 'completed = input["run"]["current"]'
        assert reader(**REPAIR[0][0]) == REPAIR[0][1]
        assert reader.last.provider_calls == 0
    with closing(count_jobs(db)) as restart:
        new = case({"current": 52, "legacy": "101"}, 52)
        assert restart(**new[0]) == new[1]
        path = tmp_path / "run.py"
        assert restart.export(path) == 2
        for request, expected in (REPAIR[0], new, ORIGINAL[0]):
            assert json.loads(standalone(path, request).stdout) == expected
        assert "legacy" in path.read_text()  # retained guard
        assert "retired" not in path.read_text()  # no training sample


def test_repair_never_promotes_just_from_another_model_answer(tmp_path):
    db = tmp_path / "unverified"
    teacher = prepare(db)
    with closing(count_jobs(db, teacher)) as fn:
        for raw, expected in REPAIR:
            assert fn(raw) == expected
        p = fn.inspect()["formats"][1]["programs"][-1]
        assert p["status"] == "shadow"
        assert p["passed"] == {"regression": 2, "shadow": 1}
        assert p["decision"]["blockers"] == ["verified 0/2"]
        # Recycling generation one's holdouts does not contribute.
        for pair in HOLDOUTS[2:]:
            assert fn.reserve(*pair).status == "used"
            with pytest.raises(grace.EvidenceError, match="fresh"):
                fn.verify(*pair)
        fn.provider = None
        with pytest.raises(grace.OfflineMiss):
            fn(REPAIR[0][0])
        for pair in FRESH:
            event = fn.verify(*pair)
        assert event.status == "promoted"
        assert fn(REPAIR[0][0]) == REPAIR[0][1]


def test_late_failed_execution_does_not_contaminate_repair(tmp_path):
    db = tmp_path / "race"
    teacher = prepare(db)
    entered = Event()
    release = Event()

    class Slow:
        def infer(self, task, raw):
            entered.set()
            if not release.wait(5):
                raise TimeoutError()
            return REPAIR[1][1]

    with (
        closing(count_jobs(db, Slow())) as slow,
        closing(count_jobs(db, teacher)) as fast,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pending = pool.submit(slow, REPAIR[1][0])
        try:
            assert entered.wait(5)
            assert fast(REPAIR[0][0]) == REPAIR[0][1]
        finally:
            release.set()
        assert pending.result(timeout=5) == REPAIR[1][1]
        report = fast.inspect()
        assert report["formats"][1]["note"] == "discovery 1/3"
        assert report["excluded"] == 1


def test_unsuccessful_retries_do_not_poison_a_working_format(tmp_path, monkeypatch):
    db = tmp_path / "errors"
    prepare(db)
    monkeypatch.setattr("grace.providers.sleep", lambda delay: None)

    class Wrong:
        def infer(self, task, raw):
            return {"completed": "private"}

    with closing(count_jobs(db, Wrong())) as fn:
        before = fn.inspect()
        with pytest.raises(grace.TeacherError):
            fn(REPAIR[0][0])
        assert fn.last.model_calls == 2 and fn.last.route == "error"
        assert fn.inspect() == before
        assert fn(**CHANGED[-1][0]) == CHANGED[-1][1]
        assert fn.last.provider_calls == 0


def test_pydantic_output_failure_retries_and_relearns(tmp_path):
    class Positive(BaseModel):
        total: int = Field(ge=0)

    def sample(x, y, z):
        return {"a": x, "b": y}, {"total": z}

    old = [sample(1, 40, 1), sample(2, 50, 2), sample(3, 60, 3)]
    new = [sample(-1, 7, 7), sample(-2, 8, 8), sample(-3, 9, 9)]
    with closing(
        grace.prompt(
            "Report a nonnegative total.",
            name="total",
            inputs={"a": int, "b": int},
            output=Positive,
            provider=grace.Fixture(old + new),
            db=tmp_path / "positive",
        )
    ) as fn:
        for i in [4, 5]:
            fn.reserve(*sample(i, i, i))
        for raw, label in old:
            assert fn(raw).model_dump() == label
        for i in [10, 11]:
            fn.reserve(*sample(-i, i, i))
        for index, (raw, label) in enumerate(new):
            assert fn(raw).model_dump() == label
            if index == 0:
                assert fn.last.reason == "output validation failed"
                assert fn.last.event.status == "repairing"
        assert fn(a=0, b=72).total == 72
        assert fn.last.route == "local"


def test_holdouts_table_upgrade_retains_old_programs(tmp_path):
    db = tmp_path / "migration"
    prepare(db)
    with closing(sqlite3.connect(db)) as con:
        con.executescript("DROP TABLE holdouts; PRAGMA user_version=1;")
    with closing(count_jobs(db)) as fn:
        assert fn(ORIGINAL[0][0]) == ORIGINAL[0][1]
        assert fn.reserve(*FRESH[0]).status == "reserved"
        assert fn.inspect()["reserved"] == 1


def test_opt_in_audits_are_per_program_persistent_and_never_count_as_verification(tmp_path):
    from grace.report import stats

    db = tmp_path / "audit"
    prepare(db)
    data = [case({"done": n}, n) for n in (70, 71, 72, 73)]
    teacher = grace.Fixture([data[1], (data[3][0], {"completed": 74})])
    template = count_jobs(db)
    with closing(template.bind(provider=teacher, audit_every=2)) as first:
        assert first(data[0][0]) == data[0][1]
        assert first.last.provider_calls == 0
        assert first(**CHANGED[0][0]) == CHANGED[0][1]
        assert first.last.provider_calls == 0
    with closing(template.bind(provider=teacher, audit_every=2)) as second:
        assert second(data[1][0]) == data[1][1]
        assert second.last.provider_calls == 1 and second.last.reason == "scheduled audit"
        snapshot = second.inspect()["formats"][0]["programs"][0]
        assert snapshot["passed"] == {"audit": 1, "shadow": 1, "verified": 2}
        assert snapshot["decision"]["verified"] == 2 and snapshot["decision"]["unique_shadow"] == 1
        assert second(data[2][0]) == data[2][1]
        assert second.last.provider_calls == 0
        with pytest.raises(grace.AuditError):
            second(data[3][0])
        assert second.last.event.status == "quarantined"
        assert second.last.route == "error" and second.last.provider_calls == 1
        failures = second.inspect()["formats"][0]["programs"][0]["counterexamples"]
        assert len(failures) == 1 and failures[0]["kind"] == "audit"
        with second.store.transaction() as con:
            row = stats(con)[0]
            assert row["audits"] == 2 and row["fallbacks"] == 6 and row["errors"] == 1
    with closing(template.bind(audit_every=1)) as offline:
        with pytest.raises(grace.OfflineMiss):
            offline(data[0][0])
        assert offline(**CHANGED[0][0]) == CHANGED[0][1]
        assert offline.last.provider_calls == 0


@pytest.mark.parametrize("invalid", [-1, True, 0.1])
def test_bad_audit_schedule_rejected(invalid):
    with pytest.raises(ValueError):
        count_jobs(":memory:").bind(audit_every=invalid)


def test_invalid_audit_answer_does_not_create_evidence(tmp_path):
    db = tmp_path / "audit-error"
    prepare(db)
    with closing(count_jobs(db).bind(provider=grace.Fixture([]), audit_every=1)) as fn:
        before = fn.inspect()
        with pytest.raises(grace.TeacherError):
            fn(**ORIGINAL[0][0])
        assert fn.inspect() == before
        fn.provider = None
        assert fn(**ORIGINAL[0][0]) == ORIGINAL[0][1]


def test_retry_then_successfully_repair_during_one_request(tmp_path, monkeypatch):
    db = tmp_path / "bad-then-good"
    prepare(db)
    monkeypatch.setattr("grace.providers.sleep", lambda delay: None)

    class Partial:
        attempts = 0

        def infer(self, task, raw):
            self.attempts += 1
            if self.attempts == 1:
                return {"completed": "bad answer"}
            return REPAIR[0][1]

    with closing(count_jobs(db, Partial())) as fn:
        assert fn(**REPAIR[0][0]) == REPAIR[0][1]
        assert fn.last.route == "teacher" and fn.last.model_calls == 2 and fn.last.retries == 1
        assert fn.last.event.status == "repairing"
        current = fn.inspect()["formats"][1]
        assert current["samples"]["custom/discovery"] == 1
        assert current["programs"][0]["status"] == "quarantined"


def test_reserved_counterexample_that_arrives_as_a_request_revokes_program(tmp_path):
    db = tmp_path / "early"
    prepare(db)
    raw, expected = FRESH[1]
    with closing(count_jobs(db)) as fn:
        fn.reserve(raw, expected)
        with pytest.raises(grace.OfflineMiss, match="verified mismatch"):
            fn(raw)
        report = fn.inspect()
        assert report["reserved"] == 0
        retired = report["formats"][1]["programs"][0]
        assert retired["status"] == "quarantined"
        assert retired["counterexamples"][0]["kind"] == "verified"
        assert fn(**ORIGINAL[0][0]) == ORIGINAL[0][1]


def test_late_answer_cannot_override_a_correction(tmp_path):
    db = tmp_path / "late"
    prepare(db)
    raw, truth = REPAIR[0]
    entered = Event()
    release = Event()

    class Wrong:
        def infer(self, task, raw):
            entered.set()
            if not release.wait(5):
                raise TimeoutError()
            return {"completed": 99}

    with (
        closing(count_jobs(db, Wrong())) as slow,
        closing(count_jobs(db)) as operator,
        ThreadPoolExecutor(max_workers=1) as pool,
    ):
        pending = pool.submit(slow, raw)
        try:
            assert entered.wait(5)
            assert operator.correct(raw, truth).status == "quarantined"
            corrected = operator.inspect()
        finally:
            release.set()
        with pytest.raises(grace.EvidenceError, match="trusted label"):
            pending.result(timeout=5)
        assert slow.inspect() == corrected


def test_teacher_cannot_override_a_reserved_answer():
    raw, truth = ORIGINAL[0]
    with closing(count_jobs(":memory:", grace.Fixture([(raw, {"completed": 8})]))) as fn:
        fn.reserve(raw, truth)
        with pytest.raises(grace.EvidenceError, match="trusted label"):
            fn(raw)
        assert fn.last.route == "error" and fn.last.provider_calls == 1
        assert fn.inspect()["reserved"] == 1
        assert fn.inspect()["formats"] == []
