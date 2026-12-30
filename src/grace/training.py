"""Evidence lifecycle for a single guarded format. All writes are transactional."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from typing import Any

from .errors import EvidenceError
from .language import Guard, field_path
from .learn import explainable, synthesize
from .policy import Policy, coverage, decision, diversity, gaps, validate_holdout
from .portable import Refusal, Shape, lower
from .store import digest, dump


@dataclass(frozen=True)
class Event:
    status: str
    reason: str
    program_id: int | None = None


def _difference(expected: Any, actual: Any) -> str:
    """Only report an output path, never customer values."""
    if actual is None:
        return " (execution or validation failed)"

    def locate(left: Any, right: Any, path: str) -> str:
        if isinstance(left, dict) and isinstance(right, dict) and left.keys() == right.keys():
            for key, child in left.items():
                if dump(child) != dump(right[key]):
                    return locate(child, right[key], field_path(path, key))
        if isinstance(left, list) and isinstance(right, list) and len(left) == len(right):
            for index, (a, b) in enumerate(zip(left, right, strict=True)):
                if dump(a) != dump(b):
                    return locate(a, b, f"{path}[{index}]")
        return path or "$"

    return " at " + locate(expected, actual, "")


_CONFLICT = "identical input produced conflicting answers; start a corrected revision"


def reserved(db: sqlite3.Connection, revision: str, raw: Any) -> sqlite3.Row | None:
    row: sqlite3.Row | None = db.execute(
        "SELECT * FROM holdouts WHERE revision=? AND fingerprint=?", (revision, digest(raw))
    ).fetchone()
    return row


def conflicts(db: sqlite3.Connection, revision: str, raw: Any, answer: Any) -> bool:
    """An inference racing with a confirmed correction must not return a known wrong answer."""
    key = digest(raw)
    label = db.execute(
        """SELECT answer FROM holdouts WHERE revision=? AND fingerprint=?
           UNION ALL
           SELECT s.answer FROM samples s JOIN formats f ON f.id=s.format_id
           WHERE f.revision=? AND s.fingerprint=? AND s.current=1
           AND s.role IN ('verified','correction') LIMIT 1""",
        (revision, key, revision, key),
    ).fetchone()
    return label is not None and label["answer"] != dump(answer)


def reserve(db: sqlite3.Connection, revision: str, guard: Guard, raw: Any, answer: Any) -> Event:
    """Keep independently sourced labels outside the discovery and request tables."""
    existing = reserved(db, revision, raw)
    if existing:
        if existing["answer"] != dump(answer):
            raise EvidenceError("conflicting reserved answer")
        return Event("reserved", "already reserved")
    seen = db.execute(
        """SELECT s.role,s.answer,s.current FROM samples s JOIN formats f ON f.id=s.format_id
           WHERE f.revision=? AND s.fingerprint=? ORDER BY s.id DESC LIMIT 1""",
        (revision, digest(raw)),
    ).fetchone()
    if seen and seen["role"] == "verified" and seen["current"] and seen["answer"] == dump(answer):
        return Event("used", "already verified, no new credit")
    if (
        seen
        or db.execute(
            "SELECT 1 FROM excluded WHERE revision=? AND fingerprint=?", (revision, digest(raw))
        ).fetchone()
    ):
        raise EvidenceError("holdout must be fresh and never observed")
    db.execute(
        "INSERT INTO holdouts(revision,guard,fingerprint,raw,answer) VALUES (?,?,?,?,?)",
        (revision, dump(guard.model_dump()), digest(raw), dump(raw), dump(answer)),
    )
    return Event("reserved", "withheld until the next candidate freezes")


class Training:
    def __init__(
        self,
        db: sqlite3.Connection,
        revision: str,
        guard: Guard,
        output: Shape | None,
        policy: Policy,
    ) -> None:
        self.db = db
        self.revision = revision
        self.guard = guard
        self.output = output
        self.policy = policy
        args = revision, dump(guard.model_dump())
        db.execute("INSERT OR IGNORE INTO formats(revision,guard) VALUES (?,?)", args)
        fmt = db.execute("SELECT * FROM formats WHERE revision=? AND guard=?", args).fetchone()
        self.id: int = fmt["id"]
        self.note: str = fmt["note"]
        self.generation: int = fmt["generation"]
        self.program: sqlite3.Row | None = db.execute(
            "SELECT * FROM programs WHERE format_id=? AND generation=?",
            (self.id, self.generation),
        ).fetchone()

    def _sample(
        self,
        raw: Any,
        answer: Any,
        role: str,
        provenance: str,
        *,
        current: bool = True,
    ) -> int:
        cursor = self.db.execute(
            """INSERT INTO samples(format_id,generation,fingerprint,diversity,raw,answer,role,provenance,current)
               VALUES (?,?,?,?,?,?,?,?,?)""",
            (
                self.id,
                self.generation,
                digest(raw),
                diversity(answer),
                dump(raw),
                dump(answer),
                role,
                provenance,
                current,
            ),
        )
        assert cursor.lastrowid is not None
        return cursor.lastrowid

    def _existing(self, raw: Any) -> sqlite3.Row | None:
        result: sqlite3.Row | None = self.db.execute(
            "SELECT * FROM samples WHERE format_id=? AND fingerprint=? AND current=1",
            (self.id, digest(raw)),
        ).fetchone()
        return result

    def _note(self, reason: str) -> Event:
        self.db.execute("UPDATE formats SET note=? WHERE id=?", (reason, self.id))
        return Event("observing", reason)

    def observe(self, raw: Any, answer: Any, source: str) -> Event:
        if self.program:
            raise EvidenceError("program already exists; use verify or correct")
        if self.note == _CONFLICT:
            return Event("blocked", _CONFLICT)
        previous = self._existing(raw)
        if previous:
            if previous["answer"] != dump(answer):
                if previous["role"] != "discovery" or previous["generation"] != self.generation:
                    raise EvidenceError("answer conflicts with retained evidence")
                self._sample(raw, answer, "discovery", source, current=False)
                self._note(_CONFLICT)
                return Event("blocked", _CONFLICT)
            return Event("observing", "duplicate input")
        self._sample(raw, answer, "discovery", source)
        if self.policy.mode == "teacher":
            self._note("teacher-only policy")
            return Event("teacher only", "teacher-only policy")
        examples = self.db.execute(
            """SELECT raw,answer,diversity FROM samples WHERE format_id=? AND current=1
               AND generation=? AND role='discovery'
               ORDER BY id LIMIT ?""",
            (self.id, self.generation, self.policy.limits.examples + 1),
        ).fetchall()
        count = len({row["diversity"] for row in examples})
        if count < self.policy.min_discovery:
            return self._note(f"discovery {count}/{self.policy.min_discovery}")
        pairs = [(json.loads(row["raw"]), json.loads(row["answer"])) for row in examples]
        try:
            tree = synthesize(
                self.guard, self.output, pairs, self.policy.limits, self.policy.operations
            )
            missing = gaps(
                coverage(tree, self.guard, pairs, self.policy.min_field_values), "discovery"
            )
            if missing:
                return self._note(missing[0])
        except Refusal as exc:
            return self._note(str(exc))
        cursor = self.db.execute(
            """INSERT INTO programs(format_id,generation,tree,status,discovery_count)
               VALUES (?,?,?,'shadow',?)""",
            (self.id, self.generation, tree.model_dump_json(), len(pairs)),
        )
        self.db.execute("UPDATE formats SET note='candidate frozen' WHERE id=?", (self.id,))
        self.program = self.db.execute(
            "SELECT * FROM programs WHERE id=?", (cursor.lastrowid,)
        ).fetchone()
        # Prior verified evidence is a permanent regression gate, never training
        # data and never a vote for a new generation.
        run = lower(tree.model_dump())
        for case in self.db.execute(
            """SELECT * FROM samples WHERE format_id=? AND current=1
               AND role IN ('verified','correction')""",
            (self.id,),
        ):
            actual: Any
            try:
                actual = run(json.loads(case["raw"]))
            except (KeyError, TypeError, ValueError):
                actual = None
            passed = dump(actual) == case["answer"]
            self._check(case["id"], "regression", passed)
            if not passed:
                return self._quarantine(
                    "regression mismatch" + _difference(json.loads(case["answer"]), actual)
                )
        return Event("shadow", f"synthesized from {len(pairs)} examples", cursor.lastrowid)

    def repair(self, raw: Any, answer: Any, source: str, reason: str) -> Event | None:
        """A valid fallback can start a new generation, never verify it."""
        assert self.program is not None
        existing = self._existing(raw)
        if not existing and not explainable(
            self.guard, self.output, (raw, answer), self.policy.limits, self.policy.operations
        ):
            return None
        revoked = self._quarantine(reason)
        if existing:
            self._check(existing["id"], "execution", False)
            # Previously seen data, including regressions, stays out of search.
            return revoked
        replacement = Training(self.db, self.revision, self.guard, self.output, self.policy)
        event = replacement.observe(raw, answer, source)
        sample = replacement._existing(raw)
        assert sample is not None
        self._check(sample["id"], "execution", False)
        return Event(
            "repairing", f"quarantined #{revoked.program_id}, {event.reason}", revoked.program_id
        )

    def _check(self, sid: int, role: str, passed: bool) -> None:
        assert self.program is not None
        self.db.execute(
            "INSERT INTO checks(program_id,sample_id,kind,passed) VALUES (?,?,?,?)",
            (self.program["id"], sid, role, passed),
        )

    def correct(self, raw: Any, answer: Any, actual: Any) -> Event:
        if self.program is None:
            raise EvidenceError("no active program to correct")
        if dump(actual) == dump(answer):
            raise EvidenceError("correction agrees with program")
        previous = self._existing(raw)
        if previous:
            self.db.execute("UPDATE samples SET current=0 WHERE id=?", (previous["id"],))
        sid = self._sample(raw, answer, "correction", "developer")
        self._check(sid, "correction", False)
        return self._quarantine("confirmed counterexample" + _difference(answer, actual))

    def compare(
        self,
        raw: Any,
        answer: Any,
        actual: Any,
        source: str,
        *,
        verified: bool,
        preassigned: bool = False,
        audit: bool = False,
    ) -> Event:
        if self.program is None:
            raise EvidenceError("supply verification examples after synthesis")
        pid = self.program["id"]
        previous = self._existing(raw)
        passed = dump(actual) == dump(answer)
        if verified and passed:
            if (
                previous
                or self.db.execute(
                    "SELECT 1 FROM excluded WHERE revision=? AND fingerprint=?",
                    (self.revision, digest(raw)),
                ).fetchone()
            ):
                raise EvidenceError("holdout must be fresh and never observed")
            try:
                validate_holdout(self.db, self.id, answer)
            except EvidenceError:
                if not preassigned:
                    raise
                # A reserved case can become redundant as discovery progresses.
                # Preserve it as a regression without granting a verification vote.
                sid = self._sample(raw, answer, "verified", source)
                self._check(sid, "regression", True)
                return Event(self.program["status"], "redundant holdout, no new credit", pid)
        role = "verified" if verified else "shadow"
        if verified and previous:
            raise EvidenceError("use correct for a previously observed input")
        if previous and previous["answer"] == dump(answer) and previous["provenance"] == source:
            sid = previous["id"]
        else:
            sid = self._sample(raw, answer, role, source, current=previous is None)
        kind = "audit" if audit else role
        self._check(sid, kind, passed)
        if not passed:
            return self._quarantine(f"{kind} mismatch" + _difference(answer, actual))
        if audit:
            return Event("promoted", "audit agreement (unverified)", pid)
        if not verified and not self.policy.min_shadow:
            return Event(self.program["status"], "teacher agreement (unverified)", pid)
        verdict = decision(self.db, self.program, self.guard, self.policy)
        status = self.program["status"]
        if verdict["eligible"]:
            self.db.execute("UPDATE programs SET status='promoted' WHERE id=?", (pid,))
            status = "promoted"
            self.program = self.db.execute("SELECT * FROM programs WHERE id=?", (pid,)).fetchone()
        if not verified:
            return Event(status, "teacher agreement (unverified)", pid)
        reason = f"verified {verdict['verified']}/{self.policy.min_verified}"
        if not verdict["eligible"] and verdict["verified"] >= self.policy.min_verified:
            reason += "; " + verdict["blockers"][0]
        return Event(status, reason, pid)

    def _quarantine(self, reason: str) -> Event:
        assert self.program is not None
        pid = self.program["id"]
        self.db.execute("UPDATE programs SET status='quarantined',note=? WHERE id=?", (reason, pid))
        self.db.execute(
            "UPDATE formats SET generation=generation+1,note=? WHERE id=?", (reason, self.id)
        )
        return Event("quarantined", reason, pid)
