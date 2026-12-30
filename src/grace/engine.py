"""The decorated function and its online dispatch path."""

from __future__ import annotations

import inspect
import json
import sqlite3
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass
from functools import lru_cache, update_wrapper
from pathlib import Path
from time import perf_counter
from typing import Any, Literal, Self, get_type_hints

from pydantic import BaseModel, TypeAdapter

from .declaration import Declaration
from .errors import AuditError, EvidenceError, GraceError, InputError, OfflineMiss, TeacherError
from .language import ABI, Guard, Program, describe, signature
from .policy import Policy
from .portable import Document, Refusal, Runner, Value, kind, lower, select, selector_path
from .providers import Contract, Fixture, Inference, OpenAICompatible, Provider
from .store import DEFAULT_DB, Store, audit_due, digest, dump, routes
from .training import Event, Training, conflicts, reserve, reserved

_DEFAULT_POLICY = Policy()


@dataclass(frozen=True)
class Trace:
    route: str
    reason: str
    provider: str
    provider_calls: int
    elapsed_ms: float
    event: Event

    @property
    def retries(self) -> int:
        return max(0, self.provider_calls - 1)

    @property
    def model_calls(self) -> int:
        return 0 if self.provider == "fixture" else self.provider_calls

    def record(self, db: sqlite3.Connection, revision: str) -> None:
        db.execute(
            """INSERT INTO requests(revision,provider,route,reason,attempted,program_id,elapsed_ms)
               VALUES (?,?,?,?,?,?,?)""",
            (
                revision,
                self.provider,
                self.route,
                self.reason,
                self.provider_calls,
                self.event.program_id,
                self.elapsed_ms,
            ),
        )


@lru_cache(maxsize=128)
def _runner(tree: str, guard: str, operations: tuple[str, ...]) -> Runner:
    parsed = Program.model_validate_json(tree)
    parsed.check(Guard.model_validate_json(guard).shape, operations)
    return lower(parsed.model_dump())


def _lookup(db: sqlite3.Connection, revision: str, raw: Any) -> sqlite3.Row:
    programs = routes(db, revision)
    index = select([json.loads(program["guard"]) for program in programs], raw)
    return programs[index]


def _source(provider: Provider | None) -> str:
    if provider is None:
        return "offline"
    if isinstance(provider, Fixture):
        return "fixture"
    if isinstance(provider, OpenAICompatible):
        return "live"
    return "custom"


def _json_data(value: object) -> None:
    """Reject objects that JSON would silently coerce before calling a teacher."""
    if type(value) is dict:
        for name, item in value.items():
            if type(name) is not str:
                raise Refusal("non-string key")
            kind(name)
            _json_data(item)
    elif type(value) is list:
        for item in value:
            _json_data(item)
    else:
        kind(value)


class Function[I, T]:
    def __init__(
        self,
        fn: Callable[[I], T] | Declaration,
        *,
        db: str | Path = DEFAULT_DB,
        provider: Provider | None = None,
        match: tuple[str, ...] = (),
        policy: Policy = _DEFAULT_POLICY,
        revision: str = "",
        retries: int = 1,
        audit_every: int = 0,
    ) -> None:
        if type(retries) is not int or not 0 <= retries <= 3:
            raise ValueError("retries must be an integer between 0 and 3")
        if type(audit_every) is not int or audit_every < 0:
            raise ValueError("audit_every must be a nonnegative integer")
        self.audit_every = audit_every
        self.retries = retries
        self._fn = fn
        self._db = db
        self._store: Store | None = None
        self._mutex = threading.Lock()
        self._thread = threading.local()
        self.provider = provider
        if isinstance(match, str) or any(not isinstance(key, str) for key in match):
            raise TypeError("match must be a sequence of field names")
        self.match = tuple(sorted(set(match)))
        for key in self.match:
            selector_path(key)
        self.policy = policy
        self._parameters: TypeAdapter[Document] | None = None
        if isinstance(fn, Declaration):
            self.__name__ = name = fn.name
            self.__doc__ = doc = fn.instructions
            identity = f"prompt.{name}"
            self._parameters = fn.parameters
            input_type = "named parameters"
            output = fn.output
        else:
            update_wrapper(self, fn)
            hints = get_type_hints(fn, include_extras=True)
            output = hints.get("return")
            parameters = inspect.signature(fn).parameters
            instructions = inspect.getdoc(fn)
            if not instructions or output is None or len(parameters) != 1:
                raise TypeError("expected one argument, a docstring and a typed return value")
            doc = instructions
            name = fn.__name__
            identity = f"{fn.__module__}.{fn.__qualname__}"
            input_type = str(hints.get(next(iter(parameters)), Any))
        self._adapter: TypeAdapter[T] = TypeAdapter(output)
        self.shape = signature(output)
        self.contract = Contract(
            name,
            doc,
            self._adapter.json_schema(),
            self._parameters.json_schema() if self._parameters else None,
        )
        self._revision_tag = revision
        self._spec = dict(
            abi=ABI,
            input_type=input_type,
            portable=signature(output, portable=True) is not None,
            shape=self.shape,
            fn=identity,
            contract=asdict(self.contract),
            match=self.match,
            policy=asdict(policy),
            revision=revision,
        )
        self.revision = digest(self._spec)

    def bind(
        self,
        *,
        db: str | Path | None = None,
        provider: Provider | None = None,
        match: tuple[str, ...] | None = None,
        policy: Policy | None = None,
        revision: str | None = None,
        retries: int | None = None,
        audit_every: int | None = None,
    ) -> Self:
        """Create a new binding. Keep the contract, disconnect the provider by default."""
        return type(self)(
            self._fn,
            db=self._db if db is None else db,
            provider=provider,
            match=self.match if match is None else match,
            policy=self.policy if policy is None else policy,
            revision=self._revision_tag if revision is None else revision,
            retries=self.retries if retries is None else retries,
            audit_every=self.audit_every if audit_every is None else audit_every,
        )

    @property
    def store(self) -> Store:
        with self._mutex:
            if self._store is None:
                store = Store(self._db)
                with store.transaction() as db:
                    db.execute(
                        "INSERT OR IGNORE INTO tasks VALUES (?,?,?)",
                        (self.revision, self.contract.name, dump(self._spec)),
                    )
                self._store = store
            return self._store

    def inspect(self) -> Document:
        """Return program history, guards, provenance counts and validation results."""
        from .report import describe_task

        with self.store.transaction() as db:
            return describe_task(db, self.revision)

    def export(self, out: str | Path) -> int:
        """Freeze promoted programs into a new standalone Python file."""
        from .export import export

        with self.store.transaction() as db:
            return export(db, self.revision, Path(out))

    def close(self) -> None:
        with self._mutex:
            if self._store is not None:
                self._store.close()
                self._store = None

    @property
    def last(self) -> Trace | None:
        return getattr(self._thread, "trace", None)

    def _check_parameters(self, raw: I) -> None:
        if self._parameters is None:
            return
        try:
            _json_data(raw)
            parsed = self._parameters.validate_python(raw, strict=True, extra="forbid")
            if dump(parsed) != dump(raw):
                raise Refusal("coercion")
        except (ValueError, TypeError, RecursionError):
            raise InputError("input does not match the declared parameters") from None

    def _wire(self, value: T) -> Any:
        return self._adapter.dump_python(value, mode="json")

    def _validate(self, value: object) -> T:
        if isinstance(value, BaseModel):
            value = value.model_dump(mode="json")
        elif isinstance(value, list) and any(isinstance(row, BaseModel) for row in value):
            value = [
                row.model_dump(mode="json") if isinstance(row, BaseModel) else row for row in value
            ]
        out = self._adapter.validate_python(value, strict=True, extra="forbid")
        if dump(self._wire(out)) != dump(value):
            raise Refusal("output was coerced")
        return out

    def _training(self, db: sqlite3.Connection, raw: I) -> Training:
        guard = describe(raw, self.match)
        return Training(db, self.revision, guard, self.shape, self.policy)

    def _evaluate(self, program: sqlite3.Row, raw: I) -> tuple[T | None, str]:
        try:
            result = _runner(program["tree"], program["guard"], self.policy.operations)(raw)
        except Refusal as exc:
            return None, f"local execution failed ({exc})"
        except Exception:
            return None, "local execution failed"
        try:
            return self._validate(result), "promoted guard matched"
        except Exception:
            return None, "output validation failed"

    def observe(self, raw: I, expected: T | Value) -> Event:
        """Add a labeled discovery example."""
        return self._label(raw, expected, "observe")

    def reserve(self, raw: I, expected: T | Value) -> Event:
        """Set aside an independent label for the next frozen candidate of this shape."""
        return self._label(raw, expected, "reserve")

    def verify(self, raw: I, expected: T | Value) -> Event:
        """Test a frozen candidate on an independent, developer-verified example."""
        return self._label(raw, expected, "verify")

    def correct(self, raw: I, expected: T | Value) -> Event:
        """Atomically quarantine a program and retain a confirmed regression."""
        return self._label(raw, expected, "correct")

    def _label(
        self,
        raw: I,
        expected: T | Value,
        action: Literal["observe", "verify", "correct", "reserve"],
    ) -> Event:
        try:
            self._check_parameters(raw)
            _json_data(raw)
            answer = self._wire(self._validate(expected))
            with self.store.transaction() as db:
                if action == "reserve":
                    return reserve(db, self.revision, describe(raw, self.match), raw, answer)
                if action == "observe":
                    if reserved(db, self.revision, raw):
                        raise EvidenceError("reserved inputs are withheld from discovery")
                    return self._observe(self._training(db, raw), raw, answer, "developer")
                try:
                    program = _lookup(db, self.revision, raw)
                except Refusal as exc:
                    raise EvidenceError(f"no unique candidate: {exc}") from None
                if program["id"] is None:
                    raise EvidenceError("no active candidate for this format")
                guard = Guard.model_validate_json(program["guard"])
                training = Training(db, self.revision, guard, self.shape, self.policy)
                output, _ = self._evaluate(program, raw)
                actual = self._wire(output) if output is not None else None
                held = reserved(db, self.revision, raw)
                if held:
                    if held["answer"] != dump(answer):
                        raise EvidenceError("conflicting reserved answer")
                    db.execute("DELETE FROM holdouts WHERE id=?", (held["id"],))
                if action == "correct":
                    return training.correct(raw, answer, actual)
                return training.compare(raw, answer, actual, "developer", verified=True)
        except GraceError:
            raise
        except (ValueError, TypeError, RecursionError):
            raise EvidenceError("invalid example or unsupported input shape") from None

    def _observe(self, training: Training, raw: I, answer: Any, source: str) -> Event:
        event = training.observe(raw, answer, source)
        if event.status != "shadow":
            return event
        # Nothing outside this transaction can see an intermediate promotion.
        # The candidate is fixed before we read any label. A later failing case
        # in the same batch must still revoke it, even after crossing the floor.
        db = training.db
        held = db.execute(
            "SELECT * FROM holdouts WHERE revision=? AND guard=? ORDER BY id",
            (self.revision, dump(training.guard.model_dump())),
        ).fetchall()
        for case in held:
            payload = json.loads(case["raw"])
            program = _lookup(db, self.revision, payload)
            if program["id"] != event.program_id:
                raise EvidenceError("reserved input did not select the frozen candidate")
            output, _ = self._evaluate(program, payload)
            actual = self._wire(output) if output is not None else None
            event = training.compare(
                payload,
                json.loads(case["answer"]),
                actual,
                "developer",
                verified=True,
                preassigned=True,
            )
            db.execute("DELETE FROM holdouts WHERE id=?", (case["id"],))
            if event.status == "quarantined":
                break
        return event

    def _record(
        self,
        db: sqlite3.Connection,
        prior: sqlite3.Row | None,
        raw: I,
        answer: Any,
        result: T | None,
        source: str,
        reason: str,
    ) -> Event:
        # No SQLite transaction spans a model request. Check the original
        # generation again before letting a late response change any evidence.
        try:
            if reserved(db, self.revision, raw):
                return Event("teacher only", "reserved input withheld from learning")
            if prior is not None and prior["id"] is not None:
                guard = Guard.model_validate_json(prior["guard"])
                training = Training(db, self.revision, guard, self.shape, self.policy)
                if training.program is None or prior["id"] != training.program["id"]:
                    reason = "program changed during inference"
                elif prior["status"] == "shadow":
                    actual = self._wire(result) if result is not None else None
                    return training.compare(raw, answer, actual, source, verified=False)
                elif result is not None:
                    return training.compare(
                        raw, answer, self._wire(result), source, verified=False, audit=True
                    )
                elif describe(raw, self.match) == guard:
                    repair = training.repair(raw, answer, source, reason)
                    if repair is not None:
                        return repair
            else:
                training = self._training(db, raw)
                generation = prior["generation"] if prior else 1
                if training.program is None and generation == training.generation:
                    return self._observe(training, raw, answer, source)
                reason = "program changed during inference"
        except Refusal as exc:
            reason = str(exc)
        db.execute(
            """INSERT INTO excluded(revision,fingerprint,raw,answer,provenance,reason)
               VALUES (?,?,?,?,?,?)""",
            (self.revision, digest(raw), dump(raw), dump(answer), source, reason),
        )
        return Event("teacher only", reason)

    def __call__(self, raw: I) -> T:
        start = perf_counter()
        provider = self.provider
        source = _source(provider)
        attempted = 0
        audit = False
        route = "error"
        reason = "invalid input parameters"
        event = Event("error", reason)
        program = None
        result = None
        try:
            self._check_parameters(raw)
            with self.store.transaction() as db:
                try:
                    program = _lookup(db, self.revision, raw)
                except Refusal as exc:
                    reason = str(exc)
                else:
                    if program["id"] is None:
                        reason = "observing: " + program["note"]
                    else:
                        result, reason = self._evaluate(program, raw)
                        held = reserved(db, self.revision, raw) if program["pending"] else None
                        if held and (result is None or dump(self._wire(result)) != held["answer"]):
                            # A future holdout reached the live path early. A known
                            # counterexample must stop this program immediately.
                            actual = self._wire(result) if result is not None else None
                            gate = self._training(db, raw)
                            event = gate.compare(
                                raw, json.loads(held["answer"]), actual, "developer", verified=True
                            )
                            db.execute("DELETE FROM holdouts WHERE id=?", (held["id"],))
                            result, reason = None, event.reason
                        elif program["status"] == "shadow":
                            reason = "shadow requires teacher"
                        elif result is not None:
                            audit = bool(
                                provider is not None
                                and self.audit_every
                                and not held
                                and audit_due(db, program["id"], self.audit_every)
                            )
                            if not audit:
                                route = "local"
                                event = Event("promoted", reason, program["id"])
                                return result
                            reason = "scheduled audit"
            pid = program["id"] if program else None
            if provider is None:
                event = Event("offline miss", reason, pid)
                raise OfflineMiss(f"{reason}; no provider configured")
            try:
                _json_data(raw)
            except (ValueError, RecursionError):
                event = Event("error", "invalid JSON input", pid)
                raise GraceError(event.reason) from None
            inference = Inference(provider, self.retries)
            try:
                answer = inference.run(self.contract, raw, self._validate)
            except TeacherError as exc:
                event = Event("error", str(exc), pid)
                raise
            finally:
                attempted = inference.attempts
            with self.store.transaction() as db:
                wire = self._wire(answer)
                if not audit and conflicts(db, self.revision, raw, wire):
                    event = Event("conflict", "teacher disagreed with a trusted label", pid)
                else:
                    event = self._record(db, program, raw, wire, result, source, reason)
            if event.status == "conflict":
                raise EvidenceError(event.reason)
            if audit and event.status != "promoted":
                # Commit a quarantine before refusing this request.
                raise AuditError("audit could not confirm the local result; inspect the program")
            route = "teacher"
            return answer
        finally:
            ms = (perf_counter() - start) * 1000
            trace = Trace(route, reason, source, attempted, ms, event)
            self._thread.trace = trace
            with self.store.transaction() as db:
                trace.record(db, self.revision)


def compile[I, T](fn: Callable[[I], T]) -> Function[I, T]:
    return Function(fn)
