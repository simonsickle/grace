"""SQLite state. Program selection and mutation happen inside short transactions."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

DEFAULT_DB = ".grace/grace.sqlite3"
_VERSION = 2
_ADDITIONS = """
CREATE TABLE IF NOT EXISTS holdouts (
    id INTEGER PRIMARY KEY, revision TEXT NOT NULL REFERENCES tasks,
    guard TEXT NOT NULL, fingerprint TEXT NOT NULL, raw TEXT NOT NULL, answer TEXT NOT NULL,
    UNIQUE(revision, fingerprint)
);
CREATE INDEX IF NOT EXISTS by_guard ON holdouts(revision, guard);
CREATE TABLE IF NOT EXISTS audit_counters (
    program_id INTEGER PRIMARY KEY REFERENCES programs, eligible INTEGER NOT NULL
);
"""
_DDL = f"""
BEGIN IMMEDIATE;
CREATE TABLE IF NOT EXISTS tasks (
    revision TEXT PRIMARY KEY, name TEXT NOT NULL, contract TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS formats (
    id INTEGER PRIMARY KEY, revision TEXT NOT NULL REFERENCES tasks,
    guard TEXT NOT NULL, generation INTEGER NOT NULL DEFAULT 1,
    note TEXT NOT NULL DEFAULT 'collecting examples', UNIQUE(revision, guard)
);
CREATE TABLE IF NOT EXISTS programs (
    id INTEGER PRIMARY KEY, format_id INTEGER NOT NULL REFERENCES formats,
    generation INTEGER NOT NULL, tree TEXT NOT NULL,
    status TEXT NOT NULL CHECK(status IN ('shadow','promoted','quarantined')),
    discovery_count INTEGER NOT NULL, note TEXT NOT NULL DEFAULT '',
    created TEXT DEFAULT CURRENT_TIMESTAMP, UNIQUE(format_id, generation)
);
CREATE UNIQUE INDEX IF NOT EXISTS one_active ON programs(format_id)
    WHERE status != 'quarantined';
CREATE TABLE IF NOT EXISTS samples (
    id INTEGER PRIMARY KEY, format_id INTEGER NOT NULL REFERENCES formats,
    generation INTEGER NOT NULL, fingerprint TEXT NOT NULL, diversity TEXT NOT NULL,
    raw TEXT NOT NULL, answer TEXT NOT NULL,
    role TEXT NOT NULL CHECK(role IN ('discovery','shadow','verified','correction')),
    provenance TEXT NOT NULL, current INTEGER NOT NULL DEFAULT 1
);
CREATE UNIQUE INDEX IF NOT EXISTS current_input ON samples(format_id, fingerprint)
    WHERE current = 1;
CREATE TABLE IF NOT EXISTS excluded (
    id INTEGER PRIMARY KEY, revision TEXT NOT NULL REFERENCES tasks,
    fingerprint TEXT NOT NULL, raw TEXT NOT NULL, answer TEXT NOT NULL,
    provenance TEXT NOT NULL, reason TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS excluded_inputs ON excluded(revision, fingerprint);
CREATE TABLE IF NOT EXISTS checks (
    id INTEGER PRIMARY KEY, program_id INTEGER NOT NULL REFERENCES programs,
    sample_id INTEGER NOT NULL REFERENCES samples, kind TEXT NOT NULL,
    passed INTEGER NOT NULL CHECK(passed IN (0,1))
);
CREATE INDEX IF NOT EXISTS evidence ON checks(program_id, kind);
CREATE TABLE IF NOT EXISTS requests (
    id INTEGER PRIMARY KEY, revision TEXT NOT NULL REFERENCES tasks,
    provider TEXT NOT NULL, route TEXT NOT NULL, reason TEXT NOT NULL,
    attempted INTEGER NOT NULL, program_id INTEGER REFERENCES programs,
    elapsed_ms REAL NOT NULL, created TEXT DEFAULT CURRENT_TIMESTAMP
);
{_ADDITIONS}
PRAGMA user_version = {_VERSION};
COMMIT;
"""


def dump(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(value: Any) -> str:
    return hashlib.sha256(dump(value).encode()).hexdigest()


class Store:
    def __init__(self, path: str | Path = DEFAULT_DB) -> None:
        if str(path) != ":memory:":
            file = Path(path).expanduser()
            file.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            os.close(os.open(file, os.O_CREAT | os.O_APPEND, 0o600))
            path = file
        self.lock = threading.RLock()
        self.conn = sqlite3.connect(path, isolation_level=None, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        version = self.conn.execute("PRAGMA user_version").fetchone()[0]
        if version == 0:
            # A misspelled path must not turn an unrelated database into a store.
            existing = self.conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
            if existing and self.conn.execute("PRAGMA user_version").fetchone()[0] != _VERSION:
                self.close()
                raise ValueError("expected a new or existing Grace database")
            self.conn.executescript(_DDL)
        elif version == 1:
            legacy = {"tasks", "formats", "programs", "samples", "excluded", "checks", "requests"}
            tables = {
                row[0]
                for row in self.conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not legacy <= tables:
                self.close()
                raise ValueError("expected a Grace database")
            self.conn.executescript(
                f"BEGIN IMMEDIATE;{_ADDITIONS}PRAGMA user_version = {_VERSION};COMMIT;"
            )
        elif version != _VERSION:
            self.close()
            raise ValueError("unsupported Grace database version")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        with self.lock, self.conn:
            self.conn.execute("BEGIN IMMEDIATE")
            yield self.conn

    def close(self) -> None:
        with self.lock:
            self.conn.close()


def audit_due(db: sqlite3.Connection, program: int, every: int) -> bool:
    """Count eligible calls under the same transaction as guard selection."""
    db.execute(
        """INSERT INTO audit_counters VALUES (?,1)
           ON CONFLICT(program_id) DO UPDATE SET eligible=eligible+1""",
        (program,),
    )
    row = db.execute(
        "SELECT eligible FROM audit_counters WHERE program_id=?", (program,)
    ).fetchone()
    return int(row["eligible"]) % every == 0


def routes(db: sqlite3.Connection, revision: str) -> list[sqlite3.Row]:
    # Observing/quarantined guards also participate. With empty arrays, a
    # document can be compatible with multiple different row shapes.
    return db.execute(
        """SELECT p.id,p.tree,p.status,f.guard,f.generation,f.note,
                  EXISTS(SELECT 1 FROM holdouts h WHERE h.revision=f.revision AND h.guard=f.guard)
                     AS pending
           FROM formats f LEFT JOIN programs p ON p.format_id=f.id
               AND p.generation=f.generation AND p.status!='quarantined'
           WHERE f.revision=? ORDER BY f.id""",
        (revision,),
    ).fetchall()
