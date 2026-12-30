"""Estimate model text tokens during learning, local execution and a rule change."""

from __future__ import annotations

import inspect
import json
import sqlite3
import tempfile
from contextlib import closing
from dataclasses import replace
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import Any
from unittest.mock import patch

from grace import Fixture, OpenAICompatible
from grace.menu import MATCH, Menu, normalize_menu
from grace.store import dump

from .benchmark import require, snapshot, train
from .workload import Format, Pair, final_set, split

SEED = 2026
CHANGE_AFTER = 504
OLD = normalize_menu.contract.instructions
NEW = OLD.replace("Preserve item order and string IDs.", "Preserve item order. Trim string IDs.")
CHECKPOINTS = (8, 20, 50, 100, 504, 513, 1008)


def revised_label(pair: Pair) -> Pair:
    """The independent oracle for the second half of the revised experiment."""
    raw, answer = pair
    return raw, {"items": [dict(row, id=row["id"].strip()) for row in answer["items"]]}


def replay(db: Path, cases: list[Pair], cold: list[int], change: bool) -> tuple[list[int], int]:
    attempts = list(cold)
    stale = 0
    with closing(normalize_menu.bind(db=db, match=MATCH)) as original:
        revision = original.revision
        end = CHANGE_AFTER if change else len(cases)
        for i, (raw, expected) in enumerate(cases[len(cold) : end], start=len(cold)):
            answer = original(raw).model_dump()
            trace = original.last
            require(answer == expected, "stable output mismatch")
            if trace is None or trace.provider_calls:
                raise AssertionError("expected offline execution")
            attempts.append(trace.provider_calls)
            if i >= CHANGE_AFTER and answer != revised_label((raw, expected))[1]:
                stale += 1
    if change:
        # Change only the prompt for a new binding of the exact same function.
        with patch.object(inspect.unwrap(normalize_menu), "__doc__", NEW):
            updated = normalize_menu.bind(db=db, match=MATCH)
        with closing(updated) as fn:
            require(revision != fn.revision and not fn.inspect()["formats"], "stale contract")
            learned: set[Format] = set()
            for raw, expected in cases[CHANGE_AFTER:]:
                # Only the current question is available to the synthetic teacher.
                fn.provider = Fixture([(raw, expected)]) if len(learned) < 2 else None
                require(fn(raw).model_dump() == expected, "revised output mismatch")
                trace = fn.last
                if trace is None:
                    raise AssertionError("expected request telemetry")
                attempts.append(trace.provider_calls)
                if trace.reason == "shadow requires teacher":
                    fmt: Format = "A" if "items" in raw else "B"
                    for pair in split(fmt, "verified-v2", 2, 314):
                        event = fn.verify(*revised_label(pair))
                    require(event.status == "promoted", "revision did not promote")
                    learned.add(fmt)
            require(len(learned) == 2, "both formats must relearn")
    return attempts, stale


def study(encoding: str = "o200k_base") -> dict[str, Any]:
    try:
        codec = import_module("tiktoken").get_encoding(encoding)
    except ImportError:
        raise SystemExit("Install the study extra first with pip install -e '.[study]'") from None

    @lru_cache(maxsize=4096)
    def size(text: str) -> int:
        return len(codec.encode_ordinary(text))

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        db = root / "state.db"
        seen, _ = train(db, root / "frozen.py")
        frozen = snapshot(db)
        with closing(sqlite3.connect(db)) as con:
            initial = [
                (json.loads(raw), json.loads(answer))
                for raw, answer in con.execute(
                    "SELECT raw,answer FROM samples WHERE role IN ('discovery','shadow') ORDER BY id"
                )
            ]
            cold = [row[0] for row in con.execute("SELECT attempted FROM requests ORDER BY id")]
        require(len(initial) == len(cold) == sum(cold) == 8, "unexpected training history")
        questions = final_set(1000, SEED)
        require(all(dump(raw) not in seen for raw, _ in questions), "overlap with discovery")
        stable = initial + questions
        revised = stable[:CHANGE_AFTER] + [revised_label(case) for case in stable[CHANGE_AFTER:]]
        normal, stale = replay(db, stable, cold, False)
        require(snapshot(db) == frozen, "stable replay modified evidence")
        changed, _ = replay(db, revised, cold, True)

    result: dict[str, Any] = {
        "encoding": encoding,
        "seed": SEED,
        "change_after": CHANGE_AFTER,
        "stale_menus_if_unchanged": stale,
        "method": "Estimated message content and reference JSON. Synthetic teacher, no billing data.",
    }
    for key, pairs, calls in (("stable", stable, normal), ("revised", revised, changed)):
        baseline = used = attempts = 0
        result[key] = {}
        for i, ((raw, answer), count) in enumerate(zip(pairs, calls, strict=True), 1):
            contract = replace(
                normalize_menu.contract,
                instructions=NEW if key == "revised" and i > CHANGE_AFTER else OLD,
            )
            messages = OpenAICompatible.messages(contract, raw)
            tokens = sum(size(m["content"]) for m in messages) + size(
                Menu.model_validate(answer).model_dump_json()
            )
            require(count in (0, 1), "unexpected retries in the fixture study")
            baseline += tokens
            used += tokens * count
            attempts += count
            if i in CHECKPOINTS:
                result[key][i] = {
                    "calls": attempts,
                    "always_infer": baseline,
                    "grace": used,
                    "reduction_pct": round(100 * (1 - used / baseline), 2),
                }
    return result


if __name__ == "__main__":
    print(json.dumps(study(), indent=2))
