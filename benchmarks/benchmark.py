"""Train, freeze, generate unseen questions, restart, and replay both executors."""

from __future__ import annotations

import argparse
import json
import platform
import sqlite3
import statistics
import subprocess
import sys
import tempfile
from contextlib import closing
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from grace import Fixture
from grace.menu import MATCH, normalize_menu

from .workload import Pair, final_set, split


def require(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def key(obj: object) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


def train(db: Path, out: Path) -> tuple[set[str], list[float]]:
    discovery = {fmt: split(fmt, "discover", 3, 11) for fmt in ("A", "B")}
    shadow = {fmt: split(fmt, "shadow", 1, 22) for fmt in ("A", "B")}
    promotion = {fmt: split(fmt, "verify", 2, 33) for fmt in ("A", "B")}
    seen: set[str] = set()
    elapsed = []
    teacher = Fixture(
        [case for bucket in (discovery, shadow) for cases in bucket.values() for case in cases]
    )
    with closing(normalize_menu.bind(db=db, match=MATCH, provider=teacher)) as fn:
        for fmt in ("A", "B"):
            for raw, expected in discovery[fmt] + shadow[fmt]:
                require(key(raw) not in seen, "duplicate discovery or shadow input")
                seen.add(key(raw))
                start = perf_counter_ns()
                answer = fn(raw)
                elapsed.append((perf_counter_ns() - start) / 1e6)
                require(key(answer.model_dump()) == key(expected), "fixture returned wrong answer")
                require(fn.last is not None and fn.last.route == "teacher", "not a cold path")
            for raw, expected in promotion[fmt]:
                require(key(raw) not in seen, "leaked holdout")
                seen.add(key(raw))
                status = fn.verify(raw, expected).status
            require(status == "promoted", "promotion failed")
        require(fn.export(out) == 2, "expected two frozen programs")
    return seen, elapsed


def snapshot(db: Path) -> list[Any]:
    with closing(sqlite3.connect(db)) as conn:
        return [
            conn.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall()
            for table in (
                "tasks",
                "formats",
                "samples",
                "excluded",
                "programs",
                "checks",
                "holdouts",
                "audit_counters",
            )
        ]


def check(stdout: bytes, cases: list[Pair]) -> None:
    answers = stdout.splitlines()
    require(len(answers) == len(cases), "wrong number of results")
    for i, (line, (_, expected)) in enumerate(zip(answers, cases, strict=True)):
        require(key(json.loads(line)) == key(expected), f"incorrect output at index {i}")


def benchmark(count: int = 1000, seed: int = 2026, *, native: bool = False) -> dict[str, Any]:
    if count < 4:
        raise ValueError("use at least four cases to cover both empty and nonempty formats")
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        clean = root / "clean"
        clean.mkdir()
        db = root / "learn.db"
        out = clean / "program.py"
        seen, cold = train(db, out)
        if native:
            from grace.native import build_native

            binary = root / "binary" / "normalize_menu"
            binary.parent.mkdir()
            build_native(out, binary)
        before = snapshot(db)
        # The final oracle does not exist until training and export are complete.
        cases = final_set(count, seed)
        questions = {key(raw) for raw, _ in cases}
        require(len(questions) == count and questions.isdisjoint(seen), "non-fresh test set")
        data = ("\n".join(key(raw) for raw, _ in cases) + "\n").encode()
        replay = Path(__file__).resolve().with_name("replay.py")
        local = subprocess.run(
            [sys.executable, "-I", str(replay), str(db)],
            input=data,
            capture_output=True,
            cwd=root,
            env={},
            check=True,
        )
        check(local.stdout, cases)
        metrics = json.loads(local.stderr)
        require(metrics["attempts"] == 0 and metrics["local"] == count, "inference attempted")
        require(snapshot(db) == before, "programs or evidence changed during replay")
        db.unlink()  # Ephemeral database created in this run. The export cannot consult it.
        require(list(clean.iterdir()) == [out], "export directory was not clean")
        start = perf_counter_ns()
        independent = subprocess.run(
            [sys.executable, "-I", "-S", out.name, "--jsonl"],
            input=data,
            capture_output=True,
            cwd=clean,
            env={},
            check=True,
        )
        elapsed = (perf_counter_ns() - start) / 1e6
        check(independent.stdout, cases)
        native_result = {}
        if native:
            out.unlink()
            start = perf_counter_ns()
            standalone = subprocess.run(
                [str(binary), "--jsonl"],
                input=data,
                capture_output=True,
                cwd=binary.parent,
                env={},
                check=True,
            )
            native_elapsed = (perf_counter_ns() - start) / 1e6
            check(standalone.stdout, cases)
            native_result["native"] = {
                "correct": count,
                "batch_ms": native_elapsed,
                "bytes": binary.stat().st_size,
            }
        return {
            **native_result,
            "python": platform.python_version(),
            "seed": seed,
            "cases": count,
            "fixture": {"calls": len(cold), "mean_ms": statistics.mean(cold)},
            "restart": metrics,
            "standalone": {
                "correct": count,
                "batch_ms": elapsed,
                "menus_per_second": count * 1000 / elapsed,
            },
        }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--native", action="store_true", help="also compile and verify a native executable"
    )
    args = parser.parse_args()
    print(json.dumps(benchmark(args.count, args.seed, native=args.native), indent=2))
