"""Terminal demo, offline execution, inspection and export."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import sqlite3
import sys
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import TYPE_CHECKING

from .engine import Function, Trace
from .errors import GraceError
from .export import export, snapshot
from .learn import Pair
from .portable import Document, Refusal, lower, parse, select
from .providers import Fixture, OpenAICompatible, Provider
from .report import describe_task, render_stats, render_task, revisions, stats
from .store import DEFAULT_DB, Store
from .training import Event, conflicts

if TYPE_CHECKING:
    from .menu import Menu

LIVE_DB = ".grace/live.sqlite3"


def _teacher(args: argparse.Namespace) -> Provider:
    if args.provider == "fixture":
        from .demo import fixtures

        return Fixture(fixtures())
    try:
        return OpenAICompatible(
            model=args.model or os.environ.get("GRACE_MODEL", ""),
            base_url=args.base_url
            or os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
            api_key=os.environ.get("OPENAI_API_KEY"),
        )
    except ValueError:
        raise GraceError(
            "live inference requires --model or GRACE_MODEL, a valid base URL and "
            "OPENAI_API_KEY for remote use"
        ) from None


def _step(fn: Function[Document, Menu], label: str, pair: Pair) -> None:
    raw, expected = pair
    answer = fn(raw)
    trace = fn.last
    assert trace
    event = trace.event
    program = f" #{event.program_id}" if event.program_id else ""
    if trace.route == "local":
        detail = f"promoted{program}  model_calls={trace.model_calls}"
    else:
        why = "collecting examples" if trace.reason.startswith("observing:") else trace.reason
        detail = f"{why} → {event.status}{program}  {event.reason}"
    print(f"  {label:<16} {trace.route:<8} {detail}  ({trace.elapsed_ms:.2f} ms)", flush=True)
    if answer.model_dump() != expected:
        raise GraceError("demo result differed from the independent label; stopping this run")
    if trace.route == "local":
        print("    " + answer.model_dump_json())
    if label.startswith("local") and trace.route != "local":
        raise GraceError("no promoted program available for this probe")


def _pause(args: argparse.Namespace, text: str) -> None:
    if args.step:
        try:
            input(f"\n[Return] {text}  ")
        except EOFError:
            raise GraceError("stepped demo needs an interactive terminal") from None


def _demo(args: argparse.Namespace, path: str) -> None:
    from .demo import CENTS, DOLLARS, RETURNING
    from .menu import MATCH, normalize_menu

    label = "synthetic fixture (offline)" if args.provider == "fixture" else "live inference"
    print(f"grace  /  {label}  /  {path}", flush=True)
    with closing(normalize_menu.bind(db=path, match=MATCH, provider=_teacher(args))) as fn:
        if fn.inspect()["formats"]:
            print("Existing state. Use --db with a new file for a cold demo.")
            with closing(normalize_menu.bind(db=path, match=MATCH)) as offline:
                _step(offline, "local A", DOLLARS.probe)
                _step(offline, "local B", CENTS.probe)
        else:
            for name, batch in (("A · dollars", DOLLARS), ("B · cents", CENTS)):
                _pause(args, f"Learn {name}")
                print(f"\n{name}", flush=True)
                for i, pair in enumerate(batch.discovery, start=1):
                    _step(fn, f"discovery {i}", pair)
                    if batch is CENTS and i == 1:
                        _step(fn, "local A", RETURNING)
                if fn.last is None or fn.last.event.status != "shadow":
                    raise GraceError(
                        "demo did not produce a unique candidate; inspect this revision"
                    )
                if args.step:
                    report = fn.inspect()
                    print("  " + report["formats"][-1]["programs"][-1]["expression"])
                _pause(args, "Compare in shadow, then check two hand-labeled holdouts")
                _step(fn, "shadow check", batch.shadow)
                for raw, expected in batch.verified:
                    event = fn.verify(raw, expected)
                    print(
                        f"  {'manual holdout':<16} {event.reason} → {event.status} #{event.program_id}",
                        flush=True,
                    )
                    if event.status == "quarantined":
                        raise GraceError("candidate failed a verified holdout")
                _step(fn, "local probe", batch.probe)
        print("\n" + render_task(fn.inspect()))
        with fn.store.transaction() as db:
            print("\n" + render_stats(stats(db)))
    print("\nProvider disconnected. Try a new menu on stdin with")
    print("  grace run normalize_menu --db " + shlex.quote(path))


def _one_revision(db: sqlite3.Connection, args: argparse.Namespace) -> str:
    versions = revisions(db, args.name, args.revision)
    if len(versions) != 1:
        raise GraceError("multiple revisions; use inspect and supply --revision PREFIX")
    return versions[0]


def _run(args: argparse.Namespace, path: str) -> None:
    if sys.stdin.isatty():
        print("Enter one JSON value, then press Return.", file=sys.stderr)
        data = sys.stdin.buffer.readline()
    else:
        data = sys.stdin.buffer.read()
    try:
        raw = parse(data.decode("utf-8"))
    except (ValueError, RecursionError):
        raise GraceError("invalid JSON; model_calls=0") from None

    start = perf_counter()
    with closing(Store(path)) as store, store.transaction() as db:
        revision = _one_revision(db, args)
        rules = snapshot(db, revision)
        event = Event("offline miss", "no learned format")
        route = "error"
        try:
            index = select([r.guard.model_dump() for r in rules], raw)
            rule = rules[index]
            if rule.program is None:
                raise Refusal(f"format not promoted ({rule.status})")
            result = lower(rule.program.model_dump())(raw)
            if conflicts(db, revision, raw, result):
                raise Refusal("local result disagreed with a trusted label")
            serialized = json.dumps(
                result, ensure_ascii=False, allow_nan=False, separators=(",", ":")
            )
            route = "local"
            event = Event("promoted", "promoted guard matched", rule.id)
        except Refusal as exc:
            event = Event("offline miss", str(exc))
        except (TypeError, KeyError, ValueError, RecursionError):
            event = Event("offline miss", "execution or validation failed")
        trace = Trace(route, event.reason, "offline", 0, (perf_counter() - start) * 1000, event)
        trace.record(db, revision)
    counts = f"provider_calls={trace.provider_calls}  model_calls={trace.model_calls}"
    if route == "error":
        raise GraceError(f"refused: {event.reason}; no provider configured  {counts}")
    assert rule.program is not None
    print(f"#{rule.id}  {rule.program.render()}", file=sys.stderr)
    print(f"{route}  {counts}  {trace.elapsed_ms:.3f} ms", file=sys.stderr)
    print(serialized)


def _report(args: argparse.Namespace, path: str) -> None:
    if args.command == "export" and args.native:
        from .native import build_native

        with TemporaryDirectory() as temp:
            source = Path(temp) / "kernel.py"
            with closing(Store(path)) as store, store.transaction() as db:
                count = export(db, _one_revision(db, args), source)
            build_native(source, args.out)
        print(f"Compiled {count} promoted program(s) to {args.out}")
        return
    with closing(Store(path)) as store, store.transaction() as db:
        if args.command == "stats":
            rows = stats(db)
            print(json.dumps(rows) if args.json else render_stats(rows))
            return
        if args.command == "export":
            count = export(db, _one_revision(db, args), args.out)
            print(f"Wrote {count} promoted program(s) to {args.out}")
        else:
            reports = [
                describe_task(db, version) for version in revisions(db, args.name, args.revision)
            ]
            if args.contract:
                if any("contract" not in report for report in reports):
                    raise GraceError("incompatible contract version")
                print(
                    json.dumps(
                        [{"revision": r["revision"], **r["contract"]} for r in reports], indent=2
                    )
                )
            else:
                print(json.dumps(reports) if args.json else "\n\n".join(map(render_task, reports)))


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(prog="grace", description=__doc__)
    commands = root.add_subparsers(dest="command", required=True)
    db = argparse.ArgumentParser(add_help=False)
    db.add_argument(
        "--db", help="SQLite path (default .grace/grace.sqlite3, live demo .grace/live.sqlite3)"
    )
    demo = commands.add_parser("demo", parents=[db], help="learn two synthetic menu formats")
    demo.add_argument("--provider", choices=["fixture", "live"], default="fixture")
    demo.add_argument(
        "--step", action="store_true", help="pause at the discovery and shadow stages"
    )
    demo.add_argument("--model", help="live model name (GRACE_MODEL)")
    demo.add_argument("--base-url", help="live API root including /v1 (OPENAI_BASE_URL)")
    run = commands.add_parser(
        "run", parents=[db], help="run a saved portable function offline on JSON stdin"
    )
    info = commands.add_parser("inspect", parents=[db], help="show guards, trees and evidence")
    info.add_argument("--contract", action="store_true", help="print the saved prompt and schemas")
    usage = commands.add_parser("stats", parents=[db], help="aggregate requests by provider")
    generate = commands.add_parser("export", parents=[db], help="write a standalone Python program")
    generate.add_argument("--out", required=True, type=Path)
    generate.add_argument(
        "--native", action="store_true", help="compile a host-specific executable with Nuitka"
    )
    for sub in (run, info, generate):
        sub.add_argument("name")
        sub.add_argument("--revision", default="", help="revision prefix")
    for sub in (info, usage):
        sub.add_argument("--json", action="store_true", help="emit machine-readable JSON")
    return root


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    live = args.command == "demo" and args.provider == "live"
    path = args.db or (LIVE_DB if live else DEFAULT_DB)
    try:
        if args.command == "demo":
            _demo(args, path)
        elif not Path(path).expanduser().is_file():
            raise GraceError("database does not exist; run a demo or train a function first")
        elif args.command == "run":
            _run(args, path)
        else:
            _report(args, path)
    except GraceError as exc:
        print(f"grace: {exc}", file=sys.stderr)
        return 2
    except FileExistsError:
        print("grace: output exists; choose a new --out path", file=sys.stderr)
        return 2
    except (OSError, sqlite3.Error, ValueError, TypeError):
        print("grace: unable to read or write the database or program", file=sys.stderr)
        return 2
    return 0
