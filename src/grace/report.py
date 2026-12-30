"""Read-only views. Never display a raw sample or a provider response."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter

from .errors import GraceError
from .language import ABI, Guard, Program
from .learn import Limits
from .policy import Policy, decision
from .portable import Document


def revisions(db: sqlite3.Connection, name: str, prefix: str = "") -> list[str]:
    rows = db.execute("SELECT revision FROM tasks WHERE name=? ORDER BY rowid", (name,))
    matches = [row["revision"] for row in rows if row["revision"].startswith(prefix)]
    if not matches:
        raise GraceError("no such learned task or revision in this database")
    return matches


def describe_task(db: sqlite3.Connection, revision: str) -> Document:
    task = db.execute("SELECT * FROM tasks WHERE revision=?", (revision,)).fetchone()
    spec = json.loads(task["contract"])
    if spec.get("abi") != ABI:
        return {"name": task["name"], "revision": revision, "abi": spec.get("abi"), "formats": []}
    settings = spec["policy"]
    policy = Policy(
        **{
            **settings,
            "limits": Limits(**settings["limits"]),
            "operations": tuple(settings["operations"]),
        }
    )
    formats = []
    for fmt in db.execute("SELECT * FROM formats WHERE revision=? ORDER BY id", (revision,)):
        programs = []
        for p in db.execute("SELECT * FROM programs WHERE format_id=? ORDER BY id", (fmt["id"],)):
            checks = db.execute(
                "SELECT c.kind, c.passed, c.sample_id FROM checks c WHERE program_id=?",
                (p["id"],),
            ).fetchall()
            passed = Counter(c["kind"] for c in checks if c["passed"])
            failures = [
                {"sample": c["sample_id"], "kind": c["kind"]} for c in checks if not c["passed"]
            ]
            program = Program.model_validate_json(p["tree"])
            programs.append(
                {
                    "id": p["id"],
                    "decision": decision(db, p, Guard.model_validate_json(fmt["guard"]), policy),
                    "generation": p["generation"],
                    "status": p["status"],
                    "note": p["note"],
                    "expression": program.render(),
                    "tree": program.model_dump(mode="json"),
                    "discovery": p["discovery_count"],
                    "passed": dict(passed),
                    "counterexamples": failures,
                }
            )
        sources = db.execute(
            """SELECT provenance,role,count(*) AS n FROM samples WHERE format_id=?
               GROUP BY provenance,role ORDER BY provenance,role""",
            (fmt["id"],),
        )
        formats.append(
            {
                "id": fmt["id"],
                "guard": json.loads(fmt["guard"]),
                "generation": fmt["generation"],
                "note": fmt["note"],
                "programs": programs,
                "samples": {f"{s['provenance']}/{s['role']}": s["n"] for s in sources},
            }
        )
    return {
        "name": task["name"],
        "revision": revision,
        "contract": spec["contract"],
        "policy": spec["policy"],
        "portable": spec["portable"],
        "abi": spec["abi"],
        "reserved": db.execute(
            "SELECT count(*) FROM holdouts WHERE revision=?", (revision,)
        ).fetchone()[0],
        "excluded": db.execute(
            "SELECT count(*) FROM excluded WHERE revision=?", (revision,)
        ).fetchone()[0],
        "formats": formats,
    }


def render_task(report: Document) -> str:
    lines = [f"{report['name']}  revision {report['revision'][:12]}"]
    if report["abi"] != ABI:
        return lines[0] + "  (incompatible program version)"
    policy = report["policy"]
    lines.append(
        f"  mode={policy['mode']}  operations=read,map,record"
        + "".join(f",{op}" for op in policy["operations"])
    )
    if report["reserved"]:
        lines.append(
            f"  {report['reserved']} independent holdout(s) reserved for future candidates"
        )
    if report["excluded"]:
        lines.append(f"  {report['excluded']} teacher response(s) excluded from learning")
    for fmt in report["formats"]:
        lines.append(f"  format {fmt['id']}  guard {json.dumps(fmt['guard'], sort_keys=True)}")
        lines.append("    samples " + "  ".join(f"{k}={v}" for k, v in fmt["samples"].items()))
        if not fmt["programs"] or fmt["generation"] > fmt["programs"][-1]["generation"]:
            lines.append(f"    observing  {fmt['note']}")
        for p in fmt["programs"]:
            counts = p["passed"]
            lines.extend(
                (
                    f"    #{p['id']} v{p['generation']} {p['status']}  {p['expression']}",
                    f"      discovery={p['discovery']}  shadow={counts.get('shadow', 0)}  "
                    f"verified={counts.get('verified', 0)}/{report['policy']['min_verified']}  "
                    f"regressions={counts.get('regression', 0)}  audits={counts.get('audit', 0)}  mismatches={len(p['counterexamples'])}",
                )
            )
            verdict = p["decision"]
            lines.append(
                f"      nodes={verdict['nodes']}/{report['policy']['limits']['nodes']}  "
                f"unique shadow inputs={verdict['unique_shadow']}"
            )
            if verdict["blockers"]:
                lines.append("      blocked by " + ", ".join(verdict["blockers"]))
            if verdict["verified"]:
                fields = "  ".join(
                    f"{key}={info['values']}/{info['required']}"
                    for key, info in verdict["coverage"].items()
                )
                lines.append("      distinct verified values / minimum  " + fields)
            if p["note"]:
                lines.append("      " + p["note"])
            for failure in p["counterexamples"]:
                lines.append(
                    f"      counterexample sample #{failure['sample']} ({failure['kind']})"
                )
    return "\n".join(lines)


def stats(db: sqlite3.Connection) -> list[Document]:
    rows = db.execute("""
        SELECT provider, count(*) AS requests, sum(attempted) AS provider_calls,
            sum(CASE WHEN provider='fixture' THEN 0 ELSE attempted END) AS model_calls,
            sum(max(0,attempted-1)) AS retries,
            sum(route='local') AS local, sum(route='error') AS errors,
            sum(reason='scheduled audit') AS audits,
            sum(attempted AND reason NOT IN ('shadow requires teacher','scheduled audit')) AS fallbacks,
            avg(CASE WHEN route='teacher' THEN elapsed_ms END) AS cold_ms,
            avg(CASE WHEN route='local' THEN elapsed_ms END) AS warm_ms,
            avg(route='local') AS local_fraction
        FROM requests GROUP BY provider ORDER BY provider
    """)
    return [dict(row) for row in rows]


def render_stats(rows: list[Document]) -> str:
    def ms(n: float | None) -> str:
        return "—" if n is None else f"{n:.3f} ms"

    return (
        "\n".join(
            f"{row['provider']}  requests={row['requests']}  provider_calls={row['provider_calls']}  "
            f"model_calls={row['model_calls']}  retries={row['retries']}  local={row['local']}  fallbacks={row['fallbacks']}  "
            f"audits={row['audits']}  errors={row['errors']}  served_locally={row['local_fraction']:.1%}\n"
            f"  mean cold {ms(row['cold_ms'])}   mean warm {ms(row['warm_ms'])}"
            for row in rows
        )
        or "No requests recorded."
    )
