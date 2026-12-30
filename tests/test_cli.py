import json
import os
import subprocess
import sys
from pathlib import Path

from grace.demo import DOLLARS
from grace.menu import MATCH, normalize_menu
from tests.test_lifecycle import padded


def cli(root, *args, stdin=""):
    return subprocess.run(
        [sys.executable, "-I", "-m", "grace", *args],
        input=stdin,
        capture_output=True,
        text=True,
        env={},
        cwd=root,
    )


def test_demo_restart_metrics_and_export(tmp_path):
    demo = cli(tmp_path, "demo", "--provider", "fixture")
    assert demo.returncode == 0, demo.stderr
    assert "synthetic fixture" in demo.stdout
    assert "teacher agreement (unverified)" in demo.stdout
    assert "verified 2/2 → promoted #2" in demo.stdout
    assert "local A" in demo.stdout
    assert "model_calls=0" in demo.stdout
    db = tmp_path / ".grace/grace.sqlite3"
    if os.name == "posix":
        assert db.stat().st_mode & 0o077 == 0
    data = {
        "currency": "USD",
        "unit": "dollars",
        "items": [{"sku": "006", "title": "  New 🍵  ", "price": "0.09"}],
    }
    run = cli(tmp_path, "run", "normalize_menu", stdin=json.dumps(data))
    assert run.returncode == 0
    assert json.loads(run.stdout) == {"items": [{"id": "006", "name": "New 🍵", "price_cents": 9}]}
    assert "local" in run.stderr and "model_calls=0" in run.stderr
    assert 'cents(row["price"])' in run.stderr
    fail = cli(tmp_path, "run", "normalize_menu", stdin=json.dumps({**data, "unit": "cents"}))
    assert fail.returncode == 2 and fail.stdout == ""
    assert "unit" in fail.stderr and "New" not in fail.stderr and "model_calls=0" in fail.stderr
    invalid = cli(tmp_path, "run", "normalize_menu", stdin='{"a":"secret","a":1}')
    assert invalid.returncode == 2 and "secret" not in invalid.stderr
    inspection = cli(tmp_path, "inspect", "normalize_menu")
    assert "verified=2/2" in inspection.stdout and "mismatches=0" in inspection.stdout
    assert "USD" in inspection.stdout and "Tea" not in inspection.stdout
    contract = cli(tmp_path, "inspect", "normalize_menu", "--contract")
    assert contract.returncode == 0 and "Tea" not in contract.stdout
    [task] = json.loads(contract.stdout)
    assert task["instructions"] == normalize_menu.contract.instructions
    assert task["schema"]["$defs"]["Item"]["properties"]["price_cents"]["type"] == "integer"
    rows = {row["provider"]: row for row in json.loads(cli(tmp_path, "stats", "--json").stdout)}
    assert rows["fixture"]["provider_calls"] == 8
    assert rows["fixture"]["cold_ms"] > 0 and rows["fixture"]["warm_ms"] > 0
    assert rows["offline"]["model_calls"] == 0 and rows["offline"]["errors"] == 1
    assert rows["offline"]["local_fraction"] == 0.5
    export = cli(tmp_path, "export", "normalize_menu", "--out", "menu.py")
    assert export.returncode == 0
    script = tmp_path / "menu.py"
    assert script.exists()
    assert "Tea" not in script.read_text() and "Chai" not in script.read_text()
    assert "exists" in cli(tmp_path, "export", "normalize_menu", "--out", "menu.py").stderr
    assert "Existing state" in cli(tmp_path, "demo").stdout


def test_inspect_shows_counterexample_without_data(tmp_path):
    db = tmp_path / "example.db"
    fn = normalize_menu.bind(db=db, match=MATCH)
    for raw, answer in DOLLARS.discovery:
        fn.observe(raw, answer)
    for raw, answer in DOLLARS.verified:
        fn.verify(raw, answer)
    raw, answer = padded(77, True)
    fn.correct(raw, answer)
    fn.close()
    rendered = cli(tmp_path, "inspect", "normalize_menu", "--db", str(db)).stdout
    assert "counterexample sample #" in rendered
    assert "quarantined" in rendered and "mismatches=1" in rendered
    assert "at items[0].id" in rendered
    assert "name77" not in rendered
    assert (
        cli(tmp_path, "export", "normalize_menu", "--db", str(db), "--out", "out.py").returncode
        == 2
    )
    assert not Path(tmp_path / "out.py").exists()


def test_cli_can_run_a_saved_scalar_and_refuses_to_choose_a_revision(tmp_path):
    from contextlib import closing

    import grace
    from tests.test_generic import NAMES, key, teach

    for tag in ("first", "second"):
        with closing(
            key.bind(
                db=tmp_path / "keys.db",
                revision=tag,
                policy=grace.Policy(operations=("trim|lower",)),
            )
        ) as fn:
            teach(fn, NAMES[:3], NAMES[3:])
            prefix = fn.revision[:12]
    args = ["key", "--db", "keys.db"]
    ambiguous = cli(tmp_path, "run", *args, stdin='"  X "')
    assert ambiguous.returncode == 2 and "multiple revisions" in ambiguous.stderr
    reject = cli(tmp_path, "export", *args, "--out", "bad.py")
    assert reject.returncode == 2 and not (tmp_path / "bad.py").exists()
    result = cli(tmp_path, "run", *args, "--revision", prefix, stdin='"  X "')
    assert result.returncode == 0 and json.loads(result.stdout) == "x"
    assert "lower(trim(input))" in result.stderr and "model_calls=0" in result.stderr


def test_cli_generic_nested_without_application_code(tmp_path):
    source = Path(__file__).resolve().parents[1] / "examples"
    subprocess.run(
        [sys.executable, "-I", str(source / "sensors.py"), "--db", "sensors.db"],
        cwd=tmp_path,
        capture_output=True,
        env={},
        check=True,
    )
    result = cli(
        tmp_path,
        "run",
        "normalize_batch",
        "--db",
        "sensors.db",
        stdin=(source / "batch.json").read_text(),
    )
    assert result.returncode == 0 and json.loads(result.stdout)["transmitted_bytes"] == 16
    assert "sum_int" in result.stderr and "model_calls=0" in result.stderr
    assert "examples.sensors" not in result.stderr


def test_offline_run_and_export_cannot_bypass_trusted_answers(tmp_path):
    from contextlib import closing

    import pytest

    import grace
    from examples.self_healing import FRESH, ORIGINAL, count_jobs
    from tests.test_repair import prepare

    db = tmp_path / "label.db"
    prepare(db)
    raw, label = FRESH[1]
    out = tmp_path / "known-bad.py"
    with closing(count_jobs(db)) as fn:
        fn.reserve(raw, label)
        with pytest.raises(grace.GraceError, match="reserved case"):
            fn.export(out)
        assert not out.exists()
    args = ["count_jobs", "--db", str(db)]
    result = cli(tmp_path, "run", *args, stdin=json.dumps(raw))
    assert result.returncode == 2 and result.stdout == ""
    assert "trusted label" in result.stderr and "model_calls=0" in result.stderr
    other = cli(tmp_path, "run", *args, stdin=json.dumps(ORIGINAL[0][0]))
    assert json.loads(other.stdout) == ORIGINAL[0][1]
