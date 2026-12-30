"""Check that the documented programs and process boundaries are real."""

import ast
import json
import re
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import grace
from grace.demo import CENTS, DOLLARS, fixtures
from grace.menu import MATCH, normalize_menu
from tests.test_lifecycle import train

ROOT = Path(__file__).resolve().parents[1]


def test_readme_code_is_runnable(tmp_path):
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    code = re.findall(r"```python\n(.*?)```", readme, re.DOTALL)
    assert len(code) == 2
    for snippet, example, expected in zip(
        code,
        ("prompt_menu.py", "text_key.py"),
        ("'price_cents': 409", "lower(trim(input))"),
        strict=True,
    ):
        assert snippet == (ROOT / "examples" / example).read_text(encoding="utf-8")
        result = subprocess.run(
            [sys.executable, "-I", str(ROOT / "examples" / example)],
            env={},
            cwd=tmp_path,
            capture_output=True,
            text=True,
            check=True,
        )
        assert expected in result.stdout


def test_export_with_network_and_external_imports_denied(tmp_path):
    script = tmp_path / "program.py"
    with closing(
        normalize_menu.bind(db=":memory:", match=MATCH, provider=grace.Fixture(fixtures()))
    ) as fn:
        train(fn, DOLLARS)
        train(fn, CENTS)
        fn.export(script)
    assert list(tmp_path.iterdir()) == [script]
    # The child's audit hook fails immediately if a dependency or network is requested.
    guard = """
import sys,runpy
def check(event, args):
    if event.startswith(('socket.', 'sqlite3.', 'subprocess.')):
        raise AssertionError(event)
    if event=='import' and args[0].split('.')[0] not in sys.stdlib_module_names:
        raise AssertionError('non-stdlib import')
sys.addaudithook(check)
sys.argv=sys.argv[1:]
runpy.run_path(sys.argv[0],run_name='__main__')
"""
    raw = (ROOT / "examples" / "new-menu.json").read_bytes()
    p = subprocess.run(
        [sys.executable, "-I", "-S", "-c", guard, script.name],
        cwd=tmp_path,
        env={},
        input=raw,
        capture_output=True,
        check=True,
    )
    assert [r["price_cents"] for r in json.loads(p.stdout)["items"]] == [219, 7, 0]


def test_grammar_has_no_example_dependencies():
    for name in ("language", "learn", "portable", "policy", "training", "engine", "export"):
        source = (ROOT / "src" / "grace" / f"{name}.py").read_text(encoding="utf-8")
        module = ast.parse(source)
        literals = {
            node.value
            for node in ast.walk(module)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        }
        assert literals.isdisjoint(
            {"normalize_menu", "price_cents", "sku", "products", "normalize_batch", "duration_ms"}
        )
        for node in ast.walk(module):
            if isinstance(node, ast.ImportFrom):
                assert node.module not in ("menu", "demo", "grace.menu", "grace.demo")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"eval", "exec"}


def test_correction_walkthrough_runs_with_the_public_api(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", str(ROOT / "examples" / "recovery.py")],
        env={},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "Refused after quarantine" in result.stdout
    assert 'quarantined input["origin"]' in result.stdout
    assert 'promoted input["destination"]' in result.stdout
    assert "'regression': 3" in result.stdout
    assert "After recovery 10" in result.stdout
    assert "Fresh shipment 41" in result.stdout
    assert "provider_calls=0" in result.stdout


def test_self_healing_demo_runs_using_only_the_package(tmp_path):
    result = subprocess.run(
        [sys.executable, "-I", str(ROOT / "examples" / "self_healing.py")],
        env={},
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "→ repairing" in result.stdout
    assert "#2 quarantined" in result.stdout
    assert 'completed = input["run"]["current"]' in result.stdout
    offline = [row for row in result.stdout.splitlines() if row.startswith("restart")]
    assert len(offline) == 3 and all("local" in row and "calls=0" in row for row in offline)
