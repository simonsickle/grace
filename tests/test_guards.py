import json
import subprocess
import sys
from contextlib import closing

import pytest
from pydantic import BaseModel, Field

import grace
from grace.demo import CENTS, DOLLARS, fixtures
from grace.menu import MATCH, normalize_menu
from tests.test_lifecycle import train


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    root = tmp_path_factory.mktemp("guards")
    state = root / "learn.sqlite"
    exported = root / "standalone.py"
    with closing(
        normalize_menu.bind(db=state, match=MATCH, provider=grace.Fixture(fixtures()))
    ) as fn:
        train(fn, DOLLARS)
        train(fn, CENTS)
        fn.export(exported)
    with closing(normalize_menu.bind(db=state, match=MATCH)) as offline:
        yield offline, exported


def standalone(path, raw):
    return subprocess.run(
        [sys.executable, "-I", "-S", str(path)],
        env={},
        cwd=path.parent,
        input=json.dumps(raw),
        text=True,
        capture_output=True,
    )


A = {"currency": "USD", "unit": "dollars"}
B = {"currency": "USD", "unit": "cents"}
ROW = {"sku": "009", "title": "  🍕  ", "price": "2.05"}
PRODUCT = {"id": "010", "name": " Sopa ", "amount": 210}


@pytest.mark.parametrize(
    "bad",
    [
        {},
        A,
        {**A, "items": None},
        {**A, "items": {}},
        {**A, "items": [{"sku": "1", "title": "tea"}]},
        {**A, "items": [ROW, {"sku": "009", "title": "tea"}]},
        {**A, "items": [ROW, None]},
        {**A, "items": [ROW, 42]},
        {**A, "items": [ROW, []]},
        {**A, "items": [ROW, {**ROW, "sku": 9}]},
        {**A, "items": [{**ROW, "title": False}]},
        {**A, "items": [ROW, {**ROW, "added": 9}]},
        {**A, "items": [ROW], "new": 1},
        {**A, "items": [ROW], "currency": "CAD"},
        {**B, "products": [PRODUCT], "currency": "EUR"},
        {**B, "items": [ROW]},
        {**A, "products": [PRODUCT]},
        {**A, "items": [ROW], "unit": "DOLLARS"},
        {"currency": "USD", "items": [ROW]},
        {**B, "products": [PRODUCT, {**PRODUCT, "amount": True}]},
        {**B, "products": [{**PRODUCT, "amount": 210.0}]},
        {**B, "products": [{**PRODUCT, "amount": "210"}]},
        *[
            {**A, "items": [ROW, {**ROW, "price": price}]}
            for price in (
                1,
                0.29,
                None,
                False,
                "",
                " 3.50",
                "\uff11.\uff15\uff10",
                "1,00",
                "1e2",
                "1.001",
                "1.0001",
                "NaN",
                "inf",
                "-$2.00",
            )
        ],
    ],
)
def test_bad_inputs_never_escape_either_runtime(compiled, bad):
    fn, path = compiled
    with pytest.raises(grace.OfflineMiss):
        fn(bad)
    assert fn.last.provider_calls == 0 and fn.last.route == "error"
    out = standalone(path, bad)
    assert out.returncode == 2 and out.stdout == ""
    assert "refused" in out.stderr and "Traceback" not in out.stderr


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        DOLLARS.discovery[0],
        CENTS.discovery[0],
        ({**A, "items": []}, {"items": []}),
        ({**B, "products": []}, {"items": []}),
        (
            {
                **A,
                "items": [
                    {**ROW, "price": "0000.000"},
                    {**ROW, "price": "0.29000"},
                    {**ROW, "price": "123456789012345678901234567890.01"},
                    {**ROW, "price": "-0.05"},
                ],
            },
            {
                "items": [
                    {"id": "009", "name": "🍕", "price_cents": n}
                    for n in (0, 29, 12345678901234567890123456789001, -5)
                ]
            },
        ),
    ],
)
def test_edge_cases(compiled, raw, expected):
    fn, path = compiled
    assert fn(raw).model_dump() == expected
    out = standalone(path, raw)
    assert out.returncode == 0 and json.loads(out.stdout) == expected


def test_ambiguous_empty_array(tmp_path):
    def extra(pair):
        raw, answer = pair
        return {**raw, "items": [{**row, "stock": True} for row in raw["items"]]}, answer

    with closing(normalize_menu.bind(db=tmp_path / "db", match=MATCH)) as fn:
        for transform in (lambda x: x, extra):
            for pair in DOLLARS.discovery:
                fn.observe(*transform(pair))
            for pair in DOLLARS.verified:
                event = fn.verify(*transform(pair))
            assert event.status == "promoted"
        empty = {**A, "items": []}
        with pytest.raises(grace.OfflineMiss, match="ambiguous"):
            fn(empty)
        path = tmp_path / "both.py"
        fn.export(path)
        assert "ambiguous" in standalone(path, empty).stderr


class LimitedItem(BaseModel):
    id: str
    name: str
    price_cents: int = Field(ge=0, le=2000)


class LimitedMenu(BaseModel):
    items: list[LimitedItem]


@grace.compile
def bounded(raw: dict) -> LimitedMenu:
    """Normalize a small USD menu."""


def test_output_validation_and_no_weaker_export(tmp_path):
    path = tmp_path / "state"
    with closing(bounded.bind(db=path, match=MATCH, provider=grace.Fixture(fixtures()))) as fn:
        train(fn, DOLLARS)
        with pytest.raises(grace.GraceError, match="plain"):
            fn.export(tmp_path / "unsafe.py")
        expensive = {**A, "items": [{**ROW, "price": "99.00"}]}
        with pytest.raises(grace.TeacherError):
            fn(expensive)
        assert "validation" in fn.last.reason and fn.last.provider_calls == 1
    with (
        closing(bounded.bind(db=path, match=MATCH)) as fn,
        pytest.raises(grace.OfflineMiss, match="validation"),
    ):
        fn(expensive)


def test_late_row_diagnostic_has_index_without_customer_data(compiled):
    fn, path = compiled
    bad = {**A, "items": [ROW, {**ROW, "title": "private-word", "price": "fractional"}]}
    with pytest.raises(grace.OfflineMiss) as exc:
        fn(bad)
    for message in (str(exc.value), standalone(path, bad).stderr):
        assert "row[1]" in message
        assert "private-word" not in message
