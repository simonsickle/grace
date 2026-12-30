"""Synthetic menu questions and independent labels used only during the demo."""

from dataclasses import dataclass

from .learn import Pair


@dataclass(frozen=True)
class Round:
    discovery: list[Pair]
    shadow: Pair
    verified: list[Pair]
    probe: Pair


def _case(
    unit: str, inputs: list[tuple[str, str, str | int]], labels: list[tuple[str, str, int]]
) -> Pair:
    # The two sides are hand-labeled independently. No conversion or trimming here.
    if unit == "dollars":
        raw = {"items": [dict(sku=a, title=b, price=c) for a, b, c in inputs]}
    else:
        raw = {"products": [dict(id=a, name=b, amount=c) for a, b, c in inputs]}
    expected = {"items": [dict(id=a, name=b, price_cents=c) for a, b, c in labels]}
    return {"currency": "USD", "unit": unit, **raw}, expected


DOLLARS = Round(
    discovery=[
        _case("dollars", [("007", "  Tea  ", "3.50")], [("007", "Tea", 350)]),
        _case("dollars", [(" 02 ", "Udon", "12.9")], [(" 02 ", "Udon", 1290)]),
        _case(
            "dollars",
            [("水", " Water", "0"), ("09", "Café  ", "0.29")],
            [("水", "Water", 0), ("09", "Café", 29)],
        ),
    ],
    shadow=_case("dollars", [("98", " Jam  ", "1.05")], [("98", "Jam", 105)]),
    verified=[
        _case(
            "dollars",
            [("011", "  Bun", "1.01"), ("豆", "豆腐 ", "8")],
            [("011", "Bun", 101), ("豆", "豆腐", 800)],
        ),
        _case("dollars", [(" 4", "  Açai ", "14.10")], [(" 4", "Açai", 1410)]),
    ],
    probe=_case("dollars", [("008", "   Chai ", "2.03")], [("008", "Chai", 203)]),
)

CENTS = Round(
    discovery=[
        _case("cents", [("007", "Tea", 350)], [("007", "Tea", 350)]),
        _case("cents", [(" 5", "  Soup", 190)], [(" 5", "Soup", 190)]),
        _case(
            "cents", [("B", "Ice ", 0), ("B2", " 辣酱 ", 20)], [("B", "Ice", 0), ("B2", "辣酱", 20)]
        ),
    ],
    shadow=_case("cents", [("12", "Rice  ", 225)], [("12", "Rice", 225)]),
    verified=[
        _case(
            "cents",
            [("006", " Sushi", 985), ("A", "Miso ", 101)],
            [("006", "Sushi", 985), ("A", "Miso", 101)],
        ),
        _case("cents", [(" 0 ", "  Crème ", 2)], [(" 0 ", "Crème", 2)]),
    ],
    probe=_case("cents", [("001", "   Matcha ", 429)], [("001", "Matcha", 429)]),
)


RETURNING = _case("dollars", [("003", "  Soba ", "8.30")], [("003", "Soba", 830)])


def fixtures() -> list[Pair]:
    """Only discovery and unverified shadow requests are available to the fixture."""
    return [*DOLLARS.discovery, DOLLARS.shadow, *CENTS.discovery, CENTS.shadow]
