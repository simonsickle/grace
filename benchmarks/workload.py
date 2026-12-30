"""Independent test oracle. Generate canonical menus first, and only then encode."""

from __future__ import annotations

from random import Random
from typing import Any, Literal

Document = dict[str, Any]
Pair = tuple[Document, Document]
Format = Literal["A", "B"]

_NAMES = (
    "Tea",
    "Café",
    "辣子鸡",
    "Crème brûlée",
    "🍵 Matcha",
    "נענע",
    "E\u0301clair",
    "Fish & Chips",
)
_PADS = ("  ", "\n\t", "\u00a0", "\u2003", "\t ", "")


def canonical(series: str, count: int, seed: int, *, empties: bool = False) -> list[Document]:
    rng = Random(seed)
    menus: list[Document] = []
    for index in range(count):
        rows = []
        size = 0 if empties and index < 2 else 1 + index % 7
        for j in range(size):
            key = f"00{series}{index:05}{j}"
            if (index + j) % 9 == 0:
                key = f" {key} "
            cents = rng.choice((0, 1, 29, 109, 350, 10_999, rng.randint(2, 999_999)))
            rows.append({"id": key, "name": rng.choice(_NAMES), "price_cents": cents})
        menus.append({"items": rows})
    return menus


def encode(format: Format, menu: Document, index: int) -> Document:
    rows = []
    for j, item in enumerate(menu["items"]):
        padded = _PADS[(index + j) % len(_PADS)] + item["name"] + _PADS[j % len(_PADS)]
        if format == "A":
            dollars, cents = divmod(item["price_cents"], 100)
            text = f"{dollars}.{cents:02d}"
            if index % 3 == 1:
                text = text.rstrip("0").rstrip(".")
            rows.append({"sku": item["id"], "title": padded, "price": text})
        else:
            rows.append({"id": item["id"], "name": padded, "amount": item["price_cents"]})
    if format == "A":
        return {"items": rows, "unit": "dollars", "currency": "USD"}
    return {"products": rows, "unit": "cents", "currency": "USD"}


def split(format: Format, series: str, count: int, seed: int) -> list[Pair]:
    menus = canonical(series, count, seed)
    return [(encode(format, menu, index), menu) for index, menu in enumerate(menus)]


def final_set(count: int, seed: int) -> list[Pair]:
    menus = canonical("final", count, seed, empties=True)
    return [(encode("A" if i % 2 == 0 else "B", menu, i), menu) for i, menu in enumerate(menus)]
