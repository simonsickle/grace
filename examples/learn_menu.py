from typing import Any

from pydantic import BaseModel

import grace
from grace.demo import DOLLARS


class Item(BaseModel):
    id: str
    name: str
    price_cents: int


class Menu(BaseModel):
    items: list[Item]


@grace.compile
def normalize_menu(raw: dict[str, Any]) -> Menu:
    """Normalize a USD menu. Preserve item order and string IDs.
    Trim names. Convert dollar amounts to integer cents exactly.
    Reject missing prices and unsupported currencies."""


normalize_menu = normalize_menu.bind(
    db=":memory:",
    match=("currency", "unit"),
    provider=grace.Fixture([*DOLLARS.discovery, DOLLARS.shadow]),
)

for raw, _ in [*DOLLARS.discovery, DOLLARS.shadow]:
    normalize_menu(raw)
    trace = normalize_menu.last
    assert trace is not None
    print(trace.event)

for raw, expected in DOLLARS.verified:
    print(normalize_menu.verify(raw, expected))

payload = {
    "currency": "USD",
    "unit": "dollars",
    "items": [{"sku": "002", "title": "  Oolong ", "price": "4.09"}],
}
menu = normalize_menu(payload)
print(menu.model_dump_json())
print(normalize_menu.last)
normalize_menu.close()
