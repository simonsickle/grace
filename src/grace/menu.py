"""Menu contract used by the CLI. No examples or provider required for replay."""

from pydantic import BaseModel

from .engine import compile
from .portable import Document


class Item(BaseModel):
    id: str
    name: str
    price_cents: int


class Menu(BaseModel):
    items: list[Item]


@compile
def normalize_menu(raw: Document) -> Menu:  # type: ignore[empty-body]
    """Normalize a USD menu. Preserve item order and string IDs.
    Trim names. Convert dollar amounts to integer cents exactly.
    Reject missing prices and unsupported currencies."""


MATCH = ("currency", "unit")
