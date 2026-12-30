import grace
from grace.demo import CENTS, DOLLARS, fixtures

read_menu = grace.prompt(
    "Normalize a USD menu. Require the requested currency. Keep item order and "
    "string IDs. Trim names and return exact integer cents. Reject missing prices.",
    name="read_menu",
    inputs={"menu": dict, "currency": str},
    output={"items": [{"id": str, "name": str, "price_cents": int}]},
    match=("menu.currency", "menu.unit", "currency"),
    policy=grace.Policy(min_shadow=1),
    provider=grace.Fixture([({"menu": m, "currency": "USD"}, y) for m, y in fixtures()]),
    db=":memory:",
)

for batch in (DOLLARS, CENTS):
    for menu, expected in batch.verified:
        read_menu.reserve({"menu": menu, "currency": "USD"}, expected)
    for menu, _ in [*batch.discovery, batch.shadow]:
        read_menu(menu=menu, currency="USD")

read_menu.provider = None
fresh = {
    "currency": "USD",
    "unit": "dollars",
    "items": [{"sku": "002", "title": "  Oolong ", "price": "4.09"}],
}
print(read_menu(menu=fresh, currency="USD"))
print(read_menu.last)
read_menu.close()
