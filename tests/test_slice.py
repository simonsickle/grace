import grace
from grace.menu import MATCH, normalize_menu


def pair(key: str, name: str, price: str, amount: int):
    return (
        {
            "currency": "USD",
            "unit": "dollars",
            "items": [{"sku": key, "title": name, "price": price}],
        },
        {"items": [{"id": key, "name": name.strip(), "price_cents": amount}]},
    )


def test_first_format(tmp_path):
    db = tmp_path / "learn.db"
    discovery = [
        pair("007", "  Tea  ", "3.50", 350),
        pair(" 02 ", "Milk", "0.29", 29),
        pair("菜", " 汤", "1.2", 120),
        pair("004", "Lunch", "3", 300),
    ]
    fn = normalize_menu.bind(db=db, provider=grace.Fixture(discovery), match=MATCH)
    for raw, expected in discovery:
        assert fn(raw).model_dump() == expected
        print(fn.last)
        assert fn.last.route == "teacher"
    assert fn.last.event.status == "shadow"
    assert fn.verify(*pair("035", " Salade", "4.50", 450)).status == "shadow"
    assert fn.verify(*pair("036", "Bread", "0", 0)).status == "promoted"
    fn.close()
    offline = normalize_menu.bind(db=db, match=MATCH)
    raw, expected = pair("009", "  🫖 Té ", "19.99", 1999)
    assert offline(raw).model_dump() == expected
    print(offline.last)
    assert offline.last.route == "local"
    assert offline.last.provider_calls == 0
    offline.close()
