from copy import deepcopy

import pytest

import grace
from grace.demo import CENTS, DOLLARS, fixtures
from grace.menu import MATCH, normalize_menu


def train(fn, batch):
    for raw, expected in batch.discovery:
        assert fn(raw).model_dump() == expected
        assert fn.last.route == "teacher"
    assert fn.last.event.status == "shadow"
    assert fn(batch.shadow[0]).model_dump() == batch.shadow[1]
    assert fn.last.route == "teacher"
    assert fn.last.event.status == "shadow"
    for raw, expected in batch.verified:
        result = fn.verify(raw, expected)
    assert result.status == "promoted"


def test_independent_formats_and_warm_cache_quarantine(tmp_path):
    db = tmp_path / "state.sqlite"
    fn = normalize_menu.bind(db=db, match=MATCH, provider=grace.Fixture(fixtures()))
    train(fn, DOLLARS)
    offline = normalize_menu.bind(db=db, match=MATCH)
    assert offline(DOLLARS.probe[0]).model_dump() == DOLLARS.probe[1]
    with pytest.raises(grace.OfflineMiss):
        offline(CENTS.discovery[0][0])
    train(fn, CENTS)
    assert offline(CENTS.discovery[0][0]) == offline(DOLLARS.discovery[0][0])
    assert offline.last.provider_calls == 0
    with pytest.raises(grace.EvidenceError, match="agrees"):
        fn.correct(*DOLLARS.probe)
    raw, different = deepcopy(DOLLARS.probe)
    different["items"][0]["name"] = "Chai Latte"
    assert fn.correct(raw, different).status == "quarantined"
    with pytest.raises(grace.OfflineMiss):
        offline(DOLLARS.probe[0])
    assert offline(CENTS.probe[0]).model_dump() == CENTS.probe[1]
    assert offline.last.provider_calls == 0
    fn.close()
    offline.close()


def padded(n, strip):
    key = f" 00{n} "
    raw = {
        "items": [{"sku": key, "title": f" name{n} ", "price": f"{n}.50"}],
        "unit": "dollars",
        "currency": "USD",
    }
    expected = {
        "items": [
            {"id": key.strip() if strip else key, "name": f"name{n}", "price_cents": n * 100 + 50}
        ]
    }
    return raw, expected


def alias(n, use_alias=False, same=False):
    raw, answer = padded(n, False)
    row = raw["items"][0]
    row["alias"] = row["sku"] if same else f" alternate {n} "
    if use_alias:
        answer["items"][0]["id"] = row["alias"]
    return raw, answer


def test_replacement_earns_promotion(tmp_path):
    fn = normalize_menu.bind(db=tmp_path / "test.db", match=MATCH)
    # A teacher chose the wrong ID field. The first holdouts happen to agree on both.
    for i in range(3):
        result = fn.observe(*alias(i, True))
    assert result.status == "shadow"
    fn.verify(*alias(4, same=True))
    assert fn.verify(*alias(5, same=True)).status == "promoted"
    raw, expected = alias(6, False)
    assert fn(raw).model_dump() != expected
    assert fn.correct(raw, expected).status == "quarantined"
    with pytest.raises(grace.OfflineMiss):
        fn(raw)
    # The same wrong program cannot bypass the confirmed regression.
    for i in range(7, 10):
        result = fn.observe(*alias(i, True))
    assert result.status == "quarantined"
    assert "regression" in result.reason
    for i in range(10, 13):
        result = fn.observe(*alias(i, False))
    assert result.status == "shadow"
    with pytest.raises(grace.EvidenceError, match="fresh"):
        fn.verify(*alias(4, same=True))
    assert fn.verify(*alias(13, False)).status == "shadow"
    with pytest.raises(grace.OfflineMiss):
        fn(raw)
    assert fn.verify(*alias(14, False)).status == "promoted"
    assert fn(raw).model_dump() == expected
    fn.close()
