from contextlib import closing

import pytest

import grace
from grace.demo import DOLLARS, fixtures
from grace.menu import MATCH, normalize_menu
from tests.test_generic import NAMES, key


def case(n, cents=350):
    return (
        {
            "currency": "USD",
            "unit": "cents",
            "products": [{"id": f" 0{n} ", "name": f" Tea {n} ", "amount": cents}],
        },
        {"items": [{"id": f" 0{n} ", "name": f"Tea {n}", "price_cents": cents}]},
    )


def test_every_output_field_must_vary_in_both_splits():
    with closing(normalize_menu.bind(db=":memory:", match=MATCH)) as fn:
        for i in range(5):
            event = fn.observe(*case(i))
        assert event.status == "observing" and "price_cents" in event.reason
        assert fn.observe(*case(5, 1)).status == "shadow"
        fn.verify(*case(6))
        event = fn.verify(*case(7))
        assert event.status == "shadow" and "price_cents" in event.reason
        p = fn.inspect()["formats"][0]["programs"][0]
        assert p["decision"]["eligible"] is False
        assert p["decision"]["coverage"]["items[].price_cents"]["values"] == 1
        with pytest.raises(grace.OfflineMiss):
            fn(case(9)[0])
        assert fn.verify(*case(8, 2)).status == "promoted"
        assert fn(case(9, 0)[0]).items[0].price_cents == 0


def test_unexercised_transform_needs_a_positive_witness_on_holdout():
    with closing(key.bind(db=":memory:", policy=grace.Policy(operations=("trim|lower",)))) as fn:
        for pair in NAMES[:3]:
            fn.observe(*pair)
        fn.verify(" Yellow ", "yellow")
        event = fn.verify(" Red ", "red")
        assert event.status == "promoted"
    with closing(key.bind(db=":memory:", policy=grace.Policy(operations=("trim|lower",)))) as fn:
        for pair in NAMES[:3]:
            fn.observe(*pair)
        fn.verify(" yellow ", "yellow")
        event = fn.verify(" red ", "red")
        assert event.status == "shadow" and "exercise lower" in event.reason
        assert fn.verify(" YELLOWISH ", "yellowish").status == "promoted"


def test_two_labels_for_same_input_block_an_unstable_format():
    with closing(normalize_menu.bind(db=":memory:", match=MATCH)) as fn:
        fn.observe(*case(1, 10))
        event = fn.observe(case(1, 10)[0], case(1, 11)[1])
        assert "conflicting" in event.reason and event.status == "blocked"
        for n in range(2, 10):
            assert fn.observe(*case(n, n)).status == "blocked"
        assert fn.inspect()["formats"][0]["programs"] == []
        for pair in DOLLARS.discovery:
            event = fn.observe(*pair)
        assert event.status == "shadow"


def test_explicit_teacher_only_and_shadow_only_cannot_promote(tmp_path):
    for mode in ("teacher", "shadow"):
        policy = grace.Policy(mode=mode)
        with closing(
            normalize_menu.bind(
                db=":memory:", match=MATCH, policy=policy, provider=grace.Fixture(fixtures())
            )
        ) as fn:
            for raw, _ in DOLLARS.discovery:
                fn(raw)
            if mode == "teacher":
                assert not fn.inspect()["formats"][0]["programs"]
            else:
                for pair in DOLLARS.verified:
                    event = fn.verify(*pair)
                assert event.status == "shadow" and "policy" in event.reason
            fn(DOLLARS.shadow[0])
            assert fn.last.route == "teacher"
            with pytest.raises(grace.GraceError):
                fn.export(tmp_path / "should-not-export.py")


def test_optional_shadow_floor_requires_distinct_inputs_in_addition_to_labels():
    policy = grace.Policy(min_shadow=2)
    teacher = grace.Fixture([DOLLARS.shadow, DOLLARS.probe])
    with closing(
        normalize_menu.bind(db=":memory:", match=MATCH, policy=policy, provider=teacher)
    ) as fn:
        for pair in DOLLARS.discovery:
            fn.observe(*pair)
        for pair in DOLLARS.verified:
            event = fn.verify(*pair)
        assert event.status == "shadow"
        for _ in range(4):
            fn(DOLLARS.shadow[0])
        assert fn.last.event.status == "shadow"
        fn(DOLLARS.probe[0])
        assert fn.last.route == "teacher" and fn.last.event.status == "promoted"
        fn(DOLLARS.probe[0])
        assert fn.last.route == "local"


@pytest.mark.parametrize(
    "ops", [("exec",), ("integer|trim",), ("lower", "lower"), ("trim|lower|upper|lower",)]
)
def test_operation_policy_is_closed(ops):
    with pytest.raises(ValueError):
        grace.Policy(operations=ops)


def test_only_exactly_pinned_dependencies_can_stay_constant():
    from pydantic import BaseModel

    class Labeled(BaseModel):
        region: str
        serial: int

    @grace.compile
    def tag(raw: dict) -> Labeled:
        """Preserve the region and serial."""

    def sample(n):
        return {"meta": {"area": "North"}, "id": n}, {"region": "North", "serial": n}

    with closing(tag.bind(db=":memory:", match=("meta.area",))) as fn:
        for i in range(3):
            fn.observe(*sample(i))
        fn.verify(*sample(3))
        assert fn.verify(*sample(4)).status == "promoted"
        assert fn(sample(5)[0]).region == "North"
        with pytest.raises(grace.OfflineMiss, match="literal"):
            fn({"meta": {"area": "South"}, "id": 6})

    with closing(
        tag.bind(db=":memory:", match=("meta.area",), policy=grace.Policy(operations=()))
    ) as fn:
        # A literal dotted key is distinct from a nested selector.
        for n in range(3):
            event = fn.observe(
                {"meta": {"area": "East"}, "meta.area": "North", "id": n}, sample(n)[1]
            )
        assert "variation at region" in event.reason


def test_min_shadow_does_not_credit_discovery_replays():
    with closing(
        normalize_menu.bind(
            db=":memory:",
            match=MATCH,
            policy=grace.Policy(min_shadow=1),
            provider=grace.Fixture(fixtures()),
        )
    ) as fn:
        for raw, _ in DOLLARS.discovery * 2:
            fn(raw)
        for pair in DOLLARS.verified:
            event = fn.verify(*pair)
        assert event.status == "shadow"
        fn(DOLLARS.shadow[0])
        assert fn.last.event.status == "promoted"


def test_exhausted_discovery_budget_never_returns_a_guess():
    with closing(
        normalize_menu.bind(
            db=":memory:", match=MATCH, policy=grace.Policy(limits=grace.Limits(examples=3))
        )
    ) as fn:
        for i in range(3):
            fn.observe(*case(i))
        event = fn.observe(*case(3, 29))
        assert "size limit" in event.reason
        with pytest.raises(grace.OfflineMiss):
            fn(case(4)[0])


def test_schema_and_grammar_have_different_revisions(tmp_path):
    original = normalize_menu.bind(db=tmp_path / "state", match=MATCH)
    for raw, expected in DOLLARS.discovery:
        original.observe(raw, expected)
    for raw, expected in DOLLARS.verified:
        original.verify(raw, expected)
    original.close()
    with closing(
        normalize_menu.bind(
            db=tmp_path / "state", match=MATCH, policy=grace.Policy(operations=("trim", "integer"))
        )
    ) as changed:
        assert changed.revision != original.revision
        with pytest.raises(grace.OfflineMiss):
            changed(DOLLARS.probe[0])


def test_holdout_cannot_just_repackage_previously_observed_rows():
    with closing(normalize_menu.bind(db=":memory:", match=MATCH)) as fn:
        for pair in DOLLARS.discovery:
            fn.observe(*pair)
        raw, expected = DOLLARS.discovery[-1]
        with pytest.raises(grace.EvidenceError, match="fresh records"):
            fn.verify({**raw, "items": raw["items"][:1]}, {"items": expected["items"][:1]})
        for pair in DOLLARS.verified:
            event = fn.verify(*pair)
        assert event.status == "promoted"
