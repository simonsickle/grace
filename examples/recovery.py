"""Demonstrate a blind spot in hand-picked holdouts and how to recover."""

from contextlib import closing

import grace


@grace.compile
def delivery_zone(shipment: dict[str, int]) -> int:
    """Return the destination zone of the shipment."""


def main() -> None:
    # This synthetic teacher consistently makes the same mistake.
    discovery = [
        ({"origin": 1, "destination": 2}, 1),
        ({"origin": 3, "destination": 4}, 3),
        ({"origin": 5, "destination": 6}, 5),
    ]
    with closing(delivery_zone.bind(db=":memory:", provider=grace.Fixture(discovery))) as fn:
        for shipment, _ in discovery:
            fn(shipment)
        # These labels are correct, but both shipments stay within one zone.
        print(fn.verify({"origin": 7, "destination": 7}, 7))
        print(fn.verify({"origin": 8, "destination": 8}, 8))
        fn.provider = None
        cross_zone = {"origin": 9, "destination": 10}
        print("Before correction", fn(cross_zone))
        print(fn.correct(cross_zone, 10))
        try:
            fn(cross_zone)
        except grace.OfflineMiss as exc:
            print("Refused after quarantine", exc)
        else:
            raise AssertionError("revoked code served a request")

        # Supply new discovery labels. Old checks are now regressions.
        print(fn.observe({"origin": 11, "destination": 12}, 12))
        print(fn.observe({"origin": 13, "destination": 14}, 14))
        print(fn.observe({"origin": 15, "destination": 16}, 16))
        print(fn.verify({"origin": 17, "destination": 18}, 18))
        print(fn.verify({"origin": 19, "destination": 20}, 20))
        for program in fn.inspect()["formats"][0]["programs"]:
            print(program["status"], program["expression"], program["passed"])
        print("After recovery", fn(cross_zone))
        print("Fresh shipment", fn({"origin": 52, "destination": 41}))
        print(fn.last)


if __name__ == "__main__":
    main()
