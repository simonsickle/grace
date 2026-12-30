"""Nested records, nested maps, an aggregate and a developer-selected grammar."""

import argparse
from contextlib import closing
from typing import Any

from pydantic import BaseModel

import grace


class Station(BaseModel):
    name: str
    version: int


class Channel(BaseModel):
    label: str
    readings: list[int]


class Batch(BaseModel):
    station: Station
    channels: list[Channel]
    transmitted_bytes: int


@grace.compile
def normalize_batch(raw: dict[str, Any]) -> Batch:
    """Keep the schema version. Trim and lowercase the station and channel names.
    Preserve channel order. Parse millisecond readings as base-10 integers.
    Report the sum of the frame sizes in bytes."""


POLICY = grace.Policy(operations=("trim", "lower", "trim|lower", "integer", "sum_int"))
MATCH = ("header.version", "streams[].unit")


def case(
    site: str,
    stream: str,
    readings: list[str],
    frames: list[int],
    name: str,
    label: str,
    values: list[int],
    total: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    # Both sides are labeled independently. The helper just assembles records.
    raw = {
        "header": {"version": 2, "site": site},
        "streams": [{"name": stream, "unit": "ms", "data": readings}],
        "frames": frames,
    }
    expected = {
        "station": {"name": name, "version": 2},
        "channels": [{"label": label, "readings": values}],
        "transmitted_bytes": total,
    }
    return raw, expected


DISCOVERY = [
    case(" East ", " PING ", ["001", "20"], [7, 20], "east", "ping", [1, 20], 27),
    case("WEST  ", "Read ", ["8"], [4, 8, 1], "west", "read", [8], 13),
    case(" Bay", " Write", ["12", "0"], [8, 11], "bay", "write", [12, 0], 19),
]
VERIFIED = [
    case(" SOUTH ", " Load ", ["009"], [9, 3], "south", "load", [9], 12),
    case("North ", " SEND ", ["17", "6"], [7, 7], "north", "send", [17, 6], 14),
]
PROBE = {
    "header": {"version": 2, "site": "  HÉLIO "},
    "streams": [
        {"name": " GET ", "unit": "ms", "data": ["23", "0"]},
        {"name": " Send", "unit": "ms", "data": ["004"]},
    ],
    "frames": [10, 2, 1, 3],
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--db", default=":memory:", help="optional SQLite path for the learned function"
    )
    args = parser.parse_args()
    with closing(normalize_batch.bind(db=args.db, match=MATCH, policy=POLICY)) as fn:
        if not fn.inspect()["formats"]:
            for pair in DISCOVERY:
                print(fn.observe(*pair))
            for pair in VERIFIED:
                print(fn.verify(*pair))
        print("normalize_batch  revision", fn.revision[:12])
        print(fn.inspect()["formats"][0]["programs"][0]["expression"])
        print(fn(PROBE).model_dump_json())
        print(fn.last)


if __name__ == "__main__":
    main()
