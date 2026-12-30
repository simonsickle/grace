"""Run only in the restarted interpreter. No training labels or fixtures are read."""

import json
import statistics
import sys
from contextlib import closing
from time import perf_counter_ns

from grace import Contract
from grace.menu import MATCH, normalize_menu
from grace.portable import Document


class Disconnected:
    calls = 0

    def infer(self, task: Contract, raw: Document) -> object:
        self.calls += 1
        raise AssertionError("inference after freeze")


def main() -> None:
    teacher = Disconnected()
    elapsed = []
    local = 0
    with closing(normalize_menu.bind(db=sys.argv[1], match=MATCH, provider=teacher)) as fn:
        for line in sys.stdin.buffer:
            raw = json.loads(line)
            start = perf_counter_ns()
            answer = fn(raw)
            elapsed.append((perf_counter_ns() - start) / 1e6)
            if fn.last and fn.last.route == "local":
                local += 1
            print(answer.model_dump_json())
    print(
        json.dumps(
            {
                "local": local,
                "attempts": teacher.calls,
                "first_ms": elapsed[0],
                "mean_ms": statistics.mean(elapsed),
                "median_ms": statistics.median(elapsed),
                "p95_ms": sorted(elapsed)[(95 * len(elapsed) - 1) // 100],
            }
        ),
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
