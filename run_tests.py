"""Run the discovered unittest suite in deterministic round-robin shards."""

from __future__ import annotations

import argparse
import sys
import unittest
from collections.abc import Iterator


def iter_tests(suite: unittest.TestSuite) -> Iterator[unittest.TestCase]:
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from iter_tests(item)
        else:
            yield item


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0, help="Zero-based shard index.")
    parser.add_argument("--shards", type=int, default=1, help="Total number of shards.")
    args = parser.parse_args()

    if args.shards < 1:
        parser.error("--shards must be at least 1.")
    if not 0 <= args.shard < args.shards:
        parser.error("--shard must be between 0 and --shards - 1.")

    discovered = list(iter_tests(unittest.defaultTestLoader.discover("tests")))
    selected = discovered[args.shard::args.shards]

    if not selected:
        print(
            f"No tests assigned to shard {args.shard + 1}/{args.shards} "
            f"({len(discovered)} tests discovered).",
            file=sys.stderr,
        )
        return 1

    print(
        f"Discovered {len(discovered)} tests; running {len(selected)} "
        f"in shard {args.shard + 1}/{args.shards}.",
        flush=True,
    )

    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(selected))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
