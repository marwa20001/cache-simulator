"""Run a cache on a trace file.

Trace format: one access per line, "r ADDRESS" or "w ADDRESS" (hex or decimal).

    python -m cachesim trace.txt --size 32768 --block 64 --ways 4 --policy lru
"""

from __future__ import annotations

import argparse
import sys

from .cache import Cache


def read_trace(path):
    out = []
    with open(path) as f:
        for n, line in enumerate(f, 1):
            line = line.split("#")[0].strip()
            if not line:
                continue
            kind, _, addr = line.partition(" ")
            if kind.lower() not in ("r", "w"):
                raise ValueError(f"line {n}: expected r or w, got {kind!r}")
            out.append((int(addr.strip(), 0), kind.lower() == "w"))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="cachesim")
    ap.add_argument("trace")
    ap.add_argument("--size", type=int, default=32768)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--ways", type=int, default=4)
    ap.add_argument("--policy", default="lru", choices=["lru", "fifo", "random"])
    ap.add_argument("--write-policy", default="write-back", choices=["write-back", "write-through"])
    args = ap.parse_args(argv)
    try:
        trace = read_trace(args.trace)
        c = Cache(args.size, args.block, args.ways, args.policy, args.write_policy)
    except (OSError, ValueError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    s = c.run(trace)
    print(f"cache: {args.size} B, {args.block} B blocks, {args.ways}-way, {c.sets} sets, {args.policy}, {args.write_policy}")
    print(f"accesses {s.accesses}  misses {s.misses}  miss rate {s.miss_rate:.2%}")
    print(f"compulsory {s.compulsory}  conflict/capacity {s.conflict_or_capacity}  "
          f"writebacks {s.writebacks}  write-through stores {s.memory_writes}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
