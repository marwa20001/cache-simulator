"""Reproduce the experiments in the README.

    python -m cachesim.experiments
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from .cache import Cache, TwoLevel
from .traces import matmul, matmul_blocked, random_access

N = 48  # 48x48 doubles: each matrix is 18 KiB


def main(out="results"):
    Path(out).mkdir(exist_ok=True)
    t0 = time.time()
    res = {"matrix_n": N}
    base = matmul(N, "ijk")
    res["accesses_per_matmul"] = len(base)

    grid = {}
    for size_kb in (1, 2, 4, 8, 16, 32, 64):
        for ways in (1, 2, 4, 8):
            s = Cache(size_kb * 1024, 64, ways).run(base)
            grid[f"{size_kb}KB_{ways}way"] = round(s.miss_rate, 4)
    res["size_vs_associativity_ijk"] = grid

    res["loop_order_8KB_2way"] = {o: round(Cache(8192, 64, 2).run(matmul(N, o)).miss_rate, 4)
                                  for o in ("ijk", "ikj", "jik", "jki", "kij", "kji")}
    res["blocking_8KB_2way"] = {"naive_ijk": res["loop_order_8KB_2way"]["ijk"]}
    for tile in (8, 16, 24):
        res["blocking_8KB_2way"][f"tile_{tile}"] = round(Cache(8192, 64, 2).run(matmul_blocked(N, tile)).miss_rate, 4)

    rnd = random_access(200_000, 64 * 1024, seed=1)
    res["replacement_random_trace_32KB_4way"] = {
        p: round(Cache(32768, 64, 4, p).run(rnd).miss_rate, 4) for p in ("lru", "fifo", "random")}
    res["replacement_matmul_4KB_4way"] = {
        p: round(Cache(4096, 64, 4, p).run(base).miss_rate, 4) for p in ("lru", "fifo", "random")}

    wb, wt = Cache(8192, 64, 2, write_policy="write-back"), Cache(8192, 64, 2, write_policy="write-through")
    wb.run(base), wt.run(base)
    res["write_policy_8KB_2way"] = {"write_back_lines_written": wb.stats.writebacks,
                                    "write_through_stores_to_memory": wt.stats.memory_writes}

    two = TwoLevel(Cache(8192, 64, 2), Cache(256 * 1024, 64, 8)).run(base)
    res["two_level"] = {"l1_miss_rate": round(two.l1.stats.miss_rate, 4),
                        "l2_local_miss_rate": round(two.l2.stats.miss_rate, 4),
                        "amat_cycles": round(two.amat(), 2),
                        "latencies": {"l1": 1, "l2": 10, "memory": 100}}
    res["seconds"] = round(time.time() - t0, 1)
    Path(out, "experiments.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
