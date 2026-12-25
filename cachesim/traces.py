"""Address traces from simple programs, generated in Python.

Each trace is a list of (address, is_write) for 8-byte doubles in row-major arrays.
"""

from __future__ import annotations

import random

ELEM = 8


def matmul(n: int, order: str = "ijk", base_a=0x10000, base_b=0x200000, base_c=0x400000):
    """C = A x B with the given loop order; every access to A, B and C is traced."""
    a = lambda i, j: base_a + (i * n + j) * ELEM  # noqa: E731
    b = lambda i, j: base_b + (i * n + j) * ELEM  # noqa: E731
    c = lambda i, j: base_c + (i * n + j) * ELEM  # noqa: E731
    out = []
    loops = {"ijk": "ijk", "ikj": "ikj", "jik": "jik", "jki": "jki", "kij": "kij", "kji": "kji"}[order]
    rng = range(n)
    for x in rng:
        for y in rng:
            for z in rng:
                idx = dict(zip(loops, (x, y, z)))
                i, j, k = idx["i"], idx["j"], idx["k"]
                out += [(c(i, j), False), (a(i, k), False), (b(k, j), False), (c(i, j), True)]
    return out


def matmul_blocked(n: int, tile: int, base_a=0x10000, base_b=0x200000, base_c=0x400000):
    a = lambda i, j: base_a + (i * n + j) * ELEM  # noqa: E731
    b = lambda i, j: base_b + (i * n + j) * ELEM  # noqa: E731
    c = lambda i, j: base_c + (i * n + j) * ELEM  # noqa: E731
    out = []
    for ii in range(0, n, tile):
        for kk in range(0, n, tile):
            for jj in range(0, n, tile):
                for i in range(ii, min(ii + tile, n)):
                    for k in range(kk, min(kk + tile, n)):
                        for j in range(jj, min(jj + tile, n)):
                            out += [(c(i, j), False), (a(i, k), False), (b(k, j), False), (c(i, j), True)]
    return out


def array_sum(n: int, stride: int = 1, base=0x10000):
    return [(base + (i * stride % n) * ELEM, False) for i in range(n)]


def random_access(n_accesses: int, footprint: int, seed: int = 0, base=0x10000):
    r = random.Random(seed)
    return [(base + r.randrange(footprint // ELEM) * ELEM, r.random() < 0.3) for _ in range(n_accesses)]
