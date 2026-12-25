# Cache Simulator

A trace-driven simulator for CPU caches: **direct-mapped, set-associative and fully associative; LRU, FIFO and random replacement; write-back and write-through; two-level hierarchies with average memory access time (AMAT)**. It classifies misses as compulsory or conflict/capacity and includes experiments showing how loop order and blocking change cache behaviour in matrix multiplication.

Standard library only.

## Model

* Address split into tag, set index and block offset from the cache geometry (all sizes powers of two, validated).
* Each set is an ordered map: recency order for LRU, insertion order for FIFO.
* **Write-back** uses write-allocate and counts dirty evictions; **write-through** uses no-write-allocate and counts every store sent to memory.
* **Two-level** hierarchy: L2 sees only L1 misses and L1 dirty write-backs; AMAT = L1 hit + L1 miss rate × (L2 hit + L2 local miss rate × memory latency), with 1 / 10 / 100 cycles by default.
* Traces are generated from real loop nests (matrix multiplication in all six loop orders, tiled multiplication, strided scans, random access), or read from a file of `r ADDRESS` / `w ADDRESS` lines.

## Experiments

`python -m cachesim.experiments` (about 10 seconds). Workload: C = A × B on 48 × 48 doubles (18 KiB per matrix, 442,368 accesses), 64-byte blocks.

**Miss rate by size and associativity (ijk order)**

| Size | Direct-mapped | 2-way | 4-way | 8-way |
|---|---|---|---|---|
| 4 KB | 28.8% | 27.2% | 26.6% | 26.6% |
| 8 KB | 13.8% | 5.9% | 4.9% | 3.3% |
| 16 KB | 10.5% | 2.4% | 2.1% | 3.3% |
| 32 KB | 9.6% | 1.4% | 0.28% | 0.20% |
| 64 KB | 9.6% | 1.4% | 0.20% | 0.20% |

* Below 8 KB the working set of one row of A plus a column walk of B does not fit, and associativity barely helps (capacity misses).
* Direct-mapped stays near 10% even at 64 KB: the three matrices start at addresses that are multiples of a large power of two, so the same element of A, B and C maps to the same set (conflict misses). Two ways remove most of them.
* 16 KB 8-way is worse than 4-way (3.3% vs 2.1%): with fewer sets, LRU evicts lines that the next iteration needs. More associativity is not always better under LRU.

**Loop order (8 KB, 2-way)**

| Order | ijk | ikj | jik | jki | kij | kji |
|---|---|---|---|---|---|---|
| Miss rate | 5.9% | **3.7%** | 6.6% | 23.8% | 4.2% | 23.2% |

Orders whose innermost loop walks rows (`ikj`, `kij`) use every byte of a fetched block; orders whose innermost loop walks columns (`jki`, `kji`) touch a new block on almost every access, a 6× difference for the same arithmetic.

**Blocking (tiling) at 8 KB, 2-way:** naive ijk 5.9%, tile 8 → 1.1%, tile 16 → **1.0%**, tile 24 → 1.1%.

**Replacement policy**

| Workload | LRU | FIFO | Random |
|---|---|---|---|
| Random accesses over 64 KB, 32 KB 4-way | 50.1% | 50.2% | 50.0% |
| Matrix multiply, 4 KB 4-way | 26.6% | 27.6% | **21.0%** |

With no locality, policy does not matter. On the cyclic matrix pattern in a too-small cache, LRU evicts exactly the line needed next, and random replacement does better.

**Write policy (8 KB, 2-way):** write-back wrote 924 lines to memory; write-through sent 110,592 individual stores.

**Two levels** (L1 8 KB 2-way, L2 256 KB 8-way): L1 miss rate 5.9%, L2 local miss rate 3.2%, **AMAT 1.78 cycles**.

Full numbers: [`results/experiments.json`](results/experiments.json).

## Command line

```bash
python -m cachesim mytrace.txt --size 32768 --block 64 --ways 4 --policy lru --write-policy write-back
```

## Tests

```bash
pip install pytest && pytest -q     # 8 tests
```

Hand-checked cases: address split, sequential scan (exactly one miss per block), a direct-mapped conflict pair, an access pattern where LRU and FIFO must differ, write-back vs write-through counts, loop-order and tiling ordering, the AMAT formula, and the CLI.

## Limitations

* Functional model only: no timing of overlapping misses, prefetching or multi-core coherence.
* Traces come from loop nests written in Python, not from instrumented binaries; the file reader accepts real traces if you have them.

## License

MIT
