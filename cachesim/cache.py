"""Set-associative cache model.

Direct-mapped and fully associative caches are special cases
(``ways=1`` and ``ways=lines``). Supports LRU, FIFO and random replacement,
write-back with write-allocate, and write-through with no-write-allocate.
"""

from __future__ import annotations

import random
from collections import OrderedDict
from dataclasses import dataclass


@dataclass
class CacheStats:
    reads: int = 0
    writes: int = 0
    read_misses: int = 0
    write_misses: int = 0
    evictions: int = 0
    writebacks: int = 0       # dirty lines written to memory
    memory_writes: int = 0    # write-through stores sent to memory
    compulsory: int = 0
    conflict_or_capacity: int = 0

    @property
    def accesses(self):
        return self.reads + self.writes

    @property
    def misses(self):
        return self.read_misses + self.write_misses

    @property
    def miss_rate(self):
        return self.misses / self.accesses if self.accesses else 0.0


def _is_pow2(x: int) -> bool:
    return x > 0 and x & (x - 1) == 0


class Cache:
    def __init__(self, size: int, block: int, ways: int, policy: str = "lru",
                 write_policy: str = "write-back", seed: int = 0):
        if not (_is_pow2(size) and _is_pow2(block) and _is_pow2(ways)):
            raise ValueError("size, block and ways must be powers of two")
        lines = size // block
        if ways > lines:
            raise ValueError("more ways than lines")
        if policy not in ("lru", "fifo", "random"):
            raise ValueError("policy must be lru, fifo or random")
        if write_policy not in ("write-back", "write-through"):
            raise ValueError("write_policy must be write-back or write-through")
        self.size, self.block, self.ways = size, block, ways
        self.sets = lines // ways
        self.offset_bits = block.bit_length() - 1
        self.index_bits = self.sets.bit_length() - 1
        self.policy, self.write_policy = policy, write_policy
        self.rng = random.Random(seed)
        # each set: OrderedDict tag -> dirty flag; order = recency (LRU) or insertion (FIFO)
        self.data = [OrderedDict() for _ in range(self.sets)]
        self.seen_blocks: set[int] = set()
        self.stats = CacheStats()

    def split(self, addr: int):
        block_addr = addr >> self.offset_bits
        return block_addr & (self.sets - 1), block_addr >> self.index_bits, block_addr

    def access(self, addr: int, write: bool = False) -> bool:
        """Perform one access; return True on hit."""
        index, tag, block_addr = self.split(addr)
        s = self.data[index]
        st = self.stats
        if write:
            st.writes += 1
        else:
            st.reads += 1
        if tag in s:
            if self.policy == "lru":
                s.move_to_end(tag)
            if write:
                if self.write_policy == "write-back":
                    s[tag] = True
                else:
                    st.memory_writes += 1
            return True

        # miss
        if write:
            st.write_misses += 1
        else:
            st.read_misses += 1
        if block_addr in self.seen_blocks:
            st.conflict_or_capacity += 1
        else:
            st.compulsory += 1
            self.seen_blocks.add(block_addr)
        if write and self.write_policy == "write-through":
            st.memory_writes += 1
            return False  # no-write-allocate
        if len(s) >= self.ways:
            victim = self.rng.choice(list(s)) if self.policy == "random" else next(iter(s))
            if s.pop(victim):
                st.writebacks += 1
            st.evictions += 1
        s[tag] = write and self.write_policy == "write-back"
        return False

    def run(self, trace) -> CacheStats:
        for addr, write in trace:
            self.access(addr, write)
        return self.stats


class TwoLevel:
    """L1 backed by L2: L2 sees only L1 misses and dirty write-backs."""

    def __init__(self, l1: Cache, l2: Cache, l1_hit=1, l2_hit=10, memory=100):
        self.l1, self.l2 = l1, l2
        self.lat = (l1_hit, l2_hit, memory)

    def run(self, trace):
        for addr, write in trace:
            before = self.l1.stats.writebacks
            if not self.l1.access(addr, write):
                self.l2.access(addr, False)
            if self.l1.stats.writebacks > before:
                self.l2.access(addr, True)
        return self

    def amat(self) -> float:
        """Average memory access time in cycles: L1 hit + L1 miss rate x (L2 hit + L2 miss rate x memory)."""
        h1, h2, mem = self.lat
        return h1 + self.l1.stats.miss_rate * (h2 + self.l2.stats.miss_rate * mem)
