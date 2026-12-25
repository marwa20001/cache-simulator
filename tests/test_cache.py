import pytest

from cachesim.cache import Cache, TwoLevel
from cachesim.cli import main, read_trace
from cachesim.traces import array_sum, matmul, matmul_blocked


def test_geometry():
    c = Cache(1024, 16, 2)
    assert c.sets == 32 and c.offset_bits == 4 and c.index_bits == 5
    assert c.split(0x1234) == ((0x1234 >> 4) & 31, 0x1234 >> 9, 0x1234 >> 4)
    with pytest.raises(ValueError):
        Cache(1000, 16, 2)
    with pytest.raises(ValueError):
        Cache(64, 16, 8)


def test_spatial_locality_sequential_scan():
    c = Cache(4096, 64, 1)
    s = c.run(array_sum(1024))  # 8 doubles per 64-byte block
    assert s.misses == 128 and s.compulsory == 128


def test_direct_mapped_conflict_vs_associative():
    trace = [(0x0000, False), (0x1000, False)] * 50  # same set in a 4 KiB direct-mapped cache
    dm = Cache(4096, 64, 1).run(trace)
    assoc = Cache(4096, 64, 2).run(trace)
    assert dm.misses == 100 and dm.conflict_or_capacity == 98
    assert assoc.misses == 2


def test_lru_vs_fifo_differ_correctly():
    # 2-way set; access pattern A B A C A: LRU keeps A, FIFO evicts A at C.
    a, b, c = 0x0000, 0x1000, 0x2000
    trace = [(a, False), (b, False), (a, False), (c, False), (a, False)]
    assert Cache(8192, 64, 2, "lru").run(trace).misses == 3
    assert Cache(8192, 64, 2, "fifo").run(trace).misses == 4


def test_write_back_and_write_through():
    trace = [(0x0, True), (0x8, True), (0x1000, False), (0x2000, False)]
    wb = Cache(4096, 64, 1, write_policy="write-back")
    wb.run(trace)
    assert wb.stats.writebacks == 1  # dirty line evicted once
    wt = Cache(4096, 64, 1, write_policy="write-through")
    wt.run(trace)
    assert wt.stats.memory_writes == 2 and wt.stats.writebacks == 0
    assert wt.stats.write_misses == 2  # no-write-allocate: second write also misses


def test_loop_order_and_blocking():
    n = 32
    ijk = Cache(4096, 64, 2).run(matmul(n, "ijk")).miss_rate
    ikj = Cache(4096, 64, 2).run(matmul(n, "ikj")).miss_rate
    jki = Cache(4096, 64, 2).run(matmul(n, "jki")).miss_rate
    assert ikj < ijk < jki
    blocked = Cache(4096, 64, 2).run(matmul_blocked(n, 8)).miss_rate
    assert blocked < ijk
    assert len(matmul(4)) == len(matmul_blocked(4, 2)) == 4 ** 3 * 4


def test_two_level_amat():
    t = TwoLevel(Cache(1024, 64, 2), Cache(16384, 64, 4)).run(matmul(16))
    expected = 1 + t.l1.stats.miss_rate * (10 + t.l2.stats.miss_rate * 100)
    assert t.amat() == pytest.approx(expected)
    assert t.l2.stats.accesses < t.l1.stats.accesses


def test_cli(tmp_path, capsys):
    p = tmp_path / "t.txt"
    p.write_text("# comment\nr 0x0\nr 0x8\nw 0x40\n")
    assert read_trace(p) == [(0, False), (8, False), (64, True)]
    assert main([str(p), "--size", "1024", "--block", "64", "--ways", "1"]) == 0
    assert "miss rate 66.67%" in capsys.readouterr().out
    p.write_text("x 0x1\n")
    assert main([str(p)]) == 2
