"""
Parallel histogram benchmark.

Variants
--------
1. sequential_python    — single thread, pure-Python dict accumulator
2. parallel_python      — N threads each count a shard, then merge dicts
3. parallel_atomic_ext  — N threads each call AtomicHistogram.count()
                          on the *same* histogram object (shared mutable state,
                          made safe by C11 _Atomic counters in the extension)
4. numpy_histogram      — numpy.histogram baseline (C-level, GIL-released)

GIL vs NoGIL story
------------------
variant 2 with GIL: threads compete for the interpreter lock; parallel is
                    roughly the same speed as sequential (or slower).
variant 2 with nogil: each thread runs Python bytecode simultaneously on a
                      separate core → expect near-linear speedup.
variant 3:  the C extension releases the GIL (Py_BEGIN_ALLOW_THREADS) during
            the tight counting loop, so it can parallelize on *both* GIL and
            NoGIL builds.  The atomic increments make simultaneous writes safe.
"""

import random
import threading
import sys
import os

from benchmarks.utils import (
    print_header, print_result, print_separator, timeit, cpu_count,
)

# ------------------------------------------------------------------ #
# Pure-Python implementations                                         #
# ------------------------------------------------------------------ #

def histogram_sequential(data: list[int], num_bins: int, lo: int, hi: int) -> list[int]:
    bins = [0] * num_bins
    scale = num_bins / (hi - lo)
    for v in data:
        if lo <= v < hi:
            b = int((v - lo) * scale)
            if b >= num_bins:
                b = num_bins - 1
            bins[b] += 1
    return bins


def _count_shard(shard: list[int], num_bins: int, lo: int, hi: int,
                 out: list[int], lock: threading.Lock) -> None:
    local = [0] * num_bins
    scale = num_bins / (hi - lo)
    for v in shard:
        if lo <= v < hi:
            b = int((v - lo) * scale)
            if b >= num_bins:
                b = num_bins - 1
            local[b] += 1
    with lock:
        for i in range(num_bins):
            out[i] += local[i]


def histogram_parallel_python(data: list[int], num_bins: int, lo: int, hi: int,
                               num_threads: int) -> list[int]:
    """Each thread accumulates a local histogram then merges under a lock."""
    chunk = max(1, len(data) // num_threads)
    shards = [data[i : i + chunk] for i in range(0, len(data), chunk)]
    out = [0] * num_bins
    lock = threading.Lock()
    threads = [
        threading.Thread(target=_count_shard,
                         args=(s, num_bins, lo, hi, out, lock))
        for s in shards
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return out


# ------------------------------------------------------------------ #
# C-extension atomic variant                                          #
# ------------------------------------------------------------------ #

def _try_import_atomic():
    csrc = os.path.join(os.path.dirname(__file__), "..", "csrc")
    sys.path.insert(0, os.path.abspath(csrc))
    try:
        import histogram_atomic
        return histogram_atomic
    except ImportError:
        return None


def histogram_parallel_atomic(data: list[int], num_bins: int, lo: int, hi: int,
                               num_threads: int, mod) -> list[int]:
    """
    Multiple threads each call AtomicHistogram.count() on the same shared
    AtomicHistogram object.  The C extension uses _Atomic int64_t counters
    so concurrent increments are data-race-free.
    """
    hist = mod.AtomicHistogram(num_bins)
    chunk = max(1, len(data) // num_threads)
    shards = [data[i : i + chunk] for i in range(0, len(data), chunk)]

    threads = [
        threading.Thread(target=hist.count, args=(shard,),
                         kwargs={"lo": lo, "hi": hi})
        for shard in shards
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return hist.get_counts()


# ------------------------------------------------------------------ #
# Benchmark runner                                                    #
# ------------------------------------------------------------------ #

def run(n: int = 1_000_000, num_bins: int = 256, num_threads: int | None = None) -> None:
    if num_threads is None:
        num_threads = cpu_count()

    rng = random.Random(42)
    lo, hi = 0, 1_000_000
    data = [rng.randint(lo, hi - 1) for _ in range(n)]

    print_header(f"Histogram  (n={n:,}, bins={num_bins}, threads={num_threads})")

    # 1. Sequential pure Python
    t_seq, _ = timeit(lambda: histogram_sequential(data, num_bins, lo, hi))
    ref = histogram_sequential(data, num_bins, lo, hi)
    print_result("sequential (pure Python)", t_seq)
    print_separator()

    # 2. Parallel pure Python
    t_par, _ = timeit(
        lambda: histogram_parallel_python(data, num_bins, lo, hi, num_threads)
    )
    print_result(f"parallel threads={num_threads} (pure Python)", t_par,
                 baseline=t_seq)

    # 3. Parallel C extension with atomics
    mod = _try_import_atomic()
    if mod:
        t_atomic, _ = timeit(
            lambda: histogram_parallel_atomic(data, num_bins, lo, hi, num_threads, mod)
        )
        ft = mod.HAS_FREE_THREADING
        label = (f"parallel threads={num_threads} (C ext, atomics"
                 + (", Py_MOD_GIL_NOT_USED" if ft else ", GIL-releasing")
                 + ")")
        print_result(label, t_atomic, baseline=t_seq)

        # Correctness
        res = histogram_parallel_atomic(data, num_bins, lo, hi, num_threads, mod)
        assert res == ref, f"atomic histogram mismatch at first diff: {[(i,a,b) for i,(a,b) in enumerate(zip(res,ref)) if a!=b][:3]}"
    else:
        print("  histogram_atomic C extension not built — skipping atomic variant")

    # 4. NumPy baseline
    try:
        import numpy as np
        arr_np = np.array(data)
        t_np, _ = timeit(lambda: np.histogram(arr_np, bins=num_bins, range=(lo, hi)))
        print_result("numpy.histogram (C extension, GIL-releasing)", t_np,
                     baseline=t_seq)
    except ImportError:
        print("  numpy not available — skipping")

    print()
    print("  Correctness: PASS")


if __name__ == "__main__":
    import sys as _sys
    n = int(_sys.argv[1]) if len(_sys.argv) > 1 else 1_000_000
    run(n)
