"""
Pi estimation via the Leibniz series — a purely CPU-bound pure-Python workload.

This benchmark has no C-extension involvement for the core computation, so it
is the best test of whether free-threading actually lets multiple Python
threads execute bytecode in parallel.

Expected results
----------------
GIL Python  : parallel ≈ sequential (only one thread runs at a time)
NoGIL Python: parallel ≈ sequential / num_threads  (near-linear speedup)
"""

import threading
from benchmarks.utils import (
    print_header, print_result, print_separator, timeit, cpu_count,
)


# ------------------------------------------------------------------ #
# Core computation                                                    #
# ------------------------------------------------------------------ #

def leibniz_pi(n_terms: int) -> float:
    """Approximate π via Leibniz: 4 * (1 - 1/3 + 1/5 - 1/7 + ...)"""
    total = 0.0
    sign = 1.0
    for k in range(n_terms):
        total += sign / (2 * k + 1)
        sign = -sign
    return 4.0 * total


def leibniz_pi_range(start: int, stop: int) -> float:
    """Partial sum of Leibniz terms [start, stop)."""
    total = 0.0
    for k in range(start, stop):
        sign = 1.0 if k % 2 == 0 else -1.0
        total += sign / (2 * k + 1)
    return total


def leibniz_pi_parallel(n_terms: int, num_threads: int) -> float:
    chunk = max(1, n_terms // num_threads)
    partials: list[float] = [0.0] * num_threads

    def worker(idx: int) -> None:
        lo = idx * chunk
        hi = min(lo + chunk, n_terms)
        partials[idx] = leibniz_pi_range(lo, hi)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(num_threads)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    return 4.0 * sum(partials)


# ------------------------------------------------------------------ #
# Benchmark runner                                                    #
# ------------------------------------------------------------------ #

def run(n_terms: int = 2_000_000, num_threads: int | None = None) -> None:
    if num_threads is None:
        num_threads = cpu_count()

    import math
    PI = math.pi

    print_header(f"Pi estimation (Leibniz, {n_terms:,} terms, threads={num_threads})")

    # 1. Single-threaded
    t_single, _ = timeit(lambda: leibniz_pi(n_terms))
    val_single = leibniz_pi(n_terms)
    print_result("single-threaded (pure Python)", t_single)
    print_separator()

    # 2. Multi-threaded
    t_par, _ = timeit(lambda: leibniz_pi_parallel(n_terms, num_threads))
    val_par = leibniz_pi_parallel(n_terms, num_threads)
    print_result(f"parallel threads={num_threads} (pure Python)", t_par,
                 baseline=t_single)

    print()
    print(f"  single result: {val_single:.10f}  (error={abs(val_single - PI):.2e})")
    print(f"  parallel result: {val_par:.10f}  (error={abs(val_par - PI):.2e})")
    assert abs(val_single - val_par) < 1e-9, "parallel result mismatch"
    print("  Correctness: PASS")


if __name__ == "__main__":
    import sys
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 2_000_000
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else None
    run(n, threads)
