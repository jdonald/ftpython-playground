"""
Parallel merge sort benchmark.

Variants:
  1. single_threaded   — pure-Python mergesort, no threads
  2. parallel_threads  — split array across N threads, merge results
  3. numpy_sort        — numpy.sort baseline (C-level, GIL-releasing)

Parallelism story
-----------------
With the GIL: threads take turns; parallel_threads is usually *slower* than
single_threaded for small arrays (thread overhead) and at best similar to
single_threaded for large ones (only one thread runs Python at a time).

With free-threading (nogil): threads run truly in parallel on separate cores.
Expect parallel_threads to approach linear speedup up to num_threads.
"""

import random
import threading
from concurrent.futures import ThreadPoolExecutor

from benchmarks.utils import (
    print_header, print_result, print_separator, timeit, cpu_count,
)

# ------------------------------------------------------------------ #
# Algorithms                                                          #
# ------------------------------------------------------------------ #

def _merge(left: list, right: list) -> list:
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result


def mergesort(arr: list) -> list:
    if len(arr) <= 1:
        return arr[:]
    mid = len(arr) // 2
    return _merge(mergesort(arr[:mid]), mergesort(arr[mid:]))


def mergesort_parallel(arr: list, num_threads: int | None = None) -> list:
    """Divide array into num_threads chunks, sort each in a thread, merge."""
    if num_threads is None:
        num_threads = cpu_count()
    n = len(arr)
    chunk_size = max(1, n // num_threads)
    chunks = [arr[i : i + chunk_size] for i in range(0, n, chunk_size)]

    results: list[list | None] = [None] * len(chunks)

    def sort_chunk(idx: int, chunk: list) -> None:
        results[idx] = mergesort(chunk)

    threads = [
        threading.Thread(target=sort_chunk, args=(i, chunk))
        for i, chunk in enumerate(chunks)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # Sequential merge of sorted chunks (k-way via repeated 2-way merge)
    merged: list = results[0]  # type: ignore[assignment]
    for part in results[1:]:
        merged = _merge(merged, part)  # type: ignore[arg-type]
    return merged


# ------------------------------------------------------------------ #
# Benchmark runner                                                    #
# ------------------------------------------------------------------ #

def run(size: int = 50_000, num_threads: int | None = None) -> None:
    if num_threads is None:
        num_threads = cpu_count()

    rng = random.Random(42)
    data = [rng.randint(0, 1_000_000) for _ in range(size)]

    print_header(f"Merge Sort  (n={size:,}, threads={num_threads})")

    # 1. Single-threaded pure Python
    t_single, _ = timeit(lambda: mergesort(data))
    print_result("single-threaded (pure Python)", t_single)
    print_separator()

    # 2. Multi-threaded pure Python
    t_par, _ = timeit(lambda: mergesort_parallel(data, num_threads))
    print_result(f"parallel threads={num_threads} (pure Python)", t_par,
                 baseline=t_single)

    # 3. NumPy baseline (optional)
    try:
        import numpy as np
        arr_np = np.array(data)
        t_np, _ = timeit(lambda: np.sort(arr_np))
        print_result("numpy.sort  (C extension, GIL-free)", t_np,
                     baseline=t_single)
    except ImportError:
        print("  numpy not available — skipping")

    # Correctness check
    ref = sorted(data)
    assert mergesort(data) == ref, "mergesort result mismatch"
    assert mergesort_parallel(data, num_threads) == ref, "parallel mergesort mismatch"
    print()
    print("  Correctness: PASS")


if __name__ == "__main__":
    import sys
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 50_000
    threads = int(sys.argv[2]) if len(sys.argv) > 2 else None
    run(size, threads)
