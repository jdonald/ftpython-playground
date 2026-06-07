"""
PyTorch benchmarks — eager mode and torch.compile (Inductor).

Measures wall-clock time for:
  1. torch.mm  (eager, single call)
  2. torch.compile(torch.mm)  via Inductor (with warm-up)
  3. Multi-threaded torch.mm  — several Python threads each run matmul in
     parallel on CPU tensors.  Under the GIL this serialises; under free-
     threading all threads can dispatch simultaneously.

Compatibility notes (updated June 2025)
----------------------------------------
torch 2.12 ships wheels for Python 3.11 and 3.13 (GIL).  It also installs on
Python 3.13t (free-threaded) from PyPI without any special flags.

torch.compile / Inductor: uses Triton as its GPU backend.  On CPU it falls back
to C++ codegen.  Under a free-threaded Python the Triton import will temporarily
re-enable the GIL because triton._C.libtriton has not declared Py_MOD_GIL_NOT_USED.
This is a known Triton limitation (tracked at github.com/triton-lang/triton#5563).
A RuntimeWarning is printed; the compiled function still runs correctly.

If CUDA is unavailable torch silently falls back to CPU for all ops.
"""

import sys
import os
import threading
import time

from benchmarks.utils import (
    print_header, print_result, print_separator, timeit, cpu_count,
)

_TORCH_AVAILABLE = False
_IMPORT_ERROR = ""

try:
    import torch
    _TORCH_AVAILABLE = True
except ImportError as e:
    _IMPORT_ERROR = str(e)


def _check_torch() -> bool:
    if not _TORCH_AVAILABLE:
        print(f"  torch not available: {_IMPORT_ERROR}")
        print("  Install: pip install torch  (see README for version matrix)")
        return False
    return True


# ------------------------------------------------------------------ #
# Benchmark helpers                                                   #
# ------------------------------------------------------------------ #

def _make_tensors(size: int):
    a = torch.randn(size, size)
    b = torch.randn(size, size)
    return a, b


def _run_eager(a, b, n: int) -> float:
    for _ in range(n):
        torch.mm(a, b)
    torch.cpu.synchronize() if hasattr(torch.cpu, "synchronize") else None
    return 0.0  # timing done externally


def _warmup_compiled(fn, a, b, n_warmup: int = 3) -> None:
    for _ in range(n_warmup):
        fn(a, b)


# ------------------------------------------------------------------ #
# Multi-threaded torch.mm                                             #
# ------------------------------------------------------------------ #

def _mm_thread(a, b, results: list, idx: int, n: int) -> None:
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        torch.mm(a, b)
        times.append(time.perf_counter() - t0)
    results[idx] = min(times)


def run_multithreaded_mm(a, b, num_threads: int, n: int = 5) -> float:
    """Launch num_threads threads each running torch.mm; return wall-clock time."""
    results = [0.0] * num_threads
    threads = [
        threading.Thread(target=_mm_thread, args=(a, b, results, i, n))
        for i in range(num_threads)
    ]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return time.perf_counter() - t0


# ------------------------------------------------------------------ #
# Main benchmark                                                      #
# ------------------------------------------------------------------ #

def run(matrix_size: int = 512, num_threads: int | None = None,
        n_iters: int = 10) -> None:
    if not _check_torch():
        return
    if num_threads is None:
        num_threads = min(cpu_count(), 4)

    device = "cpu"
    a, b = _make_tensors(matrix_size)

    print_header(
        f"PyTorch  (matmul {matrix_size}×{matrix_size}, {device}, "
        f"torch={torch.__version__})"
    )

    # --- 1. Eager single-thread ---
    t_eager, _ = timeit(lambda: torch.mm(a, b), warmup=2, repeat=n_iters)
    print_result("eager single-thread", t_eager)

    # --- 2. torch.compile (Inductor) ---
    try:
        import warnings
        compiled_mm = torch.compile(torch.mm, backend="inductor")
        # Warm-up (triggers compilation)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            _warmup_compiled(compiled_mm, a, b, n_warmup=3)

        t_compile, _ = timeit(lambda: compiled_mm(a, b), warmup=1, repeat=n_iters)
        print_result("torch.compile / Inductor", t_compile, baseline=t_eager)

        # Check for the known triton/nogil warning
        if not getattr(sys, "_is_gil_enabled", lambda: True)():
            print()
            print("  NOTE: torch.compile imports triton._C.libtriton, which is not")
            print("  declared Py_MOD_GIL_NOT_USED.  Python temporarily re-enables the")
            print("  GIL during that import (RuntimeWarning suppressed above).")
            print("  Tracked: https://github.com/triton-lang/triton/issues/5563")
    except Exception as e:
        print(f"  torch.compile failed: {e}")

    print_separator()

    # --- 3. Multi-threaded eager ---
    t_mt = run_multithreaded_mm(a, b, num_threads, n=n_iters)
    print_result(f"eager multi-thread ×{num_threads} (wall clock)", t_mt,
                 baseline=t_eager * n_iters)

    print()
    ft = not getattr(sys, "_is_gil_enabled", lambda: True)()
    if ft:
        print("  Free-threaded: threads can dispatch torch ops simultaneously.")
        print("  PyTorch's ATen kernel itself may still serialise on CPU via")
        print("  its own OpenMP/thread pool — see torch.set_num_threads(1).")
    else:
        print("  GIL: only one Python thread runs at a time, so multi-thread")
        print("  wall time ≈ n_threads × single-thread time.")


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    run(size)
