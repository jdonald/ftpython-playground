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
This is a known Triton limitation (tracked at github.com/triton-lang/triton#8491).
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

    import warnings

    # Three workloads are benchmarked because eager-vs-Inductor differs wildly
    # by op type:
    #   * matmul     — eager already dispatches to an optimized BLAS GEMM, so
    #                  Inductor has nothing to fuse and is ~neutral.
    #   * elementwise— a chain of pointwise ops; eager materializes a temporary
    #                  per op, Inductor fuses them into ONE kernel → big win.
    #   * softmax    — memory-bound reduction; modest/neutral.
    workloads = {}

    # matmul
    workloads["matmul"] = (lambda x: torch.mm(x, x), a)

    # fused elementwise chain (the case where Inductor shines)
    vec = torch.randn(4_000_000)
    def _elementwise(t):
        return torch.tanh(t * 2.0 + 1.0) * torch.sigmoid(t) + t * t
    workloads["elementwise"] = (_elementwise, vec)

    # softmax
    mat = torch.randn(2048, 2048)
    workloads["softmax"] = (lambda t: torch.softmax(t, dim=-1), mat)

    gil_before_compile = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True

    print(f"  {'workload':<14}{'eager':>12}{'inductor':>12}{'ratio':>9}")
    print_separator()
    eager_times = {}
    for name, (fn, arg) in workloads.items():
        t_eager, _ = timeit(lambda: fn(arg), warmup=3, repeat=n_iters)
        eager_times[name] = t_eager
        try:
            compiled = torch.compile(fn, backend="inductor")
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                for _ in range(3):  # warm-up triggers compilation
                    compiled(arg)
            t_comp, _ = timeit(lambda: compiled(arg), warmup=1, repeat=n_iters)
            ratio = t_eager / t_comp if t_comp else 0.0
            flag = "  <- fusion win" if ratio > 1.3 else ""
            print(f"  {name:<14}{t_eager*1000:>10.2f}ms{t_comp*1000:>10.2f}ms"
                  f"{ratio:>8.2f}x{flag}")
        except Exception as e:
            print(f"  {name:<14}{t_eager*1000:>10.2f}ms   compile failed: {e}")

    print()
    print("  Eager calls one ATen kernel per op; Inductor fuses pointwise chains")
    print("  into a single C++/OpenMP kernel — hence the big elementwise speedup")
    print("  while BLAS-backed matmul stays roughly neutral.")

    # torch.compile / Triton-under-NoGIL note — report the ACTUAL GIL state
    # transition, because importing Triton can silently flip the GIL back on.
    gil_after_compile = sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True
    if not gil_before_compile:
        print()
        if gil_after_compile:
            print("  *** GIL RE-ENABLED *** by torch.compile.")
            print("  torch.compile imports triton._C.libtriton, which has not declared")
            print("  Py_MOD_GIL_NOT_USED, so CPython re-enabled the GIL process-wide")
            print(f"  (sys._is_gil_enabled(): {gil_before_compile} -> {gil_after_compile}).")
            print("  Every Python thread in this process is now serialized again.")
            print("  Override with PYTHON_GIL=0 (or -Xgil=0) to keep it disabled;")
            print("  the CPU Inductor backend uses C++/OpenMP codegen (not Triton),")
            print("  so kernels run fine without the GIL.")
        else:
            print("  GIL stayed disabled through torch.compile (PYTHON_GIL=0 in effect).")
        print("  Tracked: https://github.com/triton-lang/triton/issues/8491")

    print_separator()
    t_eager = eager_times["matmul"]  # for the multi-thread baseline below

    # --- 3. Multi-threaded eager ---
    t_mt = run_multithreaded_mm(a, b, num_threads, n=n_iters)
    print_result(f"eager multi-thread ×{num_threads} (wall clock)", t_mt,
                 baseline=t_eager * n_iters)

    print()
    ft = not (sys._is_gil_enabled() if hasattr(sys, "_is_gil_enabled") else True)
    if ft:
        print("  Free-threaded: threads dispatch torch ops simultaneously. Note")
        print("  ATen CPU kernels also use their own OpenMP pool, so for a fair")
        print("  per-thread view set torch.set_num_threads(1).")
    else:
        print("  GIL active: only one Python thread runs at a time, so multi-thread")
        print("  wall time ≈ n_threads × single-thread time. (If this is a NoGIL")
        print("  build, the GIL was re-enabled by the Triton import above.)")


if __name__ == "__main__":
    size = int(sys.argv[1]) if len(sys.argv) > 1 else 512
    run(size)
