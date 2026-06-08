"""
Triton-CPU benchmark — vector addition kernel.

STATUS (June 2025)
------------------
triton-cpu is a research fork of Triton that adds a CPU backend.
It is NOT available on PyPI.  To use it you must build from source:

    git clone https://github.com/triton-lang/triton-cpu.git
    cd triton-cpu
    pip install ninja cmake pybind11
    pip install -e python  # builds the LLVM-based CPU backend

The canonical CUDA Triton (pip install triton, bundled with torch) only has
NVIDIA and AMD GPU backends.  It will raise a DriverLoadingError or
similar when you try to launch a kernel on CPU.

Under free-threaded Python 3.13t / 3.14t, the triton._C.libtriton module
does NOT declare Py_MOD_GIL_NOT_USED, so importing it temporarily re-enables
the GIL with a RuntimeWarning.  The kernel itself runs after the GIL has
been re-released, but any Python-level orchestration (argument marshalling,
launch metadata) re-acquires the GIL.

Tracking issues
---------------
* Triton CPU backend: https://github.com/triton-lang/triton-cpu
* free-threading / Py_MOD_GIL_NOT_USED for triton:
  https://github.com/triton-lang/triton/issues/8491
* free-threading segfault on 3.13t:
  https://github.com/triton-lang/triton/issues/6721

This file will SKIP gracefully if triton-cpu is not installed and documents
what you would expect to see if it were.
"""

import sys
import os
import time

from benchmarks.utils import (
    print_header, print_result, print_separator, timeit, cpu_count, is_free_threaded,
)


def _import_triton():
    """Try importing triton; return (module, error_string)."""
    try:
        import triton
        import triton.language as tl
        return (triton, tl), None
    except ImportError as e:
        return None, str(e)


def _check_cpu_backend(triton_mod):
    """Return True if a CPU backend is available (triton-cpu fork)."""
    try:
        from triton.backends import cpu  # noqa: F401
        return True
    except ImportError:
        return False


def _define_vecadd_kernel(triton_mod, tl_mod):
    import triton
    import triton.language as tl

    @triton.jit
    def vecadd_kernel(x_ptr, y_ptr, out_ptr, n,
                      BLOCK: tl.constexpr):
        pid = tl.program_id(axis=0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        x = tl.load(x_ptr + offs, mask=mask)
        y = tl.load(y_ptr + offs, mask=mask)
        tl.store(out_ptr + offs, x + y, mask=mask)

    return vecadd_kernel


def run(n: int = 1 << 20) -> None:
    print_header(f"Triton-CPU  (vector add, n={n:,})")

    mods, err = _import_triton()
    if mods is None:
        print(f"  triton not installed: {err}")
        print()
        _print_install_instructions()
        return

    triton_mod, tl_mod = mods
    print(f"  triton version: {triton_mod.__version__}")

    has_cpu = _check_cpu_backend(triton_mod)
    if not has_cpu:
        print()
        print("  CPU backend not found in installed Triton.")
        print("  The bundled triton (torch dependency) only supports CUDA/ROCm.")
        print()
        _print_install_instructions()
        _print_nogil_notes()
        return

    # CPU backend available — run the kernel
    try:
        import torch
        x = torch.rand(n, device="cpu")
        y = torch.rand(n, device="cpu")
        out = torch.empty(n, device="cpu")

        kernel = _define_vecadd_kernel(triton_mod, tl_mod)
        BLOCK = 1024
        grid = lambda meta: (triton_mod.cdiv(n, meta["BLOCK"]),)

        def run_kernel():
            kernel[grid](x, y, out, n, BLOCK=BLOCK)

        # Warm-up
        run_kernel()
        run_kernel()

        # NumPy reference
        import numpy as np
        ref = x.numpy() + y.numpy()

        t, _ = timeit(run_kernel, warmup=2, repeat=10)
        print_result(f"triton-cpu vecadd (n={n:,})", t)

        # numpy baseline
        def np_add():
            np.add(x.numpy(), y.numpy(), out=out.numpy())

        t_np, _ = timeit(np_add, warmup=2, repeat=10)
        print_result("numpy add (baseline)", t_np, baseline=t)

        print()
        print(f"  Correctness: {'PASS' if np.allclose(out.numpy(), ref) else 'FAIL'}")

    except Exception as e:
        print(f"  kernel launch failed: {type(e).__name__}: {e}")

    _print_nogil_notes()


def _print_install_instructions() -> None:
    print("  To install triton-cpu:")
    print()
    print("    git clone --recurse-submodules \\")
    print("        https://github.com/triton-lang/triton-cpu.git")
    print("    cd triton-cpu")
    print("    pip install ninja cmake pybind11")
    print("    TRITON_CPU_BACKEND=1 pip install -e python --no-build-isolation")
    print()
    print("  Note: requires LLVM 18+ and takes ~20 min to compile.")
    print("  Pre-built wheels for Linux are sometimes published at:")
    print("    https://github.com/triton-lang/triton-cpu/releases")
    print()


def _print_nogil_notes() -> None:
    print("  Free-threading / NoGIL compatibility notes:")
    print("  - triton._C.libtriton is a C extension without Py_MOD_GIL_NOT_USED.")
    print("    Importing it under Python 3.13t/3.14t prints a RuntimeWarning and")
    print("    temporarily re-enables the GIL for the duration of the import.")
    print("  - Once imported, Triton kernels compile to native code and execute")
    print("    without the GIL; Python orchestration still takes the GIL.")
    print("  - Tracked: https://github.com/triton-lang/triton/issues/8491")
    print()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1 << 20
    run(n)
