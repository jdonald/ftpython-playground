# Free-Threaded (NoGIL) Python Benchmark Suite

A benchmark suite exploring **Python 3.13t / 3.14t** free-threaded builds and comparing
them against their GIL counterparts across a range of parallel workloads.

## What This Measures

| Benchmark | Algorithm | What it isolates |
|-----------|-----------|-----------------|
| `pi` | Leibniz series, N terms | Pure-Python bytecode — *the* GIL bottleneck |
| `mergesort` | Parallel merge sort | Recursive pure-Python with thread-level work decomposition |
| `histogram` | Parallel histogram counting | Pure-Python dict vs C-extension with `_Atomic` counters |
| `torch` | Matrix multiply (eager + `torch.compile`) | PyTorch eager/Inductor; multi-thread dispatch |
| `triton` | Vector addition kernel | Triton-CPU backend (build-from-source) |

### Results at a glance

Absolute wall-clock medians on a 4-core machine, CPython 3.13.7, comparing the
GIL build against the free-threaded (NoGIL) build **directly**. Lower is better.

```
                       │   single-threaded   │    4 threads
  workload             │   GIL      NoGIL     │   GIL      NoGIL
  ─────────────────────┼─────────────────────┼──────────────────────
  Pi (2M terms)        │  135 ms   172 ms     │  205 ms   128 ms
  Merge sort (50k)     │  106 ms   190 ms     │  130 ms   150 ms
  Histogram (1M)       │  129 ms   159 ms     │  194 ms   131 ms
```

**Which is slower, GIL vs NoGIL?** Read the table *across* each pair:

- **Single-threaded: NoGIL is slower in every case** (1.2×–1.8×). This is the
  free-threading tax — reference counting becomes atomic and specializing
  adaptive interpreter optimizations are partly disabled. This directly answers
  "does activating free-threading cost single-threaded performance?" — **yes**,
  noticeably, especially for allocation-heavy code like merge sort (106→190 ms).
- **4 threads: NoGIL wins for Pi (205→128) and Histogram (194→131)** because the
  threads finally run in parallel. **Merge sort is the exception**: GIL 4-thread
  (130 ms) still beats NoGIL 4-thread (150 ms), because the final k-way merge is
  serial and NoGIL's higher per-op cost isn't recovered by parallelizing only
  the sort phase.
- **GIL build, 4 threads is slower than its own single-threaded** (e.g. Pi
  135→205) — adding threads under the GIL only adds contention/overhead with no
  parallelism. That regression is what the old per-runtime "speedup ratios"
  showed; it is *not* a GIL-vs-NoGIL comparison.

> Note: the earlier version of this README reported per-runtime ratios
> (parallel ÷ single *within the same interpreter*). Those numbers (e.g.
> "0.77× / 2.29×") describe whether threading helps *that* interpreter — they
> cannot be read as "GIL vs NoGIL". The table above is the corrected,
> apples-to-apples absolute comparison.

The C-extension atomic histogram (see below) releases the GIL via
`Py_BEGIN_ALLOW_THREADS`, so it parallelizes under **both** builds and is the
fastest variant regardless of interpreter.

---

## Installation

### 1. Install `uv`

`uv` is used to manage Python interpreters and virtual environments.

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
# or: pip install uv
```

### 2. Install Python interpreters

```bash
uv python install 3.13    # CPython 3.13 with GIL
uv python install 3.13t   # CPython 3.13 free-threaded (NoGIL)
uv python install 3.14    # CPython 3.14 with GIL  (RC as of June 2025)
uv python install 3.14t   # CPython 3.14 free-threaded (NoGIL)
```

Verify free-threading is active:
```bash
python3.13t -c "import sys; print(sys._is_gil_enabled())"
# → False
```

### 3. Run the setup script

```bash
bash scripts/setup_envs.sh
```

This creates two virtual environments and builds the C extension:

| venv | Python | GIL | Packages |
|------|--------|-----|---------|
| `venvs/gil/` | CPython 3.13.x | ✓ | numpy, torch, triton |
| `venvs/nogil/` | CPython 3.13t | ✗ | numpy, torch, triton |

#### Manual setup (if you prefer)

```bash
# Create venvs
uv venv venvs/gil   --python 3.13
uv venv venvs/nogil --python 3.13t

# Install packages
uv pip install --python venvs/gil/bin/python   numpy torch triton
uv pip install --python venvs/nogil/bin/python numpy torch triton

# Build the C extension
(cd csrc && ../venvs/gil/bin/python   setup.py build_ext --inplace)
(cd csrc && ../venvs/nogil/bin/python setup.py build_ext --inplace)
```

### 4. Requirements

- **Core benchmarks**: no extra packages (pure Python)
- **Histogram C extension**: `gcc` or `clang` with C11 support
- **NumPy**: `pip install numpy` (wheels available for 3.13t)
- **PyTorch**: `pip install torch` (wheels for 3.13 and 3.13t from PyPI)
- **triton-cpu**: build from source (see [Triton-CPU section](#triton-cpu))

---

## Running Benchmarks

### Run all benchmarks with current interpreter

```bash
venvs/gil/bin/python   run_benchmarks.py
venvs/nogil/bin/python run_benchmarks.py
```

### Run specific benchmarks

```bash
venvs/nogil/bin/python run_benchmarks.py --bench pi mergesort histogram
```

### Quick mode (smaller inputs, faster)

```bash
venvs/nogil/bin/python run_benchmarks.py --quick
```

### Cross-interpreter comparison table

```bash
venvs/nogil/bin/python run_benchmarks.py --compare --bench pi mergesort
```

Sample output:
```
  Benchmark: pi
  Interpreter                     single (ms)  parallel (ms)  speedup
  --------------------------------------------------------------------
    Python 3.13.7 [GIL]                  22.4           29.1    0.77x  [4 threads]
  ✓ Python 3.13.7 [NoGIL/free-threaded]         28.5           12.4    2.29x  [4 threads]
    Python 3.14.0 [GIL]                  19.4           25.0    0.78x  [4 threads]
  ✓ Python 3.14.0 [NoGIL/free-threaded]         22.5           10.2    2.19x  [4 threads]
```

---

## Benchmark Details

### `bench_pi` — Leibniz Pi Estimation

**Why it matters**: Pure-Python bytecode with no C extension involvement — the
worst case for the GIL and best case for free-threading.

```
4 × (1 − 1/3 + 1/5 − 1/7 + ...)
```

The work is split evenly across N threads.  Under the GIL only one thread
executes at a time; under free-threading all N threads run simultaneously.

```bash
venvs/nogil/bin/python -m benchmarks.bench_pi 2000000 4
```

### `bench_mergesort` — Parallel Merge Sort

Array split into N chunks, each sorted in a thread, then merged sequentially.
The sort step is pure Python; the final k-way merge is single-threaded.

```bash
venvs/nogil/bin/python -m benchmarks.bench_mergesort 100000 4
```

### `bench_histogram` — Parallel Histogram

Three variants side-by-side:

1. **Sequential pure Python** — single-threaded baseline
2. **Parallel pure Python** — local per-thread histograms merged under a `Lock`
3. **C extension with atomics** — `csrc/histogram_atomic.c`; all threads write
   to the same `AtomicHistogram` using `_Atomic int64_t` bins; no locks needed
4. **NumPy** — `np.histogram`, C-level, releases the GIL

The C extension declares `Py_MOD_GIL_NOT_USED` when compiled against a
free-threaded Python (guarded by `#ifdef Py_GIL_DISABLED`), and uses
`Py_BEGIN_ALLOW_THREADS` in the buffer fast-path so it achieves parallelism
on *both* GIL and NoGIL builds.

```bash
venvs/nogil/bin/python -m benchmarks.bench_histogram 2000000
```

### `bench_torch` — PyTorch Eager + `torch.compile`

```bash
venvs/nogil/bin/python -m benchmarks.bench_torch 1024
```

Both PyTorch eager and `torch.compile` (Inductor) were verified working on
**Python 3.13t (NoGIL)** with torch 2.12 (no 3.14t wheel exists yet, so 3.13t
is used). Output is identical to the GIL build.

**Eager vs Inductor — verified results** (1024², CPU, `torch.set_num_threads(1)`):

| workload | eager | Inductor | ratio | why |
|----------|-------|----------|-------|-----|
| matmul | 28.0 ms | 24.0 ms | ~1.1× | eager already calls optimized BLAS GEMM; nothing to fuse |
| **fused elementwise** | 88 ms | **14 ms** | **6–9×** | Inductor fuses the pointwise chain into one C++/OpenMP kernel |
| softmax | ~11 ms | ~10 ms | ~1.0× | memory-bound reduction, modest gain |

The headline difference is **kernel fusion**: eager executes one ATen kernel per
operation (materializing a temporary each time), while Inductor fuses a chain of
pointwise ops (`tanh(x*2+1) * sigmoid(x) + x*x`) into a single generated kernel.
BLAS-backed matmul is already optimal in eager, so Inductor is roughly neutral
there. This pattern holds on **both** GIL and NoGIL builds.

**Verified NoGIL issue — `torch.compile` re-enables the GIL.** This is not just a
warning: importing `triton._C.libtriton` (pulled in by `torch.compile`) flips the
GIL back **on for the whole process**, because that C extension has not declared
`Py_MOD_GIL_NOT_USED`. Measured directly:

```python
>>> import sys, torch
>>> sys._is_gil_enabled()            # False  (free-threaded build)
>>> f = torch.compile(lambda x: x*2)
>>> f(torch.randn(10))               # triggers the triton import
RuntimeWarning: The global interpreter lock (GIL) has been enabled to load
module 'triton._C.libtriton' ...
>>> sys._is_gil_enabled()            # True   <-- GIL is back on, process-wide
```

So after a single `torch.compile`, every Python thread is serialized again. The
benchmark prints `*** GIL RE-ENABLED ***` when it detects this transition. To
keep the GIL off (the CPU Inductor backend uses C++/OpenMP codegen, *not* Triton,
so it runs fine without it):

```bash
PYTHON_GIL=0 venvs/nogil/bin/python run_benchmarks.py --bench torch
# verified: sys._is_gil_enabled() stays False through torch.compile
```

Tracking: [triton-lang/triton#8491](https://github.com/triton-lang/triton/issues/8491)
("C extension missing Py_MOD_GIL declaration causes GIL re-enable warning").
Related: [#6721](https://github.com/triton-lang/triton/issues/6721) (segfault on
Python 3.13t).

### `bench_triton` — Triton-CPU Vector Add

The standard `triton` package (bundled with torch) only includes CUDA/ROCm
backends.  A separate CPU backend is under development as
[triton-lang/triton-cpu](https://github.com/triton-lang/triton-cpu).

**Status**: not on PyPI; must be built from source against a **matching LLVM**.
The `scripts/build_triton_cpu.sh` script in this repo automates the working
recipe below.

```bash
bash scripts/build_triton_cpu.sh venvs/nogil/bin/python
```

What the script does (and the non-obvious things needed to make it work):

1. **Clone the fork** with submodules:
   ```bash
   git clone --recurse-submodules https://github.com/triton-lang/triton-cpu.git
   ```
2. **Build only the CPU backend.** The default build also pulls the NVIDIA and
   AMD backends, and the NVIDIA backend tries to **download `nvcc`/`cuobjdump`/
   `nvdisasm`** from `developer.download.nvidia.com` at configure time. On a CPU
   box (or any network that blocks that host) the build dies with `HTTP 403`.
   Skip it:
   ```bash
   export TRITON_CODEGEN_BACKENDS=cpu          # don't build nvidia/amd
   export TRITON_SKIP_NVIDIA_DOWNLOAD=1        # don't fetch the CUDA toolchain
   ```
   (The repo's `setup.py`/`build_helpers.py` honor these via the small patches
   the script applies; upstream hardcodes `["nvidia","amd","cpu"]`.)
3. **Provide a matching LLVM+MLIR.** Triton pins an exact LLVM commit
   (`cmake/llvm-hash.txt`) and normally downloads a prebuilt of it from
   `oaitriton.blob.core.windows.net`. If that host is blocked, point Triton at
   an LLVM you supply:
   ```bash
   export LLVM_SYSPATH=/path/to/llvm        # dir with lib/cmake/{llvm,mlir}
   ```
   ⚠️ **Version must match.** The pin is usually a recent dev snapshot (LLVM
   21/22-dev as of mid-2026). A too-old distro LLVM fails hard:
   - LLVM 18 → `mlir-tblgen: Value 'discardableAttrs' unknown!`
   - LLVM 20 → `getName() ... marked 'final' but is not virtual`,
     `'create' is not a member`, `SideEffects::Resource` mismatches.
   Match `head -c8 cmake/llvm-hash.txt` to the LLVM revision. If your distro
   doesn't ship it, build LLVM from that commit (Release + `BUILD_SHARED_LIBS=ON`
   + `LLVM_TARGETS_TO_BUILD="X86;NVPTX;AMDGPU"` + `LLVM_ENABLE_PROJECTS="mlir;lld"`,
   ~10 GB / ~1–2 h on 4 cores), which is exactly what
   `scripts/build_triton_cpu.sh --build-llvm` does.
   **Critical**: also build LLD from the same source. The distro `lld-18` ships a
   `LLDConfig.cmake` that requires `LLVM 18 EXACT`, which fails against our
   custom LLVM.
4. **Use the SAME C++ compiler as LLVM.** ⚠️ This is easy to miss. MLIR uses
   `TypeID` to match op traits and dialect types across shared-library boundaries.
   When `BUILD_SHARED_LIBS=ON`, each MLIR `.so` uses `__PRETTY_FUNCTION__` to
   produce a stable type-name string for the registry. GCC and Clang produce
   **different strings** for the same C++ type, causing a runtime TypeID mismatch:
   traits that ARE registered (e.g. `IsolatedFromAbove` on `tt.func`) don't match
   the TypeID the pass-manager looks up. Symptom: `'tt.func' op trying to schedule
   a pass on an operation not marked as 'IsolatedFromAbove'`. Fix: compile
   triton-cpu with `clang++-18` (or whichever compiler built LLVM).
   ```bash
   CC=clang-18 CXX=clang++-18 pip install -e . --no-build-isolation
   ```
4. **Install build deps and compile:**
   ```bash
   uv pip install --python <py> ninja cmake pybind11 wheel setuptools
   TRITON_CPU_BACKEND=1 uv pip install --python <py> -e . --no-build-isolation
   ```

Run the benchmark once installed:
```bash
venvs/nogil/bin/python -m benchmarks.bench_triton 1048576
```

**NoGIL note**: like `torch.compile`, importing the Triton C extension re-enables
the GIL process-wide on free-threaded builds (see the PyTorch section).

---

## C Extension — `csrc/histogram_atomic.c`

The extension demonstrates two free-threading techniques:

### 1. `_Atomic` counters (no GIL needed)

```c
_Atomic int64_t *bins;

// in count() — called from multiple threads simultaneously
atomic_fetch_add_explicit(&bins[bin], 1, memory_order_relaxed);
```

Multiple Python threads can call `AtomicHistogram.count()` on the **same
object** concurrently; each bin is an independent atomic, so no locks are
needed and there are no data races.

### 2. `Py_MOD_GIL_NOT_USED` declaration

```c
#ifdef Py_GIL_DISABLED
    // Only compiled in free-threaded builds; symbol doesn't exist in GIL builds
    PyUnstable_Module_SetGIL(m, Py_MOD_GIL_NOT_USED);
#endif
```

Under Python 3.13t/3.14t this suppresses the "GIL re-enable" warning when the
module is imported.

### 3. GIL release in the buffer fast-path

```c
Py_BEGIN_ALLOW_THREADS
for (i = 0; i < n; i++) {
    atomic_fetch_add_explicit(&bins[bin], 1, memory_order_relaxed);
}
Py_END_ALLOW_THREADS
```

By releasing the GIL during the tight C loop, the extension achieves true
parallelism on *GIL builds* too (the GIL is dropped; OS schedules threads
on separate cores).

### Build

```bash
cd csrc
python setup.py build_ext --inplace      # GIL Python
python3.13t setup.py build_ext --inplace # NoGIL Python
```

---

## Package Compatibility Matrix

As of **June 2025** (CPython 3.13t / 3.14.0rc2t):

| Package | Version | 3.13t wheel | 3.14t wheel | Notes |
|---------|---------|-------------|-------------|-------|
| numpy | 2.4+ | ✅ PyPI | ✅ PyPI | Full free-thread support since 2.0 |
| torch | 2.12 | ✅ PyPI | ❌ not yet | Works; see Triton caveat |
| triton | 3.7 | ✅ PyPI | ❌ not yet | `libtriton` not `Py_MOD_GIL_NOT_USED` |
| triton-cpu | — | ❌ source only | ❌ source only | CPU backend still experimental |
| scipy | 1.15+ | ✅ PyPI | ⚠️ varies | Many submodules thread-safe |

---

## Repository Layout

```
ftpython-playground/
├── README.md
├── run_benchmarks.py          # main entry point
├── benchmarks/
│   ├── bench_pi.py            # Leibniz pi (pure Python)
│   ├── bench_mergesort.py     # parallel merge sort (pure Python)
│   ├── bench_histogram.py     # histogram: Python + C extension
│   ├── bench_torch.py         # PyTorch eager + torch.compile
│   ├── bench_triton.py        # Triton-CPU (build-from-source)
│   └── utils.py               # timing/reporting helpers
├── csrc/
│   ├── histogram_atomic.c     # C extension with _Atomic counters
│   └── setup.py               # builds histogram_atomic.so/.pyd
├── scripts/
│   └── setup_envs.sh          # one-shot environment setup
└── venvs/                     # created by setup_envs.sh
    ├── gil/                   # Python 3.13 (GIL)
    └── nogil/                 # Python 3.13t (free-threaded)
```

---

## Further Reading

- [PEP 703 — Making the GIL Optional](https://peps.python.org/pep-0703/)
- [Python 3.13 What's New — Free Threading](https://docs.python.org/3.13/whatsnew/3.13.html#free-threaded-cpython)
- [CPython C API: Free Threading](https://docs.python.org/3.13/c-api/init.html#c.Py_MOD_GIL_NOT_USED)
- [NumPy free-threading tracking issue](https://github.com/numpy/numpy/issues/21076)
- [PyTorch free-threading tracking](https://github.com/pytorch/pytorch/issues/114600)
- [triton NoGIL: Py_MOD_GIL declaration #8491](https://github.com/triton-lang/triton/issues/8491)
- [triton NoGIL: 3.13t segfault #6721](https://github.com/triton-lang/triton/issues/6721)
