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

### Expected results at a glance

```
                              GIL Python    NoGIL Python
────────────────────────────────────────────────────────
Pi (4 threads)                  0.77×         2.29×
Merge sort (4 threads)          0.87×         1.26×
Histogram pure-Python           0.86×         2.11×
Histogram C-ext atomics         4.23×         4.21×   (both can release the GIL)
```

Key takeaways:
- **GIL Python**: multithreading pure-Python code is *slower* than single-threaded
  (thread overhead with no parallelism).
- **NoGIL Python**: pure-Python multithreading achieves near-linear speedup.
- **C extensions that release the GIL** (`Py_BEGIN_ALLOW_THREADS`) achieve
  speedup under *both* GIL and NoGIL builds.
- **Single-threaded overhead**: free-threaded CPython is ~20–30% slower per thread
  than the GIL build (reference counting becomes atomic). This regression shrinks
  in each release.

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
venvs/nogil/bin/python -m benchmarks.bench_torch 512
```

**Compatibility** (torch 2.12, June 2025):

| Feature | Python 3.13 GIL | Python 3.13t NoGIL |
|---------|----------------|--------------------|
| `torch.mm` eager | ✅ | ✅ |
| `torch.compile` / Inductor | ✅ | ✅ (with caveat) |
| Multi-thread dispatch | ✅ (serialised by GIL) | ✅ (parallel) |

**Known issue — Triton under NoGIL**: `torch.compile` uses Triton internally.
`triton._C.libtriton` has not declared `Py_MOD_GIL_NOT_USED`, so importing it
under Python 3.13t/3.14t temporarily **re-enables the GIL** and prints:

```
RuntimeWarning: The global interpreter lock (GIL) has been enabled to load
module 'triton._C.libtriton', which has not declared that it can run safely
without the GIL.
```

The compiled function still works correctly; the GIL is only held during the
Triton import, not during kernel execution.  To suppress the warning and keep
the GIL disabled throughout (at your own risk):

```bash
PYTHON_GIL=0 python run_benchmarks.py --bench torch
```

Tracking: [triton-lang/triton#5563](https://github.com/triton-lang/triton/issues/5563)

### `bench_triton` — Triton-CPU Vector Add

The standard `triton` package (bundled with torch) only includes CUDA/ROCm
backends.  A separate CPU backend is under development as
[triton-lang/triton-cpu](https://github.com/triton-lang/triton-cpu).

**Status (June 2025)**: not available on PyPI; must be built from source.

```bash
# Install build dependencies
pip install ninja cmake pybind11

# Clone and build
git clone --recurse-submodules https://github.com/triton-lang/triton-cpu.git
cd triton-cpu
TRITON_CPU_BACKEND=1 pip install -e python --no-build-isolation
```

Requires: LLVM 18+, ~20 min build time.  Pre-built wheels sometimes published
at [triton-cpu releases](https://github.com/triton-lang/triton-cpu/releases).

Running the benchmark once triton-cpu is installed:
```bash
venvs/nogil/bin/python -m benchmarks.bench_triton 1048576
```

**NoGIL notes** (same as torch above): triton imports re-enable the GIL.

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
- [triton NoGIL tracking](https://github.com/triton-lang/triton/issues/5563)
