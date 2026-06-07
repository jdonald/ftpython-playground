#!/usr/bin/env python3
"""
run_benchmarks.py — NoGIL Python benchmark suite entry point.

Usage
-----
Run all benchmarks with the current interpreter:
    python run_benchmarks.py

Run only specific benchmarks:
    python run_benchmarks.py --bench pi histogram

Cross-interpreter comparison (spawns subprocesses):
    python run_benchmarks.py --compare

The --compare mode re-runs this script under every Python interpreter found in
the venvs/ directory plus the system python3, printing a summary table at the end.
"""

import argparse
import os
import subprocess
import sys
import json
import time

# ------------------------------------------------------------------ #
# Path setup — allow running from repo root without install           #
# ------------------------------------------------------------------ #
ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# ------------------------------------------------------------------ #
# Individual benchmark runners                                        #
# ------------------------------------------------------------------ #

BENCHMARKS = {
    "pi":        "benchmarks.bench_pi",
    "mergesort": "benchmarks.bench_mergesort",
    "histogram": "benchmarks.bench_histogram",
    "torch":     "benchmarks.bench_torch",
    "triton":    "benchmarks.bench_triton",
}


def run_all(benches: list[str], quick: bool = False) -> None:
    size_factor = 0.2 if quick else 1.0

    from benchmarks.utils import python_label, cpu_count, is_free_threaded
    print()
    print("╔══════════════════════════════════════════════════════════════════════╗")
    print("║           Free-Threaded Python Benchmark Suite                      ║")
    print("╚══════════════════════════════════════════════════════════════════════╝")
    print(f"  interpreter : {sys.executable}")
    print(f"  {python_label()}")
    print(f"  CPU cores   : {cpu_count()}")
    print()

    if "pi" in benches:
        from benchmarks.bench_pi import run as run_pi
        run_pi(n_terms=int(2_000_000 * size_factor))

    if "mergesort" in benches:
        from benchmarks.bench_mergesort import run as run_sort
        run_sort(size=int(50_000 * size_factor))

    if "histogram" in benches:
        from benchmarks.bench_histogram import run as run_hist
        run_hist(n=int(1_000_000 * size_factor))

    if "torch" in benches:
        from benchmarks.bench_torch import run as run_torch
        run_torch()

    if "triton" in benches:
        from benchmarks.bench_triton import run as run_triton
        run_triton()


# ------------------------------------------------------------------ #
# Cross-interpreter comparison mode                                   #
# ------------------------------------------------------------------ #

def _detect_interp(python: str) -> dict | None:
    """Run the interpreter to detect version and GIL status."""
    try:
        r = subprocess.run(
            [python, "-c",
             "import sys, json; "
             "v=sys.version_info; "
             "print(json.dumps({'major':v.major,'minor':v.minor,'micro':v.micro,"
             "'free_threaded':not getattr(sys,'_is_gil_enabled',lambda:True)()}))"],
            capture_output=True, text=True, timeout=10,
        )
        lines = [l for l in r.stdout.strip().splitlines() if l.startswith("{")]
        if lines:
            return json.loads(lines[-1])
    except Exception:
        pass
    return None


def find_interpreters() -> list[tuple[str, str]]:
    """Return list of (binary_path, label) for available Python interpreters."""
    import shutil
    candidates = []
    seen: set[str] = set()  # avoid duplicates (same binary, different paths)

    def _add(path: str) -> None:
        real = os.path.realpath(path)
        if real in seen:
            return
        info = _detect_interp(path)
        if info is None:
            return
        seen.add(real)
        ft = info["free_threaded"]
        v = f"{info['major']}.{info['minor']}.{info['micro']}"
        tag = "NoGIL/free-threaded" if ft else "GIL"
        label = f"Python {v} [{tag}]"
        candidates.append((path, label))

    # Prefer venv pythons so they have the packages installed
    for venv_name in ("gil", "nogil"):
        python = os.path.join(ROOT, "venvs", venv_name, "bin", "python")
        if os.path.exists(python):
            _add(python)

    # Then any system/uv-managed interpreters on PATH
    for name in ("python3.13", "python3.13t", "python3.14", "python3.14t"):
        path = shutil.which(name)
        if path:
            _add(path)

    return candidates


def _run_bench_subprocess(python: str, bench: str, quick: bool) -> dict:
    """Run a single benchmark in a subprocess, return timing dict."""
    env = os.environ.copy()
    env["PYTHONPATH"] = ROOT
    cmd = [
        python, "-c",
        f"""
import sys, time, json
sys.path.insert(0, '{ROOT}')

results = {{}}

if '{bench}' == 'pi':
    from benchmarks.bench_pi import leibniz_pi, leibniz_pi_parallel
    import os
    n = {int(2_000_000 * (0.2 if quick else 1.0))}
    nc = os.cpu_count() or 1
    import time as _t
    t0 = _t.perf_counter()
    for _ in range(3): leibniz_pi(n)
    t1 = _t.perf_counter()
    results['single'] = (t1 - t0) / 3
    t0 = _t.perf_counter()
    for _ in range(3): leibniz_pi_parallel(n, nc)
    t1 = _t.perf_counter()
    results['parallel'] = (t1 - t0) / 3
    results['threads'] = nc

elif '{bench}' == 'mergesort':
    from benchmarks.bench_mergesort import mergesort, mergesort_parallel
    import random, os, time as _t
    n = {int(50_000 * (0.2 if quick else 1.0))}
    nc = os.cpu_count() or 1
    rng = random.Random(42)
    data = [rng.randint(0, 1_000_000) for _ in range(n)]
    t0 = _t.perf_counter()
    for _ in range(3): mergesort(data)
    results['single'] = (_t.perf_counter() - t0) / 3
    t0 = _t.perf_counter()
    for _ in range(3): mergesort_parallel(data, nc)
    results['parallel'] = (_t.perf_counter() - t0) / 3
    results['threads'] = nc

results['python'] = sys.version
results['free_threaded'] = not getattr(sys, '_is_gil_enabled', lambda: True)()
print(json.dumps(results))
""",
    ]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=120, env=env)
        lines = [l for l in r.stdout.strip().splitlines() if l.startswith("{")]
        if lines:
            return json.loads(lines[-1])
    except Exception as e:
        pass
    return {}


def compare_mode(benches: list[str], quick: bool) -> None:
    interps = find_interpreters()
    if not interps:
        print("No Python interpreters found in venvs/ or PATH.")
        print("Run scripts/setup_envs.sh first, or create venvs/ manually.")
        return

    print()
    print("Cross-interpreter comparison")
    print("=" * 70)
    print(f"  Found {len(interps)} interpreter(s):")
    for p, l in interps:
        print(f"    {l}: {p}")
    print()

    for bench in benches:
        if bench not in ("pi", "mergesort"):
            print(f"  (cross-interp comparison not implemented for '{bench}' — run directly)")
            continue

        print(f"  Benchmark: {bench}")
        print(f"  {'Interpreter':<30} {'single (ms)':>12} {'parallel (ms)':>14} {'speedup':>8}")
        print("  " + "-" * 68)
        for python, label in interps:
            d = _run_bench_subprocess(python, bench, quick)
            if not d:
                print(f"  {label:<30} {'ERROR':>12}")
                continue
            s = d.get("single", 0) * 1000
            p = d.get("parallel", 0) * 1000
            sp = f"{s/p:.2f}x" if p > 0 else "n/a"
            ft = "✓" if d.get("free_threaded") else " "
            threads = d.get("threads", "?")
            print(f"  {ft} {label:<28} {s:>12.1f} {p:>14.1f} {sp:>8}  [{threads} threads]")
        print()


# ------------------------------------------------------------------ #
# CLI                                                                 #
# ------------------------------------------------------------------ #

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Free-threaded Python benchmark suite"
    )
    parser.add_argument(
        "--bench", "-b",
        nargs="+",
        choices=list(BENCHMARKS.keys()) + ["all"],
        default=["all"],
        help="Which benchmarks to run (default: all)",
    )
    parser.add_argument(
        "--compare", "-c",
        action="store_true",
        help="Run cross-interpreter comparison (spawns subprocesses)",
    )
    parser.add_argument(
        "--quick", "-q",
        action="store_true",
        help="Use smaller problem sizes (faster, less accurate)",
    )
    args = parser.parse_args()

    benches = list(BENCHMARKS.keys()) if "all" in args.bench else args.bench

    if args.compare:
        compare_mode(benches, args.quick)
    else:
        run_all(benches, args.quick)


if __name__ == "__main__":
    main()
