"""Shared timing and reporting utilities for the NoGIL benchmark suite."""

import sys
import time
import os
from typing import Callable


def is_free_threaded() -> bool:
    return not getattr(sys, "_is_gil_enabled", lambda: True)()


def python_label() -> str:
    v = sys.version_info
    ft = not getattr(sys, "_is_gil_enabled", lambda: True)()
    tag = "nogil" if ft else "gil"
    return f"Python {v.major}.{v.minor}.{v.micro} [{tag}]"


def cpu_count() -> int:
    return os.cpu_count() or 1


def timeit(fn: Callable, *, warmup: int = 1, repeat: int = 5) -> tuple[float, float]:
    """Run fn repeat times and return (median_seconds, min_seconds)."""
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    times.sort()
    median = times[len(times) // 2]
    return median, times[0]


def print_header(title: str) -> None:
    width = 70
    print()
    print("=" * width)
    print(f"  {title}")
    print(f"  {python_label()}  |  {cpu_count()} CPU cores")
    print("=" * width)


def print_result(label: str, seconds: float, *, baseline: float | None = None) -> None:
    speedup = ""
    if baseline is not None and seconds > 0:
        ratio = baseline / seconds
        speedup = f"  ({ratio:.2f}x)"
    print(f"  {label:<42} {seconds * 1000:8.1f} ms{speedup}")


def print_separator() -> None:
    print("  " + "-" * 58)
