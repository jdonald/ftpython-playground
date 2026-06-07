"""Build the histogram_atomic C extension."""
from setuptools import setup, Extension
import sys

extra_compile_args = ["-std=c11", "-O2", "-Wall"]
if sys.platform != "win32":
    extra_compile_args.append("-fPIC")

ext = Extension(
    "histogram_atomic",
    sources=["histogram_atomic.c"],
    extra_compile_args=extra_compile_args,
)

setup(
    name="histogram_atomic",
    version="1.0.0",
    ext_modules=[ext],
)
