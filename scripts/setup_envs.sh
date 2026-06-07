#!/usr/bin/env bash
# setup_envs.sh — create venvs and install all dependencies for the
# free-threaded Python benchmark suite.
#
# Requires:  uv  (https://docs.astral.sh/uv/)
# Optional:  gcc / clang for building the C extension

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

echo "=== Free-threaded Python benchmark setup ==="
echo "Root: $ROOT"
echo

# ---- 1. Install Python interpreters via uv ----
echo ">>> Installing Python interpreters..."
uv python install 3.13      # GIL build
uv python install 3.13t     # free-threaded (NoGIL) build
uv python install 3.14      # GIL build
uv python install 3.14t     # free-threaded (NoGIL) build
echo

# ---- 2. Create venvs ----
echo ">>> Creating virtual environments..."
uv venv venvs/gil   --python 3.13  --clear
uv venv venvs/nogil --python 3.13t --clear
echo

# ---- 3. Install dependencies ----
echo ">>> Installing packages in GIL venv (3.13)..."
uv pip install --python venvs/gil/bin/python   numpy torch triton

echo ">>> Installing packages in NoGIL venv (3.13t)..."
uv pip install --python venvs/nogil/bin/python numpy torch
# Triton installs but triggers a GIL-re-enable warning under 3.13t.
# We still install it so torch.compile works:
uv pip install --python venvs/nogil/bin/python triton || {
    echo "  Warning: triton install failed in nogil venv (non-fatal)"
}
echo

# ---- 4. Build the C extension ----
echo ">>> Building histogram_atomic C extension..."
(cd csrc && ../venvs/gil/bin/python   setup.py build_ext --inplace)
(cd csrc && ../venvs/nogil/bin/python setup.py build_ext --inplace)
echo

echo "=== Setup complete ==="
echo
echo "Run benchmarks:"
echo "  venvs/gil/bin/python   run_benchmarks.py"
echo "  venvs/nogil/bin/python run_benchmarks.py"
echo "  venvs/nogil/bin/python run_benchmarks.py --compare"
