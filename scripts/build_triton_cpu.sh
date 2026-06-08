#!/usr/bin/env bash
# build_triton_cpu.sh — build the experimental triton-cpu backend against a
# matching LLVM, for a given Python interpreter (GIL or free-threaded).
#
# Usage:
#   scripts/build_triton_cpu.sh <python>            # use $LLVM_SYSPATH or distro LLVM
#   scripts/build_triton_cpu.sh <python> --build-llvm  # build the pinned LLVM from source
#
# Examples:
#   scripts/build_triton_cpu.sh venvs/nogil/bin/python --build-llvm
#   LLVM_SYSPATH=/usr/lib/llvm-21 scripts/build_triton_cpu.sh venvs/gil/bin/python
#
# Why this script exists
# ----------------------
# Building triton-cpu in a restricted / CPU-only environment hits three snags
# that the upstream instructions don't mention:
#   1. The NVIDIA backend downloads nvcc/cuobjdump/nvdisasm at *configure* time
#      from developer.download.nvidia.com -> 403 on CPU/locked-down networks.
#   2. Triton downloads a prebuilt LLVM matching its pinned commit from an Azure
#      blob host -> often 403.
#   3. The pinned LLVM is a recent dev snapshot; distro LLVM is usually too old
#      and fails with MLIR/tablegen API errors (discardableAttrs, getName final).
# This script works around all three.

set -euo pipefail

PYTHON="${1:?usage: build_triton_cpu.sh <python> [--build-llvm]}"
BUILD_LLVM="${2:-}"
PYTHON="$(cd "$(dirname "$PYTHON")" && pwd)/$(basename "$PYTHON")"  # absolutize

WORK="${TRITON_CPU_WORK:-/tmp/triton-cpu-build}"
SRC="$WORK/triton-cpu"
mkdir -p "$WORK"

echo ">>> Building triton-cpu for: $PYTHON"
"$PYTHON" -c "import sys; print('    Python', sys.version.split()[0],
'GIL' if getattr(sys,'_is_gil_enabled',lambda:True)() else 'NoGIL')"

# --- 1. clone -------------------------------------------------------------
if [ ! -d "$SRC" ]; then
    echo ">>> Cloning triton-cpu..."
    git clone --recurse-submodules https://github.com/triton-lang/triton-cpu.git "$SRC"
fi
cd "$SRC"
LLVM_HASH="$(head -c 8 cmake/llvm-hash.txt)"
echo ">>> triton-cpu pins LLVM commit: $LLVM_HASH"

# --- 2. obtain a matching LLVM -------------------------------------------
if [ "$BUILD_LLVM" = "--build-llvm" ] && [ -z "${LLVM_SYSPATH:-}" ]; then
    FULL_HASH="$(cat cmake/llvm-hash.txt | head -c 40)"
    LLVM_SRC="$WORK/llvm-src"
    LLVM_BUILD="$WORK/llvm-build"
    LLVM_INSTALL="$WORK/llvm-install"
    if [ ! -f "$LLVM_INSTALL/bin/mlir-tblgen" ]; then
        echo ">>> Fetching LLVM source at $FULL_HASH (shallow)..."
        mkdir -p "$LLVM_SRC" && cd "$LLVM_SRC"
        git init -q
        git remote add origin https://github.com/llvm/llvm-project.git 2>/dev/null || true
        git fetch --depth 1 origin "$FULL_HASH"
        git checkout -q FETCH_HEAD
        echo ">>> Configuring minimal LLVM+MLIR (Release, shared, X86 only)..."
        cmake -G Ninja -S llvm -B "$LLVM_BUILD" \
            -DCMAKE_BUILD_TYPE=Release \
            -DLLVM_ENABLE_PROJECTS=mlir \
            -DLLVM_TARGETS_TO_BUILD=X86 \
            -DLLVM_ENABLE_ASSERTIONS=ON \
            -DBUILD_SHARED_LIBS=ON \
            -DLLVM_ENABLE_RTTI=ON \
            -DLLVM_INSTALL_UTILS=ON \
            -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
            -DLLVM_INCLUDE_BENCHMARKS=OFF -DMLIR_INCLUDE_TESTS=OFF \
            -DCMAKE_INSTALL_PREFIX="$LLVM_INSTALL"
        echo ">>> Building LLVM (this is the long part, ~1-2 h on 4 cores)..."
        ninja -C "$LLVM_BUILD"
        ninja -C "$LLVM_BUILD" install
    fi
    export LLVM_SYSPATH="$LLVM_INSTALL"
    cd "$SRC"
fi

if [ -z "${LLVM_SYSPATH:-}" ]; then
    echo "!!! No LLVM_SYSPATH set and --build-llvm not given."
    echo "!!! Set LLVM_SYSPATH to an LLVM matching commit $LLVM_HASH, or re-run"
    echo "!!! with --build-llvm to build it from source."
    exit 1
fi
echo ">>> Using LLVM at: $LLVM_SYSPATH"

# --- 3. patch setup to skip NVIDIA toolchain download & build CPU only ----
# Make backend selection honor TRITON_CODEGEN_BACKENDS.
if grep -q 'BackendInstaller.copy(\["nvidia", "amd", "cpu"\])' setup.py; then
    python3 - <<'PYEOF'
import re, io
p = "setup.py"
s = open(p).read()
s = s.replace(
    'backends = [*BackendInstaller.copy(["nvidia", "amd", "cpu"]), *BackendInstaller.copy_externals()]',
    '_names = os.environ.get("TRITON_CODEGEN_BACKENDS", "nvidia;amd;cpu").split(";")\n'
    'backends = [*BackendInstaller.copy([b for b in _names if b]), *BackendInstaller.copy_externals()]'
)
open(p, "w").write(s)
print("    patched setup.py backend selection")
PYEOF
fi
# Make the NVIDIA toolchain download skippable.
if ! grep -q TRITON_SKIP_NVIDIA_DOWNLOAD python/build_helpers.py; then
    python3 - <<'PYEOF'
p = "python/build_helpers.py"
s = open(p).read()
needle = "def download_and_copy_dependencies(helper_args: BuildHelperArgs):\n"
inject = (needle +
    '    import os as _os\n'
    '    if _os.environ.get("TRITON_SKIP_NVIDIA_DOWNLOAD", "0") == "1":\n'
    '        return\n')
if needle in s and "TRITON_SKIP_NVIDIA_DOWNLOAD" not in s:
    s = s.replace(needle, inject, 1)
    open(p, "w").write(s)
    print("    patched build_helpers.py to allow skipping NVIDIA download")
PYEOF
fi

# --- 4. install build deps and compile ------------------------------------
echo ">>> Installing build dependencies..."
uv pip install --python "$PYTHON" ninja cmake pybind11 wheel setuptools >/dev/null

echo ">>> Building & installing triton-cpu (CPU backend only)..."
rm -rf build python/triton.egg-info
env TRITON_CPU_BACKEND=1 \
    TRITON_CODEGEN_BACKENDS=cpu \
    TRITON_SKIP_NVIDIA_DOWNLOAD=1 \
    LLVM_SYSPATH="$LLVM_SYSPATH" \
    MAX_JOBS="${MAX_JOBS:-4}" \
    uv pip install --python "$PYTHON" -e . --no-build-isolation

echo ">>> Done. Verify with:"
echo "    $PYTHON -c 'import triton; from triton.backends import cpu; print(\"triton-cpu OK\")'"
