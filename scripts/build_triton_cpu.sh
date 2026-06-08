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
# Building triton-cpu in a CPU-only environment hits many snags that upstream
# docs don't mention:
#
# 1. The NVIDIA backend downloads nvcc/cuobjdump/nvdisasm at *configure* time
#    from developer.download.nvidia.com → 403 on CPU-only / locked-down networks.
# 2. Triton downloads a prebuilt LLVM matching its pinned commit from Azure
#    blob → often 403.
# 3. The pinned LLVM is a recent dev snapshot; distro LLVM is usually too old
#    and fails with MLIR/tablegen API errors.
# 4. LLVM must be built with NVPTX and AMDGPU targets (in addition to X86),
#    because triton's AMD backend links against them even in CPU-only mode.
# 5. LLD must be built from the SAME LLVM source (not distro lld-18), because
#    LLD's CMake config requires an exact LLVM version match.
# 6. CRITICAL: triton-cpu MUST be compiled with the same C++ compiler used to
#    build LLVM (typically clang++-18). Using g++ causes MLIR TypeID mismatches
#    because __PRETTY_FUNCTION__ produces different type-name strings in each
#    compiler, causing TypeID lookup collisions at runtime.
# 7. The NVIDIA GPU dialect tablegen targets are NOT included when
#    TRITON_CODEGEN_BACKENDS=cpu, but core triton files still #include the
#    generated headers. Run tblgen manually on the nvidia/include sources first.
# 8. BUILD_SHARED_LIBS=ON in LLVM causes TypeID issues across shared-lib
#    boundaries when different compilers are mixed (see point 6).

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

        echo ">>> Configuring LLVM+MLIR+LLD (Release, shared, X86+NVPTX+AMDGPU)..."
        # NVPTX and AMDGPU targets are required even for CPU-only Triton builds
        # because the AMD backend links against them. LLD must come from the
        # same source tree because LLDConfig.cmake requires exact LLVM version match.
        # IMPORTANT: Use clang-18 (or system clang) to match the compiler that
        # will later compile triton-cpu. Mixing compilers causes TypeID mismatches.
        cmake -G Ninja -S llvm -B "$LLVM_BUILD" \
            -DCMAKE_BUILD_TYPE=Release \
            -DLLVM_ENABLE_PROJECTS="mlir;lld" \
            -DLLVM_TARGETS_TO_BUILD="X86;NVPTX;AMDGPU" \
            -DLLVM_ENABLE_ASSERTIONS=ON \
            -DBUILD_SHARED_LIBS=ON \
            -DLLVM_ENABLE_RTTI=ON \
            -DLLVM_INSTALL_UTILS=ON \
            -DLLVM_INCLUDE_TESTS=OFF -DLLVM_INCLUDE_EXAMPLES=OFF \
            -DLLVM_INCLUDE_BENCHMARKS=OFF -DMLIR_INCLUDE_TESTS=OFF \
            -DCMAKE_INSTALL_PREFIX="$LLVM_INSTALL"

        echo ">>> Building LLVM (long step, ~1-3 h with -j4)..."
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

# Detect the compiler that was used to build LLVM so we can match it.
# If LLVM_SYSPATH has clang in its bin, use that; else fall back to g++.
if [ -x "$LLVM_SYSPATH/bin/clang" ]; then
    export CC="$LLVM_SYSPATH/bin/clang"
    export CXX="$LLVM_SYSPATH/bin/clang++"
elif which clang++-18 >/dev/null 2>&1; then
    export CC=clang-18
    export CXX=clang++-18
fi
echo ">>> Using C++ compiler: ${CXX:-$(which c++)}"

# --- 3. patch source to skip NVIDIA toolchain download & build CPU only ----
# Make backend selection honor TRITON_CODEGEN_BACKENDS env var.
if grep -q 'BackendInstaller.copy(\["nvidia", "amd", "cpu"\])' setup.py; then
    python3 - <<'PYEOF'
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

# Patch LLD find_package in AMD backend to be optional (lld-18 from distro
# requires LLVM-18 exactly and conflicts with our custom LLVM build).
if grep -q "find_package(LLD.*REQUIRED" third_party/amd/CMakeLists.txt; then
    sed -i 's/find_package(LLD CONFIG/find_package(LLD CONFIG QUIET/' \
        third_party/amd/CMakeLists.txt
    echo "    patched AMD CMakeLists.txt: LLD optional"
fi

# Stub out the nvidia gsan GPU runtime (requires clang CUDA, not available here).
# The gsan stub in CMakeLists.txt above handles this via cmake -E touch.

# --- 4. pre-generate NVIDIA GPU dialect tablegen files ---------------------
# TritonInstrumentToLLVM and other core libs include nvidia/include/Dialect/NVGPU/IR/Dialect.h
# which needs Dialect.h.inc from tablegen. When TRITON_CODEGEN_BACKENDS=cpu,
# the nvidia third_party subdirectory is not added to cmake, so these .inc
# files are never generated. Generate them manually.
TBLGEN="$LLVM_SYSPATH/bin/mlir-tblgen"
NVIDIA_IR="$SRC/third_party/nvidia/include/Dialect/NVGPU/IR"
COMMON_TBLGEN_FLAGS="-I $SRC/third_party/nvidia/include -I $NVIDIA_IR -I $LLVM_SYSPATH/include -I $SRC/include"

if [ ! -f "$NVIDIA_IR/Dialect.h.inc" ]; then
    echo ">>> Pre-generating NVGPU dialect tablegen files..."
    $TBLGEN -gen-dialect-decls -dialect=nvg $COMMON_TBLGEN_FLAGS \
        "$NVIDIA_IR/NVGPUOps.td" -o "$NVIDIA_IR/Dialect.h.inc"
    $TBLGEN -gen-dialect-defs -dialect=nvg $COMMON_TBLGEN_FLAGS \
        "$NVIDIA_IR/NVGPUOps.td" -o "$NVIDIA_IR/Dialect.cpp.inc"
    $TBLGEN -gen-llvmir-conversions $COMMON_TBLGEN_FLAGS \
        "$NVIDIA_IR/NVGPUOps.td" -o "$NVIDIA_IR/OpsConversions.inc"
    $TBLGEN -gen-op-decls $COMMON_TBLGEN_FLAGS \
        "$NVIDIA_IR/NVGPUOps.td" -o "$NVIDIA_IR/Ops.h.inc"
    $TBLGEN -gen-op-defs $COMMON_TBLGEN_FLAGS \
        "$NVIDIA_IR/NVGPUOps.td" -o "$NVIDIA_IR/Ops.cpp.inc"
    $TBLGEN -gen-enum-decls $COMMON_TBLGEN_FLAGS \
        "$NVIDIA_IR/NVGPUOps.td" -o "$NVIDIA_IR/OpsEnums.h.inc"
    $TBLGEN -gen-enum-defs $COMMON_TBLGEN_FLAGS \
        "$NVIDIA_IR/NVGPUOps.td" -o "$NVIDIA_IR/OpsEnums.cpp.inc"
    $TBLGEN -gen-attrdef-decls $COMMON_TBLGEN_FLAGS \
        "$NVIDIA_IR/NVGPUAttrDefs.td" -o "$NVIDIA_IR/NVGPUAttrDefs.h.inc" 2>/dev/null || true
    $TBLGEN -gen-attrdef-defs $COMMON_TBLGEN_FLAGS \
        "$NVIDIA_IR/NVGPUAttrDefs.td" -o "$NVIDIA_IR/NVGPUAttrDefs.cpp.inc" 2>/dev/null || true
fi

# --- 5. install build deps and compile ------------------------------------
echo ">>> Installing build dependencies..."
"$PYTHON" -m pip install ninja cmake pybind11 wheel setuptools 2>/dev/null || true

PYBIND11_DIR=$("$PYTHON" -c "import pybind11; import os; print(os.path.dirname(pybind11.get_cmake_dir()))")
TRITON_WHEEL="/tmp/triton-wheel-$$"
mkdir -p "$TRITON_WHEEL"
TRITON_CACHE="/tmp/triton-cache-$$"
mkdir -p "$TRITON_CACHE"

BUILD_DIR="$SRC/build/cmake.linux-$(uname -m)-cpython-$(python3 -c 'import sys; print(sys.version_info.major*100+sys.version_info.minor)')"
rm -rf "$BUILD_DIR"
mkdir -p "$BUILD_DIR"

echo ">>> Configuring triton-cpu cmake (CPU backend + clang)..."
TRITON_SKIP_NVIDIA_DOWNLOAD=1 \
CC="${CC:-cc}" CXX="${CXX:-c++}" cmake "$SRC" \
  -G Ninja \
  -B "$BUILD_DIR" \
  -DLLVM_INCLUDE_DIRS="$LLVM_SYSPATH/include" \
  -DLLVM_LIBRARY_DIR="$LLVM_SYSPATH/lib" \
  -DLLVM_SYSPATH="$LLVM_SYSPATH" \
  -DTRITON_CODEGEN_BACKENDS=cpu \
  -DLLD_DIR="$LLVM_SYSPATH/lib/cmake/lld" \
  -DCMAKE_C_COMPILER="${CC:-cc}" \
  -DCMAKE_CXX_COMPILER="${CXX:-c++}" \
  -DTRITON_CACHE_PATH="$TRITON_CACHE" \
  -DCMAKE_LIBRARY_OUTPUT_DIRECTORY="$SRC/python/triton/_C" \
  -DPYTHON_EXECUTABLE="$PYTHON" \
  -Dpybind11_DIR="$PYBIND11_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DTRITON_BUILD_TESTING=OFF \
  -DTRITON_BUILD_PYTHON_MODULE=ON \
  -DCUPTI_INCLUDE_DIR="$SRC/third_party/nvidia/backend/include" \
  -DTRITON_BUILD_PROTON=OFF \
  -DTRITON_WHEEL_DIR="$TRITON_WHEEL"

echo ">>> Building triton-cpu (CPU backend only)..."
ninja -C "$BUILD_DIR" -j"${MAX_JOBS:-4}"

echo ">>> Installing Python package (editable)..."
"$PYTHON" -m pip install -e "$SRC" --no-build-isolation

echo ""
echo ">>> Done! Verify with:"
echo "    $PYTHON -c 'import triton; from triton.backends import cpu; print(\"triton-cpu OK\")'"
echo ""
echo ">>> Note: libtriton.so re-enables the GIL due to MLIR shared-lib usage."
echo "    Run with PYTHON_GIL=0 or use sys._is_gil_enabled() to check."
