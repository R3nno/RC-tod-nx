#!/usr/bin/env bash
set -euo pipefail
export DEVKITPRO=/opt/devkitpro
export DEVKITARM=/opt/devkitpro/devkitARM
export DEVKITA64=/opt/devkitpro/devkitA64
export PATH="$DEVKITA64/bin:/opt/devkitpro/tools/bin:/opt/devkitpro/msys2/usr/bin:$PATH"

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
BUILD="$ROOT/build/switch_deko"
mkdir -p "$BUILD"

if [ ! -f "$BUILD/CMakeCache.txt" ]; then
    cmake -S "$ROOT/switch" -B "$BUILD" -DCMAKE_TOOLCHAIN_FILE="/opt/devkitpro/cmake/Switch.cmake" -DUSE_DEKO3D=ON
fi
find "$BUILD" -name "compiler_depend.make" -exec sh -c 'for f; do : > "$f"; done' _ {} +
cmake --build "$BUILD" --target tod_switch_nro -j16
echo "Built deko3d NRO at: $BUILD/tod_switch.nro"
