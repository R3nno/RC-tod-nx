#!/usr/bin/env bash
set -e
export DEVKITPRO=/opt/devkitpro
export PATH="$DEVKITPRO/tools/bin:$DEVKITPRO/devkitA64/bin:$PATH"

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"

cmake -S "$ROOT_DIR/switch" -B "$ROOT_DIR/build/switch" \
    -DCMAKE_TOOLCHAIN_FILE=/opt/devkitpro/cmake/Switch.cmake \
    -DCMAKE_DEPENDS_USE_COMPILER=FALSE \
    -DCMAKE_BUILD_TYPE=Release

cmake --build "$ROOT_DIR/build/switch" --target tod_switch_nro -j16 -- -k
