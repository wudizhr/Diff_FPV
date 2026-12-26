#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PATH="/usr/local/cuda/bin:$PATH"
if [[ ! -x build/diff_fpv || ! -f build/CMakeCache.txt ]]; then
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
fi
cmake --build build --parallel 4 --target diff_fpv
exec ./build/diff_fpv "$@"
