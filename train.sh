#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
export PATH="/usr/local/cuda/bin:$PATH"
if [[ ! -f build/CMakeCache.txt ]]; then
    cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
fi
cmake --build build --parallel 4 --target fpv_batch
if [[ -z "${FPV_PYTHON:-}" ]]; then
    FPV_PYTHON=python3
    if [[ -z "${VIRTUAL_ENV:-}${CONDA_PREFIX:-}" && -x "$HOME/miniconda3/envs/diffphysdrone/bin/python" ]]; then
        FPV_PYTHON="$HOME/miniconda3/envs/diffphysdrone/bin/python"
    fi
fi
if [[ "${1:-}" == "--test" ]]; then
    cmake --build build --parallel 4 --target training_reference
    exec "$FPV_PYTHON" -m unittest discover -s tests -p test_training.py -v
fi
if [[ "${1:-}" == "--speed-eval" ]]; then
    shift
    exec "$FPV_PYTHON" -m fpv_train.speed_eval "$@"
fi
exec "$FPV_PYTHON" -m fpv_train.train "$@"
