#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$(command -v "${ISAC_PYTHON:-python}")"
export MAX_JOBS="${MAX_JOBS:-2}"
for backend in gaussian-rasterization simple-knn pup-fisher; do
    (cd -- "$root/submodules/$backend" && "$python_bin" setup.py build_ext --inplace)
done
