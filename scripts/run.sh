#!/usr/bin/env bash
set -euo pipefail
root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
python_bin="$(command -v "${ISAC_PYTHON:-python}")"
prefix_lib="$("$python_bin" -c 'import sys; print(sys.prefix + "/lib")')"
torch_lib="$("$python_bin" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')"

# Some Linux distributions expose libcuda.so.1 without the unversioned name.
driver="$(ldconfig -p 2>/dev/null | awk '/libcuda\.so\.1 / && /x86-64/ && !found {print $NF; found=1}')" || driver=""
if [[ -n "$driver" && -f "$driver" ]]; then
    mkdir -p -- "$root/.runtime/lib"
    driver_alias="$root/.runtime/lib/libcuda.so"
    if [[ ! -e "$driver_alias" ]]; then
        ln -s -- "$driver" "$driver_alias" 2>/dev/null || [[ -e "$driver_alias" ]]
    fi
fi

export PYTHONPATH="$root:$root/submodules/simple-knn${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$root/.runtime/lib:$prefix_lib:$torch_lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cd -- "$root"
exec "$python_bin" "$@"
