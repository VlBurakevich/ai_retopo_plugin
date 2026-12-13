#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    printf 'Usage: %s RUN_DIRECTORY\n' "$0" >&2
    exit 2
fi

root=$(dirname -- "$(dirname -- "$(realpath -- "${BASH_SOURCE[0]}")")")
script="$root/benchmarks/gnn_fit.py"
run=$1
python=${PYTHON:-python3}
level=${LEVEL:-0}

mkdir -p -- "$run"
exec > >(tee -a "$run/run.log") 2>&1

blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
    --python "$script" -- collect --run "$run" --level "$level" --probes "${PROBES:-32768}"
"$python" -u "$script" train --run "$run" --level "$level" \
    --epochs "${EPOCHS:-30}" --threads "${THREADS:-4}"
blender -b --factory-startup --disable-autoexec --python-exit-code 1 \
    --python "$script" -- evaluate --split validation --run "$run" --level "$level"
"$python" "$script" report --split validation --run "$run" --level "$level"
