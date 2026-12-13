#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || fail 'This package targets Linux x86-64.'
blender=$(command -v "${BLENDER_BIN:-blender}") || fail 'Install Blender or set BLENDER_BIN to its executable.'
command -v cargo >/dev/null || fail 'Install the stable Rust toolchain (cargo and rustc).'
command -v maturin >/dev/null || fail 'Install the build dependencies: python3 -m pip install -r requirements.txt'

python=${BLENDER_PYTHON:-}
if [[ -z $python ]]; then
  blender_dir=$(dirname -- "$(readlink -f -- "$blender")")
  for candidate in "$blender_dir"/[0-9]*.[0-9]*/python/bin/python3.13; do
    if [[ -x $candidate ]]; then
      python=$candidate
      break
    fi
  done
  if [[ -z $python ]]; then
    python=$(command -v python3.13) || fail 'Set BLENDER_PYTHON to a CPython 3.13 executable.'
  fi
fi
"$python" -c 'import sys; sys.exit(sys.implementation.name != "cpython" or sys.version_info[:2] != (3, 13))' \
  || fail 'BLENDER_PYTHON must be CPython 3.13.'

addon="$PWD/ai_retopo_addon"
wheel=$("$python" -c 'import sys, tomllib; from pathlib import Path; print(Path(tomllib.loads(Path(sys.argv[1]).read_text())["wheels"][0]).name)' \
  "$addon/blender_manifest.toml")
model=${RETOPO_GNN_MODEL:-$addon/gnn_model.json}
[[ -r $model ]] || fail "Model not found: $model"

stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
mkdir -p "$stage/addon/wheels" "$stage/wheels"
cp -- "$addon"/*.py "$addon/blender_manifest.toml" "$stage/addon/"
cp -- "$model" "$stage/addon/gnn_model.json"

maturin build --release --locked \
  --manifest-path ai_retopo_core/Cargo.toml \
  --interpreter "$python" \
  --compatibility manylinux_2_34 \
  --out "$stage/wheels"
[[ -f $stage/wheels/$wheel ]] || fail "Built wheel does not match blender_manifest.toml: expected $wheel"
cp -- "$stage/wheels/$wheel" "$stage/addon/wheels/"

zip=ai_retopo_bridge-linux-x64.zip
"$blender" --factory-startup --command extension build \
  --source-dir "$stage/addon" \
  --output-filepath "$stage/$zip"
"$blender" --factory-startup --command extension validate "$stage/$zip"
mv -- "$stage/$zip" "$PWD/$zip"
