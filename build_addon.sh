set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"

blender=/opt/blender-5.2.3-linux-x64/blender
python=/opt/blender-5.2.3-linux-x64/5.2/python/bin/python3.13
wheel=ai_retopo_core-0.1.0-cp313-cp313-manylinux_2_34_x86_64.whl
out=ai_retopo_core/target/wheels
zip="$PWD/ai_retopo_bridge-linux-x64.zip"

maturin build --release \
  --manifest-path ai_retopo_core/Cargo.toml \
  --interpreter "$python" \
  --compatibility manylinux_2_34 \
  --out "$out"

mkdir -p ai_retopo_addon/wheels
cp "$out/$wheel" "ai_retopo_addon/wheels/$wheel"

"$blender" --command extension build \
  --source-dir "$PWD/ai_retopo_addon" \
  --output-filepath "$zip"

"$blender" --command extension validate "$zip"