#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 6 ]]; then
  echo "Usage: bash $0 BUILDER PLUGIN ONNX CALIB_ROOT ENGINE CACHE" >&2
  exit 2
fi

builder=$1
plugin=$2
onnx=$3
calibration=$4
engine=$5
cache=$6
scenes="$calibration/calibration_scenes.txt"

[[ -x "$builder" && -f "$plugin" && -f "$onnx" && -f "$scenes" ]] || {
  echo "Missing builder, plugin, ONNX or calibration scenes" >&2
  exit 1
}
[[ ! -e "$engine" && ! -e "$cache" ]] || {
  echo "Engine or cache already exists; choose new output paths" >&2
  exit 1
}
exec "$builder" "$onnx" "$plugin" "$calibration" "$scenes" "$engine" "$cache" \
  --workspace-mib=1024 --min-timing-iterations=1 --avg-timing-iterations=1 \
  --expected-plugin-layers=12
