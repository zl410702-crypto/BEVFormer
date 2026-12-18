#!/usr/bin/env bash
# Sequential, resumable evaluation of the four RTX 3090 Tiny engines.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
if [[ ${1:-} == --help ]]; then
  echo "Usage: bash tools/run_tiny_accuracy.sh"
  echo "Overrides: PYTHON TRT_ROOT CUDA_ROOT MAX_GPU_MEMORY_MIB OUTPUT_ROOT"
  exit 0
fi
[[ $# == 0 ]] || { echo "Unexpected arguments" >&2; exit 2; }
PYTHON="${PYTHON:-/disk8T/zl/conda_envs/bevformer_export/bin/python}"
[[ -x "$PYTHON" ]] || PYTHON=python3
TRT_ROOT="${TRT_ROOT:-$ROOT/build/server_sdk}"
CUDA_ROOT="${CUDA_ROOT:-/usr/local/cuda-11.2}"
MAX_GPU_MEMORY_MIB="${MAX_GPU_MEMORY_MIB:-20000}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$ROOT/evaluation/tiny_accuracy}"
CONFIG="$ROOT/projects/configs/bevformer/bevformer_tiny.py"
DATA="$ROOT/data/val_prepared_retry/dataset"
ANN="$ROOT/data/infos_val/nuscenes_infos_temporal_val.pkl"
SRC="$ROOT/tensorrt_plugins/ms_deformable_attention/validation/stateful_eval_runtime.cpp"
BUILD="$ROOT/build/tiny_eval"
LIB="$BUILD/libstateful_eval.so"
LEGACY="$ROOT/build/trt_x86/ms_deformable_attention/libms_deformable_attention_plugin.so"
NEW="$ROOT/build/trt_x86/msda_v1_v2/libbevformer_msda_v1v2.so"
ENG="$ROOT/engines/rtx3090"
names=(v1_int8 v2_int8 old_int8 old_fp32)
plugins=("$NEW" "$NEW" "$LEGACY" "$LEGACY")
for file in "$CONFIG" "$ANN" "$SRC" "$NEW" "$LEGACY" \
  "$TRT_ROOT/include/NvInfer.h" "$TRT_ROOT/lib/libnvinfer.so" \
  "$CUDA_ROOT/include/cuda_runtime_api.h" "$CUDA_ROOT/lib64/libcudart.so"; do
  [[ -f "$file" ]] || { echo "Missing file: $file" >&2; exit 1; }
done
[[ -d "$DATA/v1.0-trainval" ]] || { echo "Missing dataset metadata: $DATA" >&2; exit 1; }
for name in "${names[@]}"; do
  [[ -f "$ENG/tiny_$name.engine" ]] || { echo "Missing engine: tiny_$name.engine" >&2; exit 1; }
done
export LD_LIBRARY_PATH="$TRT_ROOT/lib:$CUDA_ROOT/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$ROOT/tools:$ROOT:${PYTHONPATH:-}"
export OMP_NUM_THREADS=1
mkdir -p "$BUILD" "$OUTPUT_ROOT"
if [[ ! -f "$LIB" || "$SRC" -nt "$LIB" ]]; then
  echo "Compiling evaluation runtime"
  g++ -std=c++14 -O2 -shared -fPIC "$SRC" \
    -I "$TRT_ROOT/include" -I "$CUDA_ROOT/include" \
    -L "$TRT_ROOT/lib" -L "$CUDA_ROOT/lib64" -lnvinfer -lcudart -ldl \
    -o "$LIB.tmp.$$"
  mv "$LIB.tmp.$$" "$LIB"
fi
for i in "${!names[@]}"; do
  name="${names[$i]}"
  engine="$ENG/tiny_$name.engine"
  plugin="${plugins[$i]}"
  out="$OUTPUT_ROOT/$name"
  mkdir -p "$out"
  # Prevent reuse of scene results after an input binary changes.
  fingerprint="$out/inputs.sha256"
  sha256sum "$engine" "$plugin" "$ANN" "$CONFIG" "$SRC" "$LIB" > "$out/inputs.sha256.tmp"
  if [[ -f "$fingerprint" ]]; then
    if ! cmp -s "$fingerprint" "$out/inputs.sha256.tmp"; then
      rm "$out/inputs.sha256.tmp"
      echo "Inputs changed for $name. Use a new OUTPUT_ROOT." >&2
      exit 1
    fi
    rm "$out/inputs.sha256.tmp"
  else
    if [[ -d "$out/scenes" ]] && [[ -n "$(find "$out/scenes" -name '*.json' -print -quit)" ]]; then
      rm "$out/inputs.sha256.tmp"
      echo "Unverified existing scene results in $out. Use a new OUTPUT_ROOT." >&2
      exit 1
    fi
    mv "$out/inputs.sha256.tmp" "$fingerprint"
  fi
  echo "=== $name: inference ==="
  override=()
  if [[ "$name" == old_fp32 ]]; then
    override=(NVIDIA_TF32_OVERRIDE=0)
  fi
  env -u NVIDIA_TF32_OVERRIDE "${override[@]}" "$PYTHON" -u tools/evaluate_stateful_engine.py \
    --phase infer --config "$CONFIG" --dataroot "$DATA" --ann-file "$ANN" \
    --output "$out" --engine "$engine" --plugin "$plugin" --library "$LIB" \
    --max-gpu-memory-mib "$MAX_GPU_MEMORY_MIB" 2>&1 | tee -a "$out/infer.log"
  echo "=== $name: evaluation ==="
  env -u NVIDIA_TF32_OVERRIDE "${override[@]}" "$PYTHON" -u tools/evaluate_stateful_engine.py \
    --phase evaluate --config "$CONFIG" --dataroot "$DATA" --ann-file "$ANN" \
    --output "$out" --max-gpu-memory-mib "$MAX_GPU_MEMORY_MIB" 2>&1 | tee -a "$out/evaluate.log"
done
"$PYTHON" tools/summarize_tiny_accuracy.py "$OUTPUT_ROOT"
