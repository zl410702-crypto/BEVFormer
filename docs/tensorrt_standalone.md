# Standalone TensorRT build

The source build does not require PONY_ASW. It requires a target TensorRT 8
SDK, CUDA toolkit, C++ compiler and cuDNN headers for the V1/V2 plugin.
Use libraries for the same architecture as the build target. For cross
compilation, supply the target toolchain and CUDA configuration.

## Linux x86_64

```bash
cmake -S tensorrt_plugins -B build/trt \
  -DTENSORRT_ROOT=/path/to/tensorrt \
  -DCMAKE_CUDA_COMPILER=/path/to/cuda/bin/nvcc \
  -DBEVFORMER_MSDA_BUILD_TESTS=OFF
cmake --build build/trt -j 2
```

`TENSORRT_ROOT` must contain `include/` and `lib/` or `lib64/`.
Set `CUDNN_INCLUDE_DIR` if cuDNN headers are installed separately.
Use `BEVFORMER_TRT_VERSION=8.4.12.5` to require an exact version when
building for that platform. Set `BEVFORMER_BUILD_V1_V2=OFF` to omit V1/V2.
Set `CMAKE_CUDA_ARCHITECTURES` explicitly for the target GPU if needed.

The V1/V2 library is in `build/trt/msda_v1_v2/`. The legacy plugin and
the `build_bevformer_stateful_int8_engine` executable are in
`build/trt/ms_deformable_attention/`.

## Calibration and Engine

The calibration input package must contain the validated 400 frames from
40 scenes. Convert a captured package to raw tensors if necessary

```bash
python tools/prepare_stateful_calibration_inputs.py \
  --package /path/to/captured_package --output /path/to/calibration_raw
```

Build on the GPU that will run the Engine. Replace the paths with your
local files. Use the plugin matching the ONNX export variant.

```bash
bash tools/build_stateful_engine.sh \
  build/trt/ms_deformable_attention/build_bevformer_stateful_int8_engine \
  build/trt/msda_v1_v2/libbevformer_msda_v1v2.so \
  /path/to/tiny_v1.onnx /path/to/calibration_raw \
  /path/to/tiny_v1.engine /path/to/tiny_v1.cache
```

The script is for Tiny's 12 MSDA layers and fixed input shapes. The builder
enables INT8 with FP16 fallback. Calibration data, model weights, ONNX,
engines and caches are managed separately from source control.
The PONY integration and toolchain remain in the internal repository.
