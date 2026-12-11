# BEVFormer 3090 服务器迁移清单

本文只覆盖 `/home/eric/workspace/bevformer` 下的 PyTorch 基准、ONNX 导出、ModelOpt 量化与本地评测代码。该目录是工作区，**本身不是 Git 仓库**；下面三个子目录分别管理版本。

| 本机目录 | 用途 | Git 来源 / 版本 |
|---|---|---|
| `BEVFormer/` | 模型、NuScenes 数据处理、PyTorch 基准、ONNX 导出、TensorRT 插件实验 | `git@github.com:zl410702-crypto/BEVFormer.git`，当前 `master` |
| `Model-Optimizer-0.41.0/` | ModelOpt 源码及 `examples/bevformer_tiny/` 的量化实验 | `git@github.com:zl410702-crypto/Model-Optimizer.git`；从 `0.41.0` tag（`d39cf45`）起步，实验代码在 `bevformer-tiny-fp32` 分支 |
| `mmdetection3d/` | BEVFormer 所依赖的 MMDetection3D 源码和 CUDA 扩展 | 上游 `open-mmlab/mmdetection3d` 的 `v0.17.1`，本地无改动 |

## 1. 同步代码前先确认 Git 状态

`git clone` 只能取得已推送的 commit。迁移前逐仓检查 `git status`/`git diff` 和远端分支，把需要迁移的代码、文档提交并推送；如果 `bevformer-tiny-fp32` 分支尚未发布，先发布该分支。单独检出上游 `0.41.0` tag 不包含后续 BEVFormer 实验。不要把 `outputs/`、模型权重或 NuScenes 数据提交进 Git。

```bash
cd /home/eric/workspace/bevformer
git -C BEVFormer status --short --branch
git -C Model-Optimizer-0.41.0 status --short --branch
git -C mmdetection3d status --short --branch
```

完成推送后，服务器 clone 到一个工作区，例如：

```bash
mkdir -p ~/workspace/bevformer
cd ~/workspace/bevformer
git clone git@github.com:zl410702-crypto/BEVFormer.git BEVFormer
git clone -b bevformer-tiny-fp32 git@github.com:zl410702-crypto/Model-Optimizer.git Model-Optimizer-0.41.0
git clone --branch v0.17.1 https://github.com/open-mmlab/mmdetection3d.git mmdetection3d
```

在本机和服务器分别记录 `git -C <目录> rev-parse HEAD`，确认代码一致。后续如果只使用预编译的 `mmdet3d==0.17.1`，第三个源码仓库可以省去；需要重新编译其 CUDA 扩展时保留。

## 2. 两套 Conda 环境

两个环境的 PyTorch/CUDA 版本不同，应分别建立。服务器 NVIDIA driver 应能运行选定 PyTorch CUDA wheel；先在服务器检查 `nvidia-smi`。本机现有环境只用于记录依赖，服务器上的 C++/CUDA 扩展须按服务器工具链重新安装或编译。

| 环境 | 本机版本 | 用途 | 依据文件 |
|---|---|---|---|
| `bevformer_export` | Python 3.8.20、PyTorch 1.9.1+cu111、MMCV 1.4.0、MMDetection 2.14.0、MMDetection3D 0.17.1 | BEVFormer PyTorch 基准、数据准备、ONNX 导出 | `BEVFormer/bevformer_env.yml`、`BEVFormer/bevformer_pip_freeze.txt` |
| `modelopt041` | Python 3.10.20、PyTorch 2.8.0+cu128、ModelOpt 0.41.0 | ModelOpt 量化实验及新 ONNX/ORT 工具 | `Model-Optimizer-0.41.0/modelopt041-requirements.txt` |

先尝试在服务器重建 BEVFormer 环境：

```bash
cd ~/workspace/bevformer/BEVFormer
conda env create -n bevformer_export -f bevformer_env.yml
conda activate bevformer_export
python -c 'import torch, mmcv, mmdet, mmdet3d; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(mmcv.__version__, mmdet.__version__, mmdet3d.__version__)'
python -c 'import mmcv._ext; print("mmcv CUDA extension import: OK")'
```

`bevformer_env.yml` 是历史环境快照，包含老版本 wheel 和扩展；若 solver 或 pip 安装失败，应按 `bevformer_pip_freeze.txt` 确定版本并逐项修复，不能把安装失败的环境当作完成。PyTorch 官方仍列有 `1.9.1+cu111`/`torchvision 0.10.1+cu111` 的旧版安装方式：<https://pytorch.org/get-started/previous-versions/>。MMCV 和 MMDetection3D 扩展的 CUDA ABI 要与这个环境的 PyTorch 匹配。

ModelOpt 环境从源码仓库重建：

```bash
cd ~/workspace/bevformer/Model-Optimizer-0.41.0
conda create -n modelopt041 python=3.10 -y
conda activate modelopt041
python -m pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e .
python -c 'import torch, modelopt; print(torch.__version__, torch.cuda.is_available(), modelopt.__version__)'
```

这是安装顺序的起点，`modelopt041-requirements.txt` 是本机完整依赖快照，额外包以实验脚本的 import 和该快照为准。当前本机 `modelopt041` 的 editable 安装仍指向已不存在的 `/home/eric/workspace/Model-Optimizer-0.41.0`，目前 `import modelopt` 返回找不到模块；**不要复制本机的 Conda 目录作为服务器环境**。服务器的源码路径以实际 clone 位置为准，`pip install -e .` 后再验证 import。PyTorch 官方列有 2.8.0/cu128 wheel 命令：<https://pytorch.org/get-started/previous-versions/>。

## 3. 权重、数据和生成文件

Git 不包含模型权重与 NuScenes 数据。至少单独传输：

- Base 权重：本机 `/home/eric/Downloads/bevformer_r101_dcn_24ep.pth`，服务器可放在 `/data/bevformer/checkpoints/`。
- NuScenes `v1.0-trainval/` 元数据、所需 `samples/` 图像和转换器所需的其他原始数据；若重新生成 temporal info，还需 CAN bus expansion 数据。
- 当前 500 帧选择清单：`/media/eric/movedisk/data/nuSenes/calibration/train_day_night_500.json`。它记录 token 和原本的数据根路径；运行时通过 `--dataroot` 指定服务器位置。
- 若要复核已有结果，再传相应的 `golden_samples/`、`golden_tensors*/`、ONNX 和 capture 输出；这些不是重建环境的前置条件。

**不要直接使用本机的 temporal info pkl 跑服务器数据。**当前 `/data/bevformer/nuscenes_calibration_subset/nuscenes_calibration_infos_temporal_train.pkl` 的 `cams.*.data_path` 和 `lidar_path` 内含 `/media/eric/movedisk/...` 绝对路径。服务器把数据放在新路径后，应按 `docs/bevformer_ptq_calibration_data_workflow.md` 的转换步骤重新生成 info pkl，或先核对并可靠地重写全部相关路径。BEVFormer 仓库的 `data/nuscenes`、`data/can_bus` 当前是指向本机 `/data/bevformer/` 的软链接；服务器应把它们改为指向服务器数据目录。

## 4. 服务器最小复现顺序

1. 检查 `nvidia-smi`、Conda、CUDA 编译器和可用磁盘空间；确认两个环境各自能 import，并且 `torch.cuda.is_available()` 为 `True`。
2. 传权重、NuScenes 数据和 500 帧 manifest；在服务器重新生成 temporal info pkl，抽查一条 camera path 实际存在。
3. 在 `bevformer_export` 里用 `tools/run_golden_sample.py` 跑一帧基准，保存检测结果与模型输入；再用 `tools/run_golden_sequence.py` 验证时序状态。
4. 用 `tools/capture_nuscenes_calibration_inputs.py --max-segments 1 --max-target-frames 1` 做 Base 的短序列采集，确认 `prev_bev`、6 相机输入、CAN bus、显存和落盘文件；全量采集给新的 `--output` 路径。
5. 基准稳定后再运行现有 ONNX 导出脚本；记录 checkpoint、config、输入/输出 shape、ONNX SHA256 和数值对齐结果。ModelOpt 的 Tiny 实验代码位于第二个仓库；Base 的 ModelOpt 量化脚本和完整精度验证仍需另行实现。

`tools/run_golden_sample.py` 的默认配置与 checkpoint 指向 Tiny。运行 Base 时要显式传入 `--config projects/configs/bevformer/bevformer_base.py` 和 Base 的 `--checkpoint`；该工具的默认 NuScenes 路径也需与服务器数据位置匹配。全量 capture 的参数范例见 `docs/bevformer_ptq_calibration_data_workflow.md`。避免同时运行 capture 与其他 GPU 推理任务。

## 5. 外部 TensorRT 仓库的融合边界

[`DerryHub/BEVFormer_tensorrt`](https://github.com/DerryHub/BEVFormer_tensorrt) 提供多种自定义 TensorRT 算子、ONNX/engine 转换和评测脚本，含 RTX 3090 的 Base 指标。它可作为插件接口和评测方法的参考；先单独 clone 和运行其自带样例，再逐项对比当前项目的算子输入、精度、性能、TensorRT 版本和许可证。当前 `BEVFormer/tensorrt_plugins/ms_deformable_attention/` 已有 MSDeformableAttention 插件，但只覆盖 FP32/FP16。外部仓库的 INT8/half2 实现、其余算子和评测脚本尚未合入本项目。
