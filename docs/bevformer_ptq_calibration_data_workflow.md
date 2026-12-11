# BEVFormer PTQ 标定数据准备

本文记录当前 NuScenes 标定样本清单工具的用途、运行方法和后续数据准备流程。

## 当前工具

脚本：`tools/select_nuscenes_calibration_samples.py`

它读取 NuScenes `v1.0-trainval` 元数据，从官方 `train` split 中选择连续关键帧，并写出 JSON manifest。脚本只生成样本索引，不复制图片、不运行 BEVFormer，也不生成 `prev_bev` 或模型输入张量。

运行环境：`bevformer_export`（Python 3.8，包含 NuScenes devkit 和 `pytz`）。该环境没有安装 ModelOpt；筛选样本不需要 ModelOpt。

## 已生成的清单

```text
/media/eric/movedisk/data/nuSenes/calibration/train_day_night_500.json
```

当前清单包含 500 个目标关键帧，分布为白天 250、夜间 250，来自 50 个 scene segment，每段 10 个连续目标关键帧。此 50/50 是运行参数指定的平衡抽样，不代表 NuScenes train split 的自然昼夜比例。

## 运行命令

```bash
/data/conda_envs/bevformer_export/bin/python \
  /home/eric/workspace/bevformer/BEVFormer/tools/select_nuscenes_calibration_samples.py \
  --dataroot /media/eric/movedisk/data/nuSenes \
  --output /media/eric/movedisk/data/nuSenes/calibration/train_day_night_500.json
```

常用参数如下：

| 参数 | 默认值 | 作用 |
|---|---:|---|
| `--version` | `v1.0-trainval` | NuScenes 元数据目录版本 |
| `--num-samples` | `500` | 目标关键帧数量 |
| `--day-ratio` | `0.5` | 白天目标帧比例；夜间占剩余比例 |
| `--segment-length` | `10` | 每个 scene segment 连续选取的目标帧数 |
| `--day-start` | `8` | 当地时间白天起始小时，包含 08:00 |
| `--day-end` | `19` | 当地时间白天结束小时，不包含 19:00 |
| `--seed` | `20261210` | 随机种子，保证重复运行选择可复现 |

输出路径已存在时，脚本会拒绝覆盖；需要另选输出文件名，或在确认旧文件不再需要后手动移走。

## 昼夜分类口径

脚本根据 `log.location` 选择时区（Boston 使用 `America/New_York`，Singapore 使用 `Asia/Singapore`），再按当地时间划分：08:00（含）至 19:00（不含）为白天，其余为夜间。这是时间段近似标签，不是图像亮度或真实日照检测；黎明、黄昏、天气和隧道等情况可能与标签不一致。

如要让标定样本反映 train split 的自然分布，应先统计该时间口径下全部 train 关键帧的昼夜数量，再设置抽样比例。若目的是增加少数场景覆盖，可以有意过采样，但应把它记作平衡抽样。

## JSON 结构与时序含义

顶层主要字段：

- `dataset_version`、`split`、`dataroot`：数据集定位信息。
- `sampling`：随机种子、目标数量、连续片段长度、昼夜时段和 warmup 策略。
- `selected_counts`：目标帧数量统计。
- `segments`：逐 scene 的选择结果。

每个 segment 包含 scene token/name、地点/时区、`warmup_sample_tokens` 和 `target_samples`。

- `target_samples` 中每帧的 `sample_token` 是目标关键帧；`prev_sample_token` 指向 NuScenes 中紧邻的前一关键帧。
- `warmup_sample_tokens` 不是单独一帧，而是该目标片段开始之前、从 scene 开头起的全部关键帧。推理时应按时间顺序处理这些帧以建立时序状态；进入新 scene 时重置模型的 `prev_bev` 状态。
- 每个目标帧还记录 `timestamp_us` 和按地点时区转换的 `local_time`。

## 建议的后续流程

1. 检查 manifest 中的 token 能否在 NuScenes 元数据中找到，并核对首尾帧时间连续。
2. 先选一个 segment 做 FP32 PyTorch 顺序推理：从 warmup 帧开始逐帧推进状态，再处理 10 个目标帧；scene 切换时清空 temporal state。
3. 核实图像预处理、6 相机顺序、CAN bus、`lidar2img`、`prev_bev` 的时间对应和 tensor shape。
4. 单段检查通过后，扩展到 50 个 segment，并保存可供后续 ModelOpt PTQ 使用的校准数据/激活。
5. 用独立验证集评估量化精度；标定样本和精度评估样本应分开。

`tools/inference_only/capture_fp32_reference.py` 面向固定的 Golden sequence。下文的 `tools/capture_nuscenes_calibration_inputs.py` 已实现按本 manifest 逐 scene 推进和采集目标帧；全量 Base capture 尚未完成，ModelOpt PTQ 也尚未完成。

## 全量 temporal info 前置准备

仓库当前 `/data/bevformer/nuscenes/nuscenes_infos_temporal_train.pkl` 是 NuScenes mini 数据（323 条 sample info），不能匹配全量 train manifest。先从移动硬盘的全量 `v1.0-trainval` 和本机 `/data/bevformer/can_bus` 生成独立的 temporal info 文件，避免覆盖 mini 数据：

```bash
mkdir -p /data/bevformer/nuscenes_trainval
cd /home/eric/workspace/bevformer/BEVFormer
/data/conda_envs/bevformer_export/bin/python - <<'PY'
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd() / 'tools'))
from data_converter import nuscenes_converter

nuscenes_converter.create_nuscenes_infos(
    root_path='/media/eric/movedisk/data/nuSenes',
    out_path='/data/bevformer/nuscenes_trainval',
    can_bus_root_path='/data/bevformer',
    info_prefix='nuscenes',
    version='v1.0-trainval',
    max_sweeps=10,
)
PY
```

预期生成 `nuscenes_infos_temporal_train.pkl` 和 `nuscenes_infos_temporal_val.pkl`。Capture 使用 train 文件；它会检查 manifest 中所有 warmup/target token 都存在，因此若误传 mini pkl 会在推理前报错。

## FP32 顺序推理与输入保存

工具：`tools/capture_nuscenes_calibration_inputs.py`

工具会根据 manifest 对每个片段执行完整的 warmup 前缀和目标帧序列；切换片段时清空模型时序状态。只保存目标帧，不保存 warmup 帧。每个目标帧生成一个压缩 NPZ，包含：

- `images`：经过当前 BEVFormer 配置 test pipeline 的 `[1, 6, 3, H, W]` FP32 图像 tensor；相机顺序按配置核对。
- `prev_bev` 和 `use_prev_bev`：模型实际使用的历史 BEV 状态及有效标记。
- `can_bus`、`shift`、`lidar2img`：与当前 stateful ONNX 输入边界对应的运动和几何输入。
- `boxes_3d`、`scores_3d`、`labels_3d`：该目标帧的 FP32 检测结果。

旁边的 `capture_manifest.json` 记录 checkpoint SHA256、帧 token/时间、相机路径、图像 hash、tensor 形状与数值范围、推理耗时和 GPU 峰值显存。工具不保存网络的全部中间层激活；这样避免把 Base 模型的大量中间张量都落盘。

先跑一个片段检查数据通路：

```bash
cd /home/eric/workspace/bevformer/BEVFormer
/data/conda_envs/bevformer_export/bin/python \
  tools/capture_nuscenes_calibration_inputs.py \
  --manifest /media/eric/movedisk/data/nuSenes/calibration/train_day_night_500.json \
  --dataroot /media/eric/movedisk/data/nuSenes \
  --ann-file /data/bevformer/nuscenes_trainval/nuscenes_infos_temporal_train.pkl \
  --config projects/configs/bevformer/bevformer_base.py \
  --checkpoint /home/eric/Downloads/bevformer_r101_dcn_24ep.pth \
  --output /media/eric/movedisk/data/nuSenes/calibration/bevformer_base_capture_smoke \
  --max-segments 1 \
  --max-target-frames 1
```

确认输出 shape、检测结果、`prev_bev` 有效标记和显存后，去掉 `--max-segments 1` 并换一个新的 `--output` 目录运行全量。输出路径已存在时工具会拒绝覆盖。`--config` 和 `--checkpoint` 可一起改为 Tiny 的配置/权重；两者必须匹配。

Capture 要求 PyTorch CUDA 可用。Base 的 BEV 和输入分辨率比 Tiny 大，正式跑全量前先完成单片段 smoke run，并检查 GPU 显存和移动硬盘剩余空间。
