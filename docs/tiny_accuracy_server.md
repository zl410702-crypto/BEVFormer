# Tiny 服务器精度评测

在 BEVFormer 根目录运行

```bash
bash tools/run_tiny_accuracy.sh
```

按顺序评测 V1 INT8、V2 INT8、旧插件 INT8、旧插件 FP32。使用完整
nuScenes 官方 val，150 个场景、6019 个 sample。每个场景按时间顺序推理并
传递 prev BEV。中断后重新运行会跳过已保存的场景。

默认读取 `data/val_prepared_retry/dataset` 和
`data/infos_val/nuscenes_infos_temporal_val.pkl`，使用
`engines/rtx3090` 下的四个 Engine。运行时依赖服务器已有的
TensorRT 8 SDK、CUDA 11.2、g++ 和 bevformer_export Python 环境。
可通过 `PYTHON`、`TRT_ROOT`、`CUDA_ROOT` 覆盖环境路径。

输出位于 `evaluation/tiny_accuracy`，各版本目录中保存场景结果、日志、
metrics_summary.json 和 evaluation.json。全部完成后生成 summary.md 和
summary.json。可用 `OUTPUT_ROOT` 指定新的输出目录。输入指纹变化时需使用新目录。

资源保护默认在总显存超过 20000 MiB、GPU 温度达到 84°C 或可用内存低于
3 GiB 时停止。共享 GPU 上可通过 `MAX_GPU_MEMORY_MIB` 调整显存阈值。
评测会占用 GPU，请先检查其他任务。不要停止他人的进程。
