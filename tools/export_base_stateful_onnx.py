#!/usr/bin/env python3
"""Export a Base stateful ONNX candidate from the validated FP32 model."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

from apply_base_backbone_qdq import insert_qdq
from deployment.bevformer_onnx_wrapper import deployment_export_overrides
from deployment.bevformer_stateful_onnx_wrapper import BEVFormerStatefulONNXWrapper
from export_bevformer_stateful_onnx import prepare_runtime_meta, tensor_inputs
from run_golden_sample import find_sample_index, import_plugin, validate_pipeline_item


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'dataroot', 'ann-file', 'golden', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--scales', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(0.35)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    config = 'projects/configs/bevformer/bevformer_base.py'
    cfg = Config.fromfile(config)
    import_plugin(cfg, config)
    cfg.model.pretrained = None
    cfg.data.test.test_mode = True
    cfg.data.test.data_root = str(args.dataroot.resolve())
    cfg.data.test.ann_file = str(args.ann_file.resolve())
    dataset = build_dataset(cfg.data.test)
    frame = args.golden / 'frame_001'
    frames = json.loads((args.golden / 'sequence.json').read_text())['frames']
    token = frames[1]['token']
    index = find_sample_index(dataset.data_infos, token)
    info = dataset.data_infos[index]
    if info['prev'] != frames[0]['token']:
        raise ValueError('Expected consecutive Golden samples')
    _, meta = validate_pipeline_item(dataset[index], info, token)
    meta = prepare_runtime_meta(meta, np.load(frame / 'can_bus_absolute.npy'),
                                np.load(args.golden / 'frame_000/can_bus_absolute.npy'))
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, str(args.checkpoint), map_location='cpu')
    wrapper = BEVFormerStatefulONNXWrapper(model, meta).cuda()
    wrapper.eval()
    inputs = (torch.from_numpy(np.load(frame / 'images.npy')).unsqueeze(0).cuda(),
              torch.from_numpy(np.load(frame / 'prev_bev_stored.npy')).cuda(),
              *tensor_inputs(meta, model), torch.ones(1, device='cuda'))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    trace = args.output.with_suffix('.trace.onnx')
    if trace.exists():
        raise FileExistsError(trace)
    with torch.no_grad(), deployment_export_overrides():
        torch.onnx.export(
            wrapper, inputs, str(trace), opset_version=13, do_constant_folding=False,
            # PyTorch 1.9 runs Conv-BN fusion in EVAL mode even when constant folding is off.
            training=torch.onnx.TrainingMode.PRESERVE,
            input_names=['images', 'prev_bev', 'can_bus', 'shift', 'lidar2img', 'use_prev_bev'],
            output_names=['all_cls_scores', 'all_bbox_preds', 'bev_embed'])
    deployment = onnx.load(trace)
    dcn = [node for node in deployment.graph.node
           if (node.domain, node.op_type) == ('mmcv', 'MMCVModulatedDeformConv2d')]
    if len(dcn) != 26:
        raise ValueError(f'Expected 26 DCNv2 nodes, found {len(dcn)}')
    # MMCV emits the same four tensors and attribute schema as the plugin.
    for node in dcn:
        node.op_type = 'ModulatedDeformableConv2dTRT'
    if args.scales:
        insert_qdq(deployment, json.loads(args.scales.read_text()))
    onnx.checker.check_model(deployment)
    onnx.save(deployment, args.output)
    trace.unlink()
    print(f'Wrote {args.output} with {len(dcn)} DCNv2 nodes')


if __name__ == '__main__':
    main()
