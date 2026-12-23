#!/usr/bin/env python3
"""Compare dense and reference compact SCA on the same Base layer inputs."""
import argparse
import ctypes
import json
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from mmcv import Config
from mmcv.runner import load_checkpoint
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

from deployment.bevformer_stateful_onnx_wrapper import (
    BEVFormerStatefulONNXWrapper, static_spatial_cross_attention_forward,
)
from deployment.sca_query_compaction import shared_projection_sca
from export_bevformer_stateful_onnx import prepare_runtime_meta, tensor_inputs
from run_golden_sample import find_sample_index, import_plugin, validate_pipeline_item


def load_cuda_sampler(path):
    library = ctypes.CDLL(str(path.resolve()))
    launch = library.launchBaseSharedSCA
    launch.argtypes = [ctypes.c_void_p] * 10 + [ctypes.c_int] * 8
    launch.restype = ctypes.c_int

    def sample(value, refs, mask, offsets, weights, shapes, starts):
        cameras, spatial, heads, channels = value.shape
        queries, _, levels, points = weights.shape
        packed = torch.empty((queries, cameras + 1), device=value.device, dtype=torch.int)
        output = value.new_empty((queries, heads * channels))
        tensors = [x.contiguous() for x in
                   (value, refs, mask.int(), offsets, weights, shapes.int(), starts.int())]
        status = launch(torch.cuda.current_stream().cuda_stream,
                        *(x.data_ptr() for x in (*tensors, packed, output)),
                        cameras, queries, spatial, heads, channels,
                        levels, points, refs.shape[-2])
        if status:
            raise RuntimeError('Shared SCA CUDA launch failed')
        return output

    return sample


class CapturedSCA(Exception):
    pass


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('checkpoint', 'dataroot', 'ann-file', 'golden'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--shared-projection', action='store_true')
    parser.add_argument('--cuda-library', type=Path)
    parser.add_argument('--block-size', type=int, default=1024)
    args = parser.parse_args()
    if args.block_size <= 0:
        parser.error('--block-size must be positive')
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
    idx = find_sample_index(dataset.data_infos, token)
    info = dataset.data_infos[idx]
    if info['prev'] != frames[0]['token']:
        raise ValueError('Expected consecutive Golden samples')
    _, meta = validate_pipeline_item(dataset[idx], info, token)
    meta = prepare_runtime_meta(meta, np.load(frame / 'can_bus_absolute.npy'),
                                np.load(args.golden / 'frame_000/can_bus_absolute.npy'))
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, str(args.checkpoint), map_location='cpu')
    wrapper = BEVFormerStatefulONNXWrapper(model, meta).cuda()
    wrapper.eval()
    attention = model.pts_bbox_head.transformer.encoder.layers[0].attentions[1]
    compact = attention.forward
    captured = {}

    def capture(module, *args, **kwargs):
        captured['args'], captured['kwargs'] = args, kwargs
        raise CapturedSCA

    inputs = (torch.from_numpy(np.load(frame / 'images.npy')).unsqueeze(0).cuda(),
              torch.from_numpy(np.load(frame / 'prev_bev_stored.npy')).cuda(),
              *tensor_inputs(meta, model), torch.ones(1, device='cuda'))
    try:
        with patch('deployment.bevformer_stateful_onnx_wrapper.static_spatial_cross_attention_forward', capture):
            wrapper(*inputs)
    except CapturedSCA:
        pass
    if not captured:
        raise RuntimeError('No SCA inputs captured')
    call_args, kwargs = captured['args'], captured['kwargs']
    paths = {
        'static': lambda: static_spatial_cross_attention_forward(attention, *call_args, **kwargs),
        'compact': lambda: compact(*call_args, **kwargs),
    }
    if args.shared_projection or args.cuda_library:
        def shared(cuda_sampler=None):
            return shared_projection_sca(
                attention, call_args[0] if call_args else kwargs['query'],
                call_args[2] if len(call_args) > 2 else kwargs['value'],
                kwargs['reference_points_cam'],
                kwargs['bev_mask'], kwargs['spatial_shapes'], kwargs['level_start_index'],
                block_size=args.block_size, query_pos=kwargs.get('query_pos'),
                residual=call_args[3] if len(call_args) > 3 else kwargs.get('residual'),
                cuda_sampler=cuda_sampler)
        if args.shared_projection:
            paths['shared'] = shared
        if args.cuda_library:
            sampler = load_cuda_sampler(args.cuda_library)
            paths['shared_cuda'] = lambda: shared(sampler)

    reference = paths['static']()
    metrics = {}
    for name, fn in paths.items():
        if name == 'static':
            continue
        delta = fn() - reference
        errors = dict(relative_l2=(delta.norm() / reference.norm()).item(),
                      max_abs=delta.abs().max().item())
        if not torch.isfinite(delta).all() or errors['relative_l2'] > 1e-3:
            raise RuntimeError(f'{name} SCA output differs: {errors}')
        metrics[name] = errors
    del reference, delta
    times = {name: [] for name in paths}
    for _ in range(12):
        for name, fn in paths.items():
            torch.cuda.synchronize()
            started = time.perf_counter()
            fn()
            torch.cuda.synchronize()
            times[name].append((time.perf_counter() - started) * 1000)
    report = dict(token=token, layer=0, dtype='float32',
                  visible_counts=kwargs['bev_mask'].any(dim=-1).sum(dim=2).flatten().tolist(),
                  errors=metrics,
                  median_ms={name: statistics.median(values[2:])
                             for name, values in times.items()},
                  peak_allocated_mib=torch.cuda.max_memory_allocated() / 1024**2)
    print(json.dumps(report, indent=2, allow_nan=False), flush=True)


if __name__ == '__main__':
    main()
