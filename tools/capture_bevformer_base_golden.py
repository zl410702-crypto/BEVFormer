#!/usr/bin/env python3
"""Capture a short, consecutive FP32 Base sequence on the inference host."""
import argparse
import json
import os
from pathlib import Path

from run_golden_sample import (
    import_plugin, pipeline_image_tensor, result_arrays, run_model_inference,
    validate_pipeline_item,
)
from run_golden_sequence import consecutive_indices


def main():
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel, collate
    from mmcv.runner import load_checkpoint
    from mmdet.apis import set_random_seed
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/bevformer/bevformer_base.py')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataroot', required=True)
    parser.add_argument('--ann-file', required=True)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--token', help='First sample token; defaults to the first scene start')
    parser.add_argument('--frames', type=int, default=3)
    parser.add_argument('--memory-fraction', type=float, default=0.35)
    args = parser.parse_args()
    if args.frames < 1 or not 0 < args.memory_fraction <= 1:
        parser.error('frames must be positive and memory-fraction must be in (0, 1]')
    if args.output.exists():
        raise FileExistsError('Refusing to overwrite ' + str(args.output))
    for path in (args.config, args.checkpoint, args.ann_file):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required on the inference host')
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.set_grad_enabled(False)
    set_random_seed(0, deterministic=True)
    cfg = Config.fromfile(args.config)
    import_plugin(cfg, args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.model.video_test_mode = True
    cfg.data.test.test_mode = True
    cfg.data.test.data_root = os.path.abspath(args.dataroot)
    cfg.data.test.ann_file = os.path.abspath(args.ann_file)
    dataset = build_dataset(cfg.data.test)
    if args.token:
        token = args.token
    else:
        starts = [i for i in dataset.data_infos if not i.get('prev')]
        if not starts:
            raise ValueError('No scene starts in annotation file')
        token = min(starts, key=lambda i: i['token'])['token']
    indices = consecutive_indices(dataset.data_infos, token, args.frames)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = checkpoint.get('meta', {}).get('CLASSES', dataset.CLASSES)
    del checkpoint
    model = MMDataParallel(model.cuda(), device_ids=[0]).eval()
    core = model.module
    core.prev_frame_info = dict(prev_bev=None, scene_token=None, prev_pos=0, prev_angle=0)
    args.output.mkdir(parents=True, exist_ok=False)
    current = {}

    def save_head(module, inputs, output):
        for key in ('bev_embed', 'all_cls_scores', 'all_bbox_preds'):
            value = output[key].detach().cpu().numpy()
            if not np.isfinite(value).all():
                raise ValueError('Nonfinite head output: ' + key)
            np.save(str(current['dir'] / (key + '.npy')), value, allow_pickle=False)

    handle = core.pts_bbox_head.register_forward_hook(save_head)
    records = []
    try:
        for frame, index in enumerate(indices):
            info = dataset.data_infos[index]
            data = dataset[index]
            _, meta = validate_pipeline_item(data, info, info['token'])
            frame_dir = args.output / 'frame_{:03d}'.format(frame)
            frame_dir.mkdir()
            current['dir'] = frame_dir
            np.save(str(frame_dir / 'images.npy'),
                    pipeline_image_tensor(data).detach().cpu().numpy(), allow_pickle=False)
            np.save(str(frame_dir / 'can_bus_absolute.npy'),
                    np.asarray(meta['can_bus']), allow_pickle=False)
            np.save(str(frame_dir / 'lidar2img.npy'),
                    np.asarray(meta['lidar2img']), allow_pickle=False)
            prev = core.prev_frame_info['prev_bev']
            if prev is not None:
                np.save(str(frame_dir / 'prev_bev_stored.npy'),
                        prev.detach().cpu().numpy(), allow_pickle=False)
            result = run_model_inference(model, collate([data], samples_per_gpu=1))
            boxes, scores, labels = result_arrays(result)
            if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
                raise ValueError('Nonfinite detection output')
            np.savez(str(frame_dir / 'detections.npz'),
                     boxes_3d=boxes, scores_3d=scores, labels_3d=labels)
            records.append(dict(token=info['token'], scene=info['scene_token'],
                                timestamp=int(info['timestamp']),
                                prev_bev_present=prev is not None, detections=len(scores)))
            print('Saved frame', frame, info['token'], flush=True)
    finally:
        handle.remove()
    (args.output / 'sequence.json').write_text(json.dumps(
        dict(config=args.config, checkpoint=args.checkpoint, dtype='float32',
             tf32=False, frames=records), indent=2) + '\n')
    print('Golden sequence:', args.output, flush=True)


if __name__ == '__main__':
    main()
