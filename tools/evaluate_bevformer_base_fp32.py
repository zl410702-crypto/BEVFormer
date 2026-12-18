#!/usr/bin/env python3
"""Evaluate Base FP32 on nuScenes val, resuming at scene boundaries."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmcv.runner import load_checkpoint
from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.nuscenes_dataset import (
    NuScenesDataset, lidar_nusc_box_to_global, output_to_nusc_box,
)
from mmdet3d.models import build_model

from run_golden_sample import import_plugin, run_model_inference


def atomic_json(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        json.dump(data, stream, separators=(',', ':'), allow_nan=False)
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def format_prediction(dataset, info, result):
    boxes = lidar_nusc_box_to_global(
        info, output_to_nusc_box(result['pts_bbox']), dataset.CLASSES,
        dataset.eval_detection_configs, dataset.eval_version)
    predictions = []
    for box in boxes:
        name = dataset.CLASSES[box.label]
        moving = np.hypot(*box.velocity[:2]) > 0.2
        if moving and name in ('car', 'construction_vehicle', 'bus', 'truck', 'trailer'):
            attr = 'vehicle.moving'
        elif moving and name in ('bicycle', 'motorcycle'):
            attr = 'cycle.with_rider'
        elif not moving and name == 'pedestrian':
            attr = 'pedestrian.standing'
        elif not moving and name == 'bus':
            attr = 'vehicle.stopped'
        else:
            attr = NuScenesDataset.DefaultAttribute[name]
        predictions.append(dict(
            sample_token=info['token'], translation=box.center.tolist(),
            size=box.wlh.tolist(), rotation=box.orientation.elements.tolist(),
            velocity=box.velocity[:2].tolist(), detection_name=name,
            detection_score=float(box.score), attribute_name=attr))
    return predictions


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='projects/configs/bevformer/bevformer_base.py')
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--dataroot', required=True)
    parser.add_argument('--ann-file', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('infer', 'evaluate', 'all'), default='all')
    parser.add_argument('--max-scenes', type=int, default=0,
                        help='Limit inference for a smoke test; zero means all')
    parser.add_argument('--memory-fraction', type=float, default=0.35)
    args = parser.parse_args()
    if args.max_scenes < 0 or not 0 < args.memory_fraction <= 1:
        parser.error('Invalid scene limit or memory fraction')
    if args.max_scenes and args.phase != 'infer':
        parser.error('--max-scenes requires --phase infer')
    for path in (args.config, args.checkpoint, args.ann_file):
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    set_random_seed(0, deterministic=True)
    if args.phase != 'evaluate':
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA required for inference')
        torch.cuda.set_per_process_memory_fraction(args.memory_fraction, 0)
    cfg = Config.fromfile(args.config)
    import_plugin(cfg, args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.model.video_test_mode = True
    cfg.data.test.test_mode = True
    cfg.data.test.data_root = os.path.abspath(args.dataroot)
    cfg.data.test.ann_file = os.path.abspath(args.ann_file)
    dataset = build_dataset(cfg.data.test)
    groups = {}
    for index, info in enumerate(dataset.data_infos):
        groups.setdefault(info['scene_token'], []).append(index)
    if len(dataset) != 6019 or len(groups) != 150:
        raise ValueError('Expected full official val: 6019 samples, 150 scenes')
    for indices in groups.values():
        indices.sort(key=lambda i: dataset.data_infos[i]['timestamp'])
        prev = ''
        for index in indices:
            info = dataset.data_infos[index]
            if info.get('prev', '') != prev:
                raise ValueError('Broken scene chain at ' + info['token'])
            prev = info['token']
    args.output.mkdir(parents=True, exist_ok=True)
    scenes = args.output / 'scenes'
    scenes.mkdir(exist_ok=True)
    identity = dict(checkpoint_sha256=sha256(args.checkpoint),
                    config_sha256=sha256(args.config), ann_sha256=sha256(args.ann_file),
                    dataroot=os.path.abspath(args.dataroot), tf32=False)
    manifest = args.output / 'run.json'
    if manifest.exists():
        if json.loads(manifest.read_text()) != identity:
            raise ValueError('Inputs changed; use a new output directory')
    elif any(scenes.glob('*.json')):
        raise ValueError('Scene results exist without a run manifest')
    else:
        atomic_json(manifest, identity)
    ordered = sorted(groups.items())
    if args.phase in ('infer', 'all'):
        model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
        checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
        model.CLASSES = checkpoint.get('meta', {}).get('CLASSES', dataset.CLASSES)
        del checkpoint
        model = MMDataParallel(model.cuda(), device_ids=[0]).eval()
        for number, (scene, indices) in enumerate(ordered, 1):
            if args.max_scenes and number > args.max_scenes:
                break
            path = scenes / (scene + '.json')
            if path.exists():
                continue
            model.module.prev_frame_info = dict(
                prev_bev=None, scene_token=None, prev_pos=0, prev_angle=0)
            predictions = {}
            for index in indices:
                info = dataset.data_infos[index]
                result = run_model_inference(model, collate([dataset[index]], samples_per_gpu=1))
                predictions[info['token']] = format_prediction(dataset, info, result)
            atomic_json(path, predictions)
            print('Scene {}/{} {} samples={}'.format(number, len(groups), scene, len(indices)),
                  flush=True)
    if args.phase in ('evaluate', 'all'):
        submission = args.output / 'results_nusc.json'
        tmp = submission.with_suffix('.json.tmp')
        with tmp.open('w') as stream:
            stream.write('{"meta":' + json.dumps(dataset.modality) + ',"results":{')
            first = True
            for scene, indices in ordered:
                predictions = json.loads((scenes / (scene + '.json')).read_text())
                if set(predictions) != {dataset.data_infos[i]['token'] for i in indices}:
                    raise ValueError('Scene coverage mismatch: ' + scene)
                for token, boxes in predictions.items():
                    if not first:
                        stream.write(',')
                    first = False
                    stream.write(json.dumps(token) + ':' + json.dumps(boxes, allow_nan=False))
            stream.write('}}')
        tmp.replace(submission)
        summary = args.output / 'metrics_summary.json'
        if not summary.exists():
            dataset._evaluate_single(str(submission.resolve()))
        metrics = json.loads(summary.read_text())
        print('Full val mAP={} NDS={}'.format(metrics['mean_ap'], metrics['nd_score']), flush=True)


if __name__ == '__main__':
    main()
