#!/usr/bin/env python3
"""Run manifest-selected NuScenes clips through BEVFormer and save PTQ inputs.

This captures target-frame model inputs after running each scene's warmup prefix
in temporal order. The NuScenes temporal-info pickle must cover the same
trainval dataset as the manifest.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import mmcv
import numpy as np
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel, collate
from mmcv.runner import load_checkpoint
from mmdet.apis import set_random_seed
from mmdet3d.datasets import build_dataset
from mmdet3d.models import build_model

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'tools'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

from run_golden_sample import (  # noqa: E402
    import_plugin,
    pipeline_image_tensor,
    result_arrays,
    run_model_inference,
    validate_pipeline_item,
)

CAMERA_ORDER = [
    'CAM_FRONT', 'CAM_FRONT_RIGHT', 'CAM_FRONT_LEFT',
    'CAM_BACK', 'CAM_BACK_LEFT', 'CAM_BACK_RIGHT',
]
DEFAULT_MANIFEST = (
    '/media/eric/movedisk/data/nuSenes/calibration/train_day_night_500.json'
)
DEFAULT_DATA_ROOT = '/media/eric/movedisk/data/nuSenes'
DEFAULT_CONFIG = 'projects/configs/bevformer/bevformer_base.py'
DEFAULT_CHECKPOINT = str(ROOT / 'bevformer_r101_dcn_24ep.pth')


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default=DEFAULT_MANIFEST)
    parser.add_argument('--dataroot', default=DEFAULT_DATA_ROOT)
    parser.add_argument('--ann-file', required=True,
                        help='Full trainval nuscenes_infos_temporal_train.pkl')
    parser.add_argument('--config', default=DEFAULT_CONFIG)
    parser.add_argument('--checkpoint', default=DEFAULT_CHECKPOINT)
    parser.add_argument('--output', required=True,
                        help='New output directory; existing paths are refused')
    parser.add_argument('--max-segments', type=int, default=0,
                        help='Capture only the first N segments (0 means all)')
    parser.add_argument('--max-target-frames', type=int, default=0,
                        help='Per segment target-frame cap (0 means all)')
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def sha256_file(path):
    digest = hashlib.sha256()
    with open(str(path), 'rb') as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def build_capture_context(args):
    for label, path in (('manifest', args.manifest), ('config', args.config),
                        ('checkpoint', args.checkpoint), ('ann-file', args.ann_file)):
        if not os.path.isfile(path):
            raise FileNotFoundError('{} not found: {}'.format(label, path))
    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required for BEVFormer FP32 capture')

    with open(args.manifest, 'r') as stream:
        manifest = json.load(stream)
    if manifest.get('split') != 'train':
        raise ValueError('Expected a train-split calibration manifest')

    cfg = Config.fromfile(args.config)
    import_plugin(cfg, args.config)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.model.video_test_mode = True
    cfg.data.test.test_mode = True
    cfg.data.test.data_root = args.dataroot
    cfg.data.test.ann_file = args.ann_file

    set_random_seed(args.seed, deterministic=True)
    torch.set_grad_enabled(False)
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    dataset = build_dataset(cfg.data.test)
    indices_by_token = {}
    for index, info in enumerate(dataset.data_infos):
        token = info.get('token')
        if token in indices_by_token:
            raise ValueError('Duplicate sample token in ann-file: {}'.format(token))
        indices_by_token[token] = index

    missing_tokens = []
    for segment in manifest.get('segments', []):
        for token in segment.get('warmup_sample_tokens', []):
            if token not in indices_by_token:
                missing_tokens.append(token)
        for sample in segment.get('target_samples', []):
            if sample['sample_token'] not in indices_by_token:
                missing_tokens.append(sample['sample_token'])
    if missing_tokens:
        raise ValueError(
            'Temporal ann-file is missing {} manifest tokens (first: {}). '
            'Generate trainval temporal infos from the full NuScenes dataset; '
            'the existing mini ann-file cannot be used.'.format(
                len(missing_tokens), missing_tokens[0]))

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = checkpoint.get('meta', {}).get('CLASSES', dataset.CLASSES)
    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.eval()

    return cfg, manifest, dataset, indices_by_token, model


def verify_segment(segment, infos):
    tokens = list(segment.get('warmup_sample_tokens', []))
    targets = segment.get('target_samples', [])
    target_tokens = [sample['sample_token'] for sample in targets]
    if not target_tokens:
        raise ValueError('Segment {} has no target samples'.format(
            segment.get('scene_name')))
    sequence = tokens + target_tokens
    if not sequence:
        raise ValueError('Empty sample sequence')

    scene_token = segment['scene_token']
    for index, token in enumerate(sequence):
        info = infos[token]
        if info.get('scene_token') != scene_token:
            raise ValueError('Sample {} belongs to a different scene'.format(token))
        expected_prev = '' if index == 0 else sequence[index - 1]
        if info.get('prev', '') != expected_prev:
            raise ValueError(
                'Broken temporal chain at {}: expected prev={}, found {}'.format(
                    token, expected_prev, info.get('prev', '')))
    if targets[0].get('prev_sample_token', '') != (tokens[-1] if tokens else ''):
        raise ValueError('Manifest warmup does not end at first target previous frame')
    for index, target in enumerate(targets):
        expected_prev = tokens[-1] if index == 0 and tokens else (
            '' if index == 0 else target_tokens[index - 1])
        if target.get('prev_sample_token', '') != expected_prev:
            raise ValueError('Manifest target prev token mismatch at {}'.format(
                target['sample_token']))
    return tokens, targets


def compute_shift(can_bus, model):
    """Match PerceptionTransformer's host-side shift calculation."""
    head = model.pts_bbox_head
    transformer = head.transformer
    delta_x = float(can_bus[0])
    delta_y = float(can_bus[1])
    ego_angle = float(can_bus[-2] / np.pi * 180.0)
    translation_length = np.sqrt(delta_x ** 2 + delta_y ** 2)
    translation_angle = np.arctan2(delta_y, delta_x) / np.pi * 180.0
    bev_angle = ego_angle - translation_angle
    grid_y = head.real_h / head.bev_h
    grid_x = head.real_w / head.bev_w
    shift_y = translation_length * np.cos(bev_angle / 180.0 * np.pi) / grid_y / head.bev_h
    shift_x = translation_length * np.sin(bev_angle / 180.0 * np.pi) / grid_x / head.bev_w
    return np.asarray([[shift_x * transformer.use_shift,
                        shift_y * transformer.use_shift]], dtype=np.float32)


def runtime_can_bus(absolute_can_bus, model_core):
    result = np.asarray(absolute_can_bus, dtype=np.float64).copy()
    state = model_core.prev_frame_info
    if state['prev_bev'] is None:
        result[:3] = 0.0
        result[-1] = 0.0
    else:
        result[:3] -= np.asarray(state['prev_pos'], dtype=np.float64)
        result[-1] -= float(state['prev_angle'])
    return result.astype(np.float32)


def reset_temporal_state(model_core):
    model_core.prev_frame_info = {
        'prev_bev': None,
        'scene_token': None,
        'prev_pos': 0,
        'prev_angle': 0,
    }


def tensor_stats(array):
    finite = array[np.isfinite(array)] if array.dtype.kind == 'f' else array
    if not finite.size:
        return {'shape': list(array.shape), 'dtype': str(array.dtype),
                'min': None, 'max': None, 'mean': None, 'nan_count': int(np.isnan(array).sum()),
                'inf_count': int(np.isinf(array).sum())}
    numeric = finite.astype(np.float64, copy=False)
    return {
        'shape': list(array.shape), 'dtype': str(array.dtype),
        'min': float(numeric.min()), 'max': float(numeric.max()),
        'mean': float(numeric.mean()),
        'nan_count': int(np.isnan(array).sum()) if array.dtype.kind == 'f' else 0,
        'inf_count': int(np.isinf(array).sum()) if array.dtype.kind == 'f' else 0,
    }


def main():
    args = parse_args()
    if args.max_segments < 0 or args.max_target_frames < 0:
        raise ValueError('Frame limits must be non-negative')
    cfg, manifest, dataset, indices_by_token, parallel_model = build_capture_context(args)
    output_root = Path(args.output)
    output_root.parent.mkdir(parents=True, exist_ok=True)
    output_root.mkdir(exist_ok=False)
    model = parallel_model.module
    info_by_token = {info['token']: info for info in dataset.data_infos}
    segments = manifest['segments']
    if args.max_segments:
        segments = segments[:args.max_segments]

    capture_summary = {
        'dataset_version': manifest.get('dataset_version'),
        'split': manifest.get('split'),
        'source_manifest': str(Path(args.manifest).resolve()),
        'dataroot': str(Path(args.dataroot).resolve()),
        'ann_file': str(Path(args.ann_file).resolve()),
        'config': str(Path(args.config).resolve()),
        'checkpoint': str(Path(args.checkpoint).resolve()),
        'checkpoint_sha256': sha256_file(args.checkpoint),
        'torch': torch.__version__,
        'cuda_runtime': torch.version.cuda,
        'gpu': torch.cuda.get_device_name(0),
        'precision': 'float32',
        'tf32': False,
        'input_format': {
            'images': '[1, 6, 3, H, W] float32 after configured test pipeline',
            'prev_bev': '[bev_h*bev_w, 1, embed_dims] float32 before temporal alignment',
            'can_bus': '[1, 18] float32, official forward_test delta semantics',
            'shift': '[1, 2] float32, [shift_x, shift_y]',
            'lidar2img': '[1, 6, 4, 4] float32',
            'use_prev_bev': '[1] bool',
        },
        'segments': [],
    }
    total_targets = 0
    total_inference_seconds = 0.0
    torch.cuda.reset_peak_memory_stats(0)

    for segment_index, segment in enumerate(segments):
        warmup_tokens, targets = verify_segment(segment, info_by_token)
        if args.max_target_frames:
            targets = targets[:args.max_target_frames]
        sequence_tokens = warmup_tokens + [item['sample_token'] for item in targets]
        target_by_token = {item['sample_token']: item for item in targets}
        segment_name = segment.get('scene_name', 'segment_{:03d}'.format(segment_index))
        segment_dir = output_root / '{:03d}_{}'.format(segment_index, segment_name)
        segment_dir.mkdir(parents=True, exist_ok=False)
        reset_temporal_state(model)
        segment_record = {
            'scene_name': segment_name,
            'scene_token': segment['scene_token'],
            'lighting': segment.get('lighting'),
            'location': segment.get('location'),
            'warmup_count': len(warmup_tokens),
            'target_count': len(targets),
            'frames': [],
        }

        print('[{}/{}] scene={} lighting={} warmup={} targets={}'.format(
            segment_index + 1, len(segments), segment_name,
            segment.get('lighting'), len(warmup_tokens), len(targets)), flush=True)

        for sequence_index, token in enumerate(sequence_tokens):
            data_index = indices_by_token[token]
            info = dataset.data_infos[data_index]
            data = dataset[data_index]
            camera_names, metadata = validate_pipeline_item(data, info, token)
            ordered_cameras = list(info.get('cams', {}).keys())
            if ordered_cameras != CAMERA_ORDER:
                raise ValueError('Camera order mismatch for {}: {}'.format(
                    token, ordered_cameras))
            images = pipeline_image_tensor(data).detach().cpu().contiguous().numpy()
            if images.ndim != 4 or images.shape[0] != 6:
                raise ValueError('Expected image tensor [6,3,H,W], got {}'.format(
                    images.shape))
            if not np.isfinite(images).all():
                raise ValueError('Non-finite image input at {}'.format(token))

            is_target = token in target_by_token
            if is_target:
                previous_bev = model.prev_frame_info['prev_bev']
                use_prev_bev = previous_bev is not None
                if use_prev_bev:
                    previous_bev_array = previous_bev.detach().cpu().contiguous().numpy()
                else:
                    bev_h = int(cfg.model.pts_bbox_head.bev_h)
                    bev_w = int(cfg.model.pts_bbox_head.bev_w)
                    channels = int(cfg.model.pts_bbox_head.in_channels)
                    previous_bev_array = np.zeros(
                        (bev_h * bev_w, 1, channels), dtype=np.float32)
                absolute_can_bus = np.asarray(metadata['can_bus'], dtype=np.float64).copy()
                can_bus = runtime_can_bus(absolute_can_bus, model)
                shift = compute_shift(can_bus, model)
                lidar2img = np.asarray(metadata['lidar2img'], dtype=np.float32)[None]
                if lidar2img.shape != (1, 6, 4, 4):
                    raise ValueError('Expected lidar2img [1,6,4,4], got {}'.format(
                        lidar2img.shape))
                image_hash = hashlib.sha256(images.tobytes()).hexdigest()
                input_path = segment_dir / 'frame_{:03d}_{}.npz'.format(
                    len(segment_record['frames']), token[:8])
            else:
                input_path = None

            batch = collate([data], samples_per_gpu=1)
            torch.cuda.synchronize()
            start_time = time.perf_counter()
            result = run_model_inference(parallel_model, batch)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start_time

            if is_target:
                boxes, scores, labels = result_arrays(result)
                np.savez_compressed(
                    str(input_path),
                    images=images[None].astype(np.float32, copy=False),
                    prev_bev=previous_bev_array.astype(np.float32, copy=False),
                    can_bus=can_bus[None],
                    shift=shift,
                    lidar2img=lidar2img,
                    use_prev_bev=np.asarray([use_prev_bev], dtype=np.bool_),
                    boxes_3d=boxes.astype(np.float32, copy=False),
                    scores_3d=scores.astype(np.float32, copy=False),
                    labels_3d=labels.astype(np.int64, copy=False),
                )
                frame_record = {
                    'sample_token': token,
                    'prev_sample_token': info.get('prev', ''),
                    'timestamp_us': int(info['timestamp']),
                    'local_time': target_by_token[token].get('local_time'),
                    'camera_order': ordered_cameras,
                    'image_paths': [info['cams'][name]['data_path'] for name in CAMERA_ORDER],
                    'image_sha256': image_hash,
                    'input_file': str(input_path.relative_to(output_root)),
                    'inputs': {
                        'images': tensor_stats(images),
                        'prev_bev': tensor_stats(previous_bev_array),
                        'can_bus': tensor_stats(can_bus),
                        'shift': tensor_stats(shift),
                        'lidar2img': tensor_stats(lidar2img),
                        'use_prev_bev': bool(use_prev_bev),
                    },
                    'detection_count': int(len(scores)),
                    'inference_seconds': elapsed,
                }
                segment_record['frames'].append(frame_record)
                total_targets += 1
                total_inference_seconds += elapsed
                print('  target {} prev_bev={} image_shape={} detections={} time={:.3f}s saved={}'.format(
                    token, use_prev_bev, list(images.shape), len(scores), elapsed,
                    input_path), flush=True)

            del batch, data, result

        capture_summary['segments'].append(segment_record)
        summary_path = output_root / 'capture_manifest.json'
        with summary_path.open('w') as stream:
            json.dump(capture_summary, stream, indent=2)
            stream.write('\n')

    capture_summary['summary'] = {
        'segments_captured': len(capture_summary['segments']),
        'target_frames_captured': total_targets,
        'target_inference_seconds': total_inference_seconds,
        'mean_target_inference_seconds': (
            total_inference_seconds / total_targets if total_targets else None),
        'peak_gpu_memory_bytes': int(torch.cuda.max_memory_allocated(0)),
    }
    with (output_root / 'capture_manifest.json').open('w') as stream:
        json.dump(capture_summary, stream, indent=2)
        stream.write('\n')
    print('Capture complete: {} targets, {:.1f}s target inference, output={}'.format(
        total_targets, total_inference_seconds, output_root), flush=True)


if __name__ == '__main__':
    main()
