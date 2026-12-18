#!/usr/bin/env python3
"""Run a stateful TensorRT engine and evaluate the complete nuScenes val split."""
import argparse
import ctypes
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import threading
import time

import numpy as np
import torch
from mmcv import Config
from mmdet3d.datasets import build_dataset
from mmdet3d.datasets.nuscenes_dataset import (
    NuScenesDataset, lidar_nusc_box_to_global, output_to_nusc_box)
from mmdet3d.core.bbox import LiDARInstance3DBoxes

from run_golden_sample import import_plugin, pipeline_image_tensor, validate_pipeline_item
from projects.mmdet3d_plugin.core.bbox.coders.nms_free_coder import NMSFreeCoder


def resource_guard(max_gpu_memory_mib=6000):
    """Stop before exhausting RAM or overheating. Completed scenes are resumable."""
    while True:
        try:
            values = subprocess.check_output([
                'nvidia-smi', '--query-gpu=memory.used,temperature.gpu',
                '--format=csv,noheader,nounits'], text=True, timeout=10)
            gpu, temp = map(int, values.strip().split(','))
            available = next(int(line.split()[1]) * 1024
                             for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))
            if gpu > max_gpu_memory_mib or temp >= 84 or available < 3 * 1024**3:
                print('Resource guard stopped evaluation', gpu, temp, available, flush=True)
                os._exit(3)
        except Exception as exc:
            print('Resource monitoring failed:', exc, flush=True)
            os._exit(3)
        time.sleep(2)


class Runtime:
    def __init__(self, library, engine, plugin):
        self.lib = ctypes.CDLL(str(library))
        self.lib.bev_eval_create.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
        self.lib.bev_eval_create.restype = ctypes.c_void_p
        self.lib.bev_eval_error.restype = ctypes.c_char_p
        self.lib.bev_eval_run.argtypes = [
            ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p)]
        self.lib.bev_eval_destroy.argtypes = [ctypes.c_void_p]
        self.handle = self.lib.bev_eval_create(os.fsencode(engine), os.fsencode(plugin))
        if not self.handle:
            raise RuntimeError(self.lib.bev_eval_error().decode())

    def run(self, arrays):
        shapes = [(6, 1, 900, 10), (6, 1, 900, 10), (2500, 1, 256)]
        outputs = [np.empty(shape, np.float32) for shape in shapes]
        arrays = [np.ascontiguousarray(a, dtype=np.float32) for a in arrays]
        expected = [(1, 6, 3, 480, 800), (2500, 1, 256), (1, 18),
                    (1, 2), (1, 6, 4, 4), (1,)]
        if [a.shape for a in arrays] != expected:
            raise ValueError('Input shapes do not match engine: ' + str([a.shape for a in arrays]))
        pointers = ctypes.c_void_p
        in_ptr = (pointers * 6)(*[a.ctypes.data for a in arrays])
        out_ptr = (pointers * 3)(*[a.ctypes.data for a in outputs])
        if self.lib.bev_eval_run(self.handle, in_ptr, out_ptr):
            raise RuntimeError(self.lib.bev_eval_error().decode())
        if not all(np.isfinite(a).all() for a in outputs):
            raise ValueError('Nonfinite TensorRT output')
        return outputs

    def close(self):
        if self.handle:
            self.lib.bev_eval_destroy(self.handle)
            self.handle = None


def shift_for(can_bus, head):
    pc = head.bbox_coder.pc_range
    dx, dy = float(can_bus[0]), float(can_bus[1])
    angle = float(can_bus[-2]) - np.arctan2(dy, dx)
    length = np.hypot(dx, dy)
    if not head.transformer.use_shift:
        return np.zeros((1, 2), np.float32)
    return np.asarray([[length * np.sin(angle) / (pc[3] - pc[0]),
                        length * np.cos(angle) / (pc[4] - pc[1])]], dtype=np.float32)


def format_detection(dataset, info, coder, scores, boxes):
    # The project coder replaces this list with a tensor on every decode.
    if torch.is_tensor(coder.post_center_range):
        coder.post_center_range = coder.post_center_range.tolist()
    decoded = coder.decode_single(torch.from_numpy(scores[-1, 0]),
                                  torch.from_numpy(boxes[-1, 0]))
    tensor = decoded['bboxes']
    tensor[:, 2] -= tensor[:, 5] * 0.5
    det = dict(boxes_3d=LiDARInstance3DBoxes(tensor, tensor.shape[-1]),
               scores_3d=decoded['scores'], labels_3d=decoded['labels'])
    boxes = lidar_nusc_box_to_global(
        info, output_to_nusc_box(det), dataset.CLASSES,
        dataset.eval_detection_configs, dataset.eval_version)
    result = []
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
        result.append(dict(sample_token=info['token'], translation=box.center.tolist(),
                           size=box.wlh.tolist(), rotation=box.orientation.elements.tolist(),
                           velocity=box.velocity[:2].tolist(), detection_name=name,
                           detection_score=float(box.score), attribute_name=attr))
    return result


def atomic_json(path, value):
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as stream:
        json.dump(value, stream, separators=(',', ':'), allow_nan=False)
    tmp.replace(path)


def json_safe(value):
    """nuScenes uses NaN for metrics that do not apply to a class."""
    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, (float, np.floating)) and not math.isfinite(value):
        return None
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase', choices=['infer', 'evaluate'], required=True)
    parser.add_argument('--config', default='projects/configs/bevformer/bevformer_tiny.py')
    parser.add_argument('--dataroot', required=True)
    parser.add_argument('--ann-file', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--engine')
    parser.add_argument('--plugin')
    parser.add_argument('--library')
    parser.add_argument('--max-scenes', type=int, default=0,
                        help='Limit inference for a smoke run, zero means full val')
    parser.add_argument('--scenes-per-run', type=int, default=0,
                        help='Stop after this many newly completed scenes')
    parser.add_argument('--max-gpu-memory-mib', type=int, default=6000,
                        help='Stop if total GPU memory usage exceeds this limit')
    args = parser.parse_args()
    if args.phase == 'infer' and not all((args.engine, args.plugin, args.library)):
        parser.error('infer requires engine, plugin and library')
    if args.phase == 'evaluate' and args.max_scenes:
        parser.error('evaluation requires the full validation split')
    if args.max_gpu_memory_mib <= 0:
        parser.error('--max-gpu-memory-mib must be positive')
    threading.Thread(target=resource_guard, args=(args.max_gpu_memory_mib,), daemon=True).start()
    torch.set_num_threads(1)
    torch.set_grad_enabled(False)
    cfg = Config.fromfile(args.config)
    import_plugin(cfg, args.config)
    cfg.data.test.test_mode = True
    cfg.data.test.data_root = args.dataroot
    cfg.data.test.ann_file = args.ann_file
    dataset = build_dataset(cfg.data.test)
    groups = {}
    for index, info in enumerate(dataset.data_infos):
        groups.setdefault(info['scene_token'], []).append(index)
    if len(dataset) != 6019 or len(groups) != 150:
        raise ValueError('Expected official val: 6019 samples and 150 scenes')
    for indices in groups.values():
        indices.sort(key=lambda i: dataset.data_infos[i]['timestamp'])
        previous = ''
        for index in indices:
            info = dataset.data_infos[index]
            if info['prev'] != previous:
                raise ValueError('Broken scene chain at ' + info['token'])
            previous = info['token']
    args.output.mkdir(parents=True, exist_ok=True)
    scenes_dir = args.output / 'scenes'
    scenes_dir.mkdir(exist_ok=True)
    if args.phase == 'infer':
        identity = dict(engine=str(Path(args.engine).resolve()),
                        plugin=str(Path(args.plugin).resolve()),
                        ann_file=str(Path(args.ann_file).resolve()),
                        config=str(Path(args.config).resolve()))
        manifest = args.output / 'run.json'
        if manifest.exists() and json.loads(manifest.read_text()) != identity:
            raise ValueError('Output directory belongs to another run')
        if not manifest.exists():
            atomic_json(manifest, identity)
        coder = NMSFreeCoder(**{k: v for k, v in cfg.model.pts_bbox_head.bbox_coder.items()
                               if k != 'type'})
        head_cfg = cfg.model.pts_bbox_head
        class ShiftHead:
            pass
        head = ShiftHead()
        head.bbox_coder = coder
        head.transformer = type('ShiftConfig', (), {
            'use_shift': cfg.model.pts_bbox_head.transformer.get('use_shift', True)})()
        runtime = Runtime(args.library, args.engine, args.plugin)
        completed = 0
        libc = ctypes.CDLL(None)
        try:
            for scene_no, (scene, indices) in enumerate(sorted(groups.items()), 1):
                if args.max_scenes and scene_no > args.max_scenes:
                    break
                path = scenes_dir / (scene + '.json')
                if path.exists():
                    continue
                previous_bev = np.zeros((2500, 1, 256), np.float32)
                previous_bus = None
                predictions = {}
                for index in indices:
                    info = dataset.data_infos[index]
                    data = dataset[index]
                    _, meta = validate_pipeline_item(data, info, info['token'])
                    images = pipeline_image_tensor(data).detach().cpu().numpy()[None]
                    absolute = np.asarray(meta['can_bus'], np.float64).copy()
                    bus = absolute.copy()
                    if previous_bus is None:
                        bus[:3] = 0
                        bus[-1] = 0
                    else:
                        bus[:3] -= previous_bus[:3]
                        bus[-1] -= previous_bus[-1]
                    scores, boxes, bev = runtime.run([
                        images, previous_bev, bus[None].astype(np.float32),
                        shift_for(bus, head), np.asarray(meta['lidar2img'], np.float32)[None],
                        np.asarray([previous_bus is not None], np.float32)])
                    predictions[info['token']] = format_detection(dataset, info, coder, scores, boxes)
                    previous_bev, previous_bus = bev, absolute
                atomic_json(path, predictions)
                del predictions, data, images, scores, boxes, bev
                gc.collect()
                if hasattr(libc, 'malloc_trim'):
                    libc.malloc_trim(0)
                completed += 1
                print('Scene {}/{} {} samples={}'.format(
                    scene_no, len(groups), scene, len(indices)), flush=True)
                if args.scenes_per_run and completed >= args.scenes_per_run:
                    break
        finally:
            runtime.close()
    else:
        # Stream scene files into the nuScenes submission to limit memory use.
        submission = args.output / 'results_nusc.json'
        tmp = submission.with_suffix('.json.tmp')
        seen = set()
        with tmp.open('w') as stream:
            stream.write('{"meta":' + json.dumps(dataset.modality) + ',"results":{')
            first = True
            for scene, indices in sorted(groups.items()):
                predictions = json.loads((scenes_dir / (scene + '.json')).read_text())
                expected = {dataset.data_infos[i]['token'] for i in indices}
                if set(predictions) != expected or seen.intersection(expected):
                    raise ValueError('Scene coverage mismatch: ' + scene)
                seen.update(expected)
                for token, boxes in predictions.items():
                    if not first:
                        stream.write(',')
                    first = False
                    stream.write(json.dumps(token) + ':' + json.dumps(boxes, separators=(',', ':')))
            stream.write('}}')
        if len(seen) != 6019:
            raise ValueError('Incomplete val coverage')
        tmp.replace(submission)
        summary_path = args.output / 'metrics_summary.json'
        if not summary_path.exists():
            dataset._evaluate_single(str(submission))
        metrics = json.loads(summary_path.read_text())
        atomic_json(args.output / 'evaluation.json',
                    json_safe(dict(samples=len(seen), scenes=len(groups), metrics=metrics)))


if __name__ == '__main__':
    main()
