#!/usr/bin/env python3
"""Build a low-memory metadata subset for the official nuScenes val scenes.

The source USB may be mounted read-only. This tool streams the large JSON
tables and writes only filtered metadata plus links to the existing sensor
directories under a local output directory.
"""

import argparse
import ast
import json
import os
import sys
from pathlib import Path


CHUNK_BYTES = 1 << 20
SMALL_TABLES = (
    'attribute', 'category', 'visibility', 'sensor', 'log', 'map',
)


def iter_json_array(path):
    """Yield objects from a top-level JSON array without loading the table."""
    decoder = json.JSONDecoder()
    with Path(path).open('r', encoding='utf-8') as source:
        if source.read(1) != '[':
            raise ValueError('Expected a top-level JSON array: {}'.format(path))
        buffer = ''
        position = 0
        eof = False
        while True:
            while position < len(buffer) and buffer[position] in ' \t\r\n,':
                position += 1
            if position < len(buffer) and buffer[position] == ']':
                return
            if position == len(buffer):
                chunk = source.read(CHUNK_BYTES)
                if not chunk:
                    if eof:
                        raise ValueError('Unexpected EOF in {}'.format(path))
                    eof = True
                    continue
                buffer = chunk
                position = 0
                continue

            try:
                value, end = decoder.raw_decode(buffer, position)
            except json.JSONDecodeError:
                remaining = buffer[position:]
                chunk = source.read(CHUNK_BYTES)
                if not chunk:
                    raise ValueError('Invalid or truncated JSON in {}'.format(path))
                buffer = remaining + chunk
                position = 0
                continue

            yield value
            position = end
            if position >= CHUNK_BYTES:
                buffer = buffer[position:]
                position = 0


def write_filtered_table(source_root, stage_root, table, predicate):
    source = source_root / 'v1.0-trainval' / (table + '.json')
    target = stage_root / 'v1.0-trainval' / (table + '.json')
    count = 0
    with target.open('w', encoding='utf-8') as output:
        output.write('[')
        for row in iter_json_array(source):
            if not predicate(row):
                continue
            if count:
                output.write(',')
            json.dump(row, output, separators=(',', ':'))
            count += 1
        output.write(']')
        output.flush()
        os.fsync(output.fileno())
    return count


def read_small_table(source_root, table):
    path = source_root / 'v1.0-trainval' / (table + '.json')
    with path.open('r', encoding='utf-8') as stream:
        return json.load(stream)


def official_val_scene_names(splits_file):
    tree = ast.parse(Path(splits_file).read_text(encoding='utf-8'))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == 'val'
                for target in node.targets):
            values = ast.literal_eval(node.value)
            return set(values)
    raise ValueError('Could not find literal val split in {}'.format(splits_file))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source-root', type=Path,
                        default=Path('/media/eric/movedisk/data/nuSenes'))
    parser.add_argument('--output-root', type=Path, required=True)
    parser.add_argument('--splits-file', type=Path, default=(
        Path(sys.prefix) / 'lib/python3.8/site-packages/nuscenes/utils/splits.py'))
    return parser.parse_args()


def main():
    args = parse_args()
    source_root = args.source_root.resolve()
    output_root = args.output_root.resolve()
    source_tables = source_root / 'v1.0-trainval'
    if not source_tables.is_dir():
        raise FileNotFoundError(str(source_tables))
    if not args.splits_file.is_file():
        raise FileNotFoundError(str(args.splits_file))
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError('Refusing to overwrite non-empty {}'.format(output_root))

    official_val_names = official_val_scene_names(args.splits_file)
    scenes = read_small_table(source_root, 'scene')
    val_scenes = [row for row in scenes if row['name'] in official_val_names]
    val_scene_tokens = {row['token'] for row in val_scenes}
    found_names = {row['name'] for row in val_scenes}
    if found_names != official_val_names or len(val_scenes) != 150:
        raise ValueError('Official val scenes mismatch: expected 150, found {}'.format(
            len(val_scenes)))

    all_samples = read_small_table(source_root, 'sample')
    val_samples = [row for row in all_samples
                   if row['scene_token'] in val_scene_tokens]
    val_sample_tokens = {row['token'] for row in val_samples}
    if len(val_samples) != 6019:
        raise ValueError('Expected 6019 official val samples, found {}'.format(
            len(val_samples)))

    output_root.mkdir(parents=True, exist_ok=True)
    stage_root = output_root / '.metadata_staging'
    dataset_root = output_root / 'dataset'
    if stage_root.exists() or dataset_root.exists():
        raise FileExistsError('Metadata staging or dataset directory already exists')
    (stage_root / 'v1.0-trainval').mkdir(parents=True)

    counts = {}
    counts['scene'] = write_filtered_table(
        source_root, stage_root, 'scene',
        lambda row: row['token'] in val_scene_tokens)
    counts['sample'] = write_filtered_table(
        source_root, stage_root, 'sample',
        lambda row: row['token'] in val_sample_tokens)

    calibrated_sensor_tokens = set()
    ego_pose_tokens = set()
    counts['sample_data'] = write_filtered_table(
        source_root, stage_root, 'sample_data',
        lambda row: row['sample_token'] in val_sample_tokens)
    for row in iter_json_array(stage_root / 'v1.0-trainval' / 'sample_data.json'):
        calibrated_sensor_tokens.add(row['calibrated_sensor_token'])
        ego_pose_tokens.add(row['ego_pose_token'])

    instance_tokens = set()
    counts['sample_annotation'] = write_filtered_table(
        source_root, stage_root, 'sample_annotation',
        lambda row: row['sample_token'] in val_sample_tokens)
    for row in iter_json_array(stage_root / 'v1.0-trainval' / 'sample_annotation.json'):
        instance_tokens.add(row['instance_token'])

    sensor_tokens = set()
    counts['calibrated_sensor'] = write_filtered_table(
        source_root, stage_root, 'calibrated_sensor',
        lambda row: row['token'] in calibrated_sensor_tokens)
    for row in iter_json_array(stage_root / 'v1.0-trainval' / 'calibrated_sensor.json'):
        sensor_tokens.add(row['sensor_token'])

    counts['ego_pose'] = write_filtered_table(
        source_root, stage_root, 'ego_pose',
        lambda row: row['token'] in ego_pose_tokens)
    counts['instance'] = write_filtered_table(
        source_root, stage_root, 'instance',
        lambda row: row['token'] in instance_tokens)
    counts['sensor'] = write_filtered_table(
        source_root, stage_root, 'sensor',
        lambda row: row['token'] in sensor_tokens)

    for table in ('attribute', 'category', 'visibility', 'log', 'map'):
        counts[table] = write_filtered_table(
            source_root, stage_root, table, lambda row: True)

    for directory in ('samples', 'maps', 'sweeps'):
        source = source_root / directory
        if source.exists():
            (stage_root / directory).symlink_to(source, target_is_directory=True)

    os.replace(str(stage_root), str(dataset_root))
    report = {
        'dataset_version': 'v1.0-trainval',
        'split': 'official val',
        'scene_count': len(val_scenes),
        'sample_count': len(val_samples),
        'source_root': str(source_root),
        'dataset_root': str(dataset_root),
        'tables': counts,
        'source_mount_read_only_expected': True,
    }
    report_path = output_root / 'val_subset_report.json'
    report_path.write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
