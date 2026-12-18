#!/usr/bin/env python3
"""Summarize complete Tiny validation evaluations."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root
    rows = []
    for name in ('v1_int8', 'v2_int8', 'old_int8', 'old_fp32'):
        result = json.loads((root / name / 'evaluation.json').read_text())
        if result['samples'] != 6019 or result['scenes'] != 150:
            raise ValueError('Incomplete evaluation: ' + name)
        metrics = result['metrics']
        rows.append(dict(name=name, samples=result['samples'], scenes=result['scenes'],
                         mean_ap=metrics['mean_ap'], nd_score=metrics['nd_score'],
                         tp_errors=metrics['tp_errors']))
    lines = ['# Tiny nuScenes val accuracy', '',
             '| Engine | Samples | mAP | NDS | mATE | mASE | mAOE | mAVE | mAAE |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        e = row['tp_errors']
        values = [row['mean_ap'], row['nd_score']] + [
            e[k] for k in ('trans_err', 'scale_err', 'orient_err', 'vel_err', 'attr_err')]
        lines.append('| {} | {} | {} |'.format(
            row['name'], row['samples'], ' | '.join('{:.4f}'.format(v) for v in values)))
    for filename, content in (
            ('summary.json', json.dumps(rows, indent=2, allow_nan=False) + '\n'),
            ('summary.md', '\n'.join(lines) + '\n')):
        path = root / filename
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(content)
        tmp.replace(path)
    print('\n'.join(lines))


if __name__ == '__main__':
    main()
