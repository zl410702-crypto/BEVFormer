#!/usr/bin/env python3
"""Create a Base ONNX comparison variant using the DCNv2 half2 plugin."""
import argparse
from pathlib import Path

import onnx
from onnx import helper


V1 = 'ModulatedDeformableConv2dTRT'
V2 = 'ModulatedDeformableConv2dTRT2'


def switch_dcn_nodes(model):
    nodes = [node for node in model.graph.node if node.op_type in (V1, V2)]
    expected = dict(stride=[1, 1], padding=[1, 1], dilation=[1, 1],
                    groups=1, deform_groups=1)
    if len(nodes) != 26:
        raise ValueError(f'Expected 26 Base DCNv2 nodes, found {len(nodes)}')
    for node in nodes:
        attrs = {item.name: helper.get_attribute_value(item) for item in node.attribute}
        if (node.op_type != V1 or node.domain != 'mmcv' or len(node.input) != 4
                or len(node.output) != 1 or attrs != expected):
            raise ValueError(f'Unexpected Base DCNv2 contract at {node.name}: {attrs}')
    for node in nodes:
        node.op_type = V2
    return len(nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model = onnx.load(str(args.source))
    count = switch_dcn_nodes(model)
    onnx.checker.check_model(model)
    with args.output.open('xb') as stream:
        onnx.save(model, stream)
    print(f'Changed {count} DCNv2 nodes to {V2}: {args.output}')


if __name__ == '__main__':
    main()
