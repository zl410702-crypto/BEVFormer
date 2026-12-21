#!/usr/bin/env python3
"""Insert calibrated Q/DQ at the input and weight of each Base backbone Conv."""
import argparse
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def insert_qdq(model, scales):
    graph = model.graph
    initializers = {tensor.name: tensor for tensor in graph.initializer}
    if len(scales) != 78 or any(not name.startswith('img_backbone.') for name in scales):
        raise ValueError('Expected 78 Base backbone convolution entries')
    seen = set()
    nodes = []
    for node in graph.node:
        if node.domain or node.op_type != 'Conv':
            nodes.append(node)
            continue
        weight = node.input[1]
        # The deployment wrapper prefixes model parameter names with model.
        layer = weight[6:] if weight.startswith('model.') else weight
        layer = layer[:-7] if layer.endswith('.weight') else layer
        if layer not in scales:
            nodes.append(node)
            continue
        if layer in seen or weight not in initializers:
            raise ValueError(f'Expected a unique Conv with constant weight for {layer}')
        seen.add(layer)
        for index, key in enumerate(('input_quantizer', 'weight_quantizer')):
            prefix = f'base_ptq/{layer}/{key}'
            scale = np.asarray(scales[layer][key], dtype=np.float32)
            expected = 1 if index == 0 else initializers[weight].dims[0]
            if scale.shape != (expected,) or not np.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError(f'Invalid scale for {prefix}')
            if index == 0:
                scale = scale.reshape(())
            zero = np.zeros(scale.shape, dtype=np.int8)
            scale_name, zero_name = prefix + '/scale', prefix + '/zero'
            q_name, dq_name = prefix + '/q', prefix + '/dq'
            graph.initializer.extend([
                numpy_helper.from_array(scale, scale_name),
                numpy_helper.from_array(zero, zero_name),
            ])
            attrs = {'axis': 0} if index == 1 else {}
            nodes.extend([
                helper.make_node('QuantizeLinear', [node.input[index], scale_name, zero_name],
                                 [q_name], name=q_name, **attrs),
                helper.make_node('DequantizeLinear', [q_name, scale_name, zero_name],
                                 [dq_name], name=dq_name, **attrs),
            ])
            node.input[index] = dq_name
        nodes.append(node)
    if seen != set(scales):
        raise ValueError(f'Missing Base Conv weights: {sorted(set(scales) - seen)}')
    del graph.node[:]
    graph.node.extend(nodes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('onnx', 'scales', 'output'):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    model = onnx.load(args.onnx)
    if max((op.version for op in model.opset_import if not op.domain), default=0) < 13:
        raise ValueError('Per-channel Q/DQ requires ONNX opset 13 or later')
    insert_qdq(model, json.loads(args.scales.read_text()))
    onnx.checker.check_model(model)
    onnx.save(model, args.output)
    print(f'Wrote 156 Q/DQ pairs to {args.output}')


if __name__ == '__main__':
    main()
