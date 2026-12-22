#!/usr/bin/env python3
"""Extract the profiled Base layer3.8 DCNv2 as paired single-node ONNX models."""
import argparse
import copy
from pathlib import Path

import onnx
from onnx import TensorProto, helper

from make_base_dcn_v2_onnx import V1, V2


def make_pair(source):
    weight_name = 'model.img_backbone.layer3.8.conv2.weight'
    matches = [node for node in source.graph.node
               if node.op_type == V1 and list(node.input[3:]) == [weight_name]]
    if len(matches) != 1:
        raise ValueError('Expected one Base layer3.8 DCNv2 node')
    original = matches[0]
    weights = [w for w in source.graph.initializer if w.name == weight_name]
    if len(weights) != 1 or list(weights[0].dims) != [256, 256, 3, 3]:
        raise ValueError('Unexpected Base layer3.8 weight shape')
    # 928x1600 Base input at the stride-16 backbone stage, six cameras.
    inputs = [helper.make_tensor_value_info(name, TensorProto.FLOAT, [6, c, 58, 100])
              for name, c in (('image', 256), ('offset', 18), ('mask', 9))]
    output = helper.make_tensor_value_info('output', TensorProto.FLOAT, [6, 256, 58, 100])
    for kind in (V1, V2):
        node = copy.deepcopy(original)
        node.op_type = kind
        node.input[:3] = [item.name for item in inputs]
        node.output[0] = output.name
        graph = helper.make_graph([node], 'base_dcn_layer3_8', inputs, [output], weights)
        model = helper.make_model(graph, opset_imports=source.opset_import)
        model.ir_version = source.ir_version
        onnx.checker.check_model(model)
        yield model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    pair = list(make_pair(onnx.load(str(args.source))))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    for variant, model in zip(('v1', 'v2'), pair):
        onnx.save(model, str(args.output_dir / f'layer3_8_{variant}.onnx'))
    print(f'Saved Base layer3.8 comparison to {args.output_dir}')


if __name__ == '__main__':
    main()
