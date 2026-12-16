# V1/V2 MSDA plugin

The plugin and common headers are from the Apache-2.0 licensed
BEVFormer_tensorrt repository, revision 303d314. See LICENSE and the
copyright notices in the source files.

The library registers `MultiScaleDeformableAttnTRT` and
`MultiScaleDeformableAttnTRT2`, version 1. The matching ONNX exporter
selects these names using its MSDA backend option.
