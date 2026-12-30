# NormalizeBBox ONNX test models

Test data for the `Layer_Test_NormalizeBBox` cases in
`modules/dnn/test/test_normalize_bbox_layer.cpp` of opencv/opencv PR #31401
(`dnn: validate NormalizeBBox input shape, axes and scale blob bounds`).

The models are kept as standalone `.onnx` files so they can be inspected and
validated with external ONNX tools.

| File | Purpose |
| --- | --- |
| `valid_fused_normalize.onnx` | Benign control: ir_version 7, opset 11 `ReduceL2 -> Clip -> Shape -> Expand -> Div` subgraph fused into `Normalize`, input shape `[1, 2, 2]`, axis 1. |
| `scalar_fused_normalize.onnx` | Crafted model: the same fused `Normalize` subgraph fed a 0-D scalar input (`shape = []`). |
| `scalar_direct_normalize.onnx` | Crafted model: a direct `Normalize` node fed a 0-D scalar input. |
| `int8_scale_direct_normalize.onnx` | Crafted model: a direct `Normalize` node with a 1-byte `INT8` scale initializer. |

The companion opencv/opencv change uses the same branch name as this branch.

Generated from the in-memory byte arrays of the original opencv/opencv#31401
patch; the byte content is unchanged.
