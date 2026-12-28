# Test models for the SME GEMM conv path and the Gemm bias: convs with 16 to 40 output channels and short
# reductions (the sizes the GEMM conv rule now takes), a grouped ConvTranspose with stride 2 and output
# padding, and Gemm / MatMul + Add with every bias broadcast, alpha and beta.
# References from ONNX Runtime.  Usage: python generate_onnx_models_sme_gemm_conv.py   (from testdata/dnn/onnx)
import os
import numpy as np
import onnx
import onnxruntime as rt
from onnx import helper as h, TensorProto as TP, numpy_helper as nh

rng = np.random.default_rng(13)


def save(name, nodes, x, inits, opset=13):
    m = h.make_model(h.make_graph(nodes, "g", [h.make_tensor_value_info("x", TP.FLOAT, list(x.shape))],
                                  [h.make_tensor_value_info("y", TP.FLOAT, None)], inits),
                     opset_imports=[h.make_opsetid("", opset)])
    m.ir_version = 7
    path = os.path.join("models", name + ".onnx")
    onnx.save(m, path)
    so = rt.SessionOptions()
    so.graph_optimization_level = rt.GraphOptimizationLevel.ORT_DISABLE_ALL
    y = rt.InferenceSession(path, so, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.save(os.path.join("data", "input_" + name), x)
    np.save(os.path.join("data", "output_" + name), np.ascontiguousarray(y))
    print(name, x.shape, "->", y.shape)


def t(name, a):
    return nh.from_array(np.asarray(a, np.float32), name)


# Convs of 16, 24 and 40 output channels with reductions of 36 to 216, with a fused ReLU and Sigmoid, then
# one of 8 output channels, below the bound, which stays on the NCHWc path. Its weights come from a separate
# generator so the models after this one keep their data.
w1 = rng.standard_normal([16, 4, 3, 3]) * 0.3
w2 = rng.standard_normal([24, 16, 3, 3]) * 0.1
w3 = rng.standard_normal([40, 24, 1, 1]) * 0.2
rng4 = np.random.default_rng(130)
w4 = rng4.standard_normal([8, 40, 3, 3]) * 0.1
nodes = [h.make_node("Conv", ["x", "w1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
         h.make_node("Relu", ["c1"], ["r1"]),
         h.make_node("Conv", ["r1", "w2", "b2"], ["c2"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1]),
         h.make_node("Conv", ["c2", "w3", "b3"], ["c3"], kernel_shape=[1, 1]),
         h.make_node("Sigmoid", ["c3"], ["s3"]),
         h.make_node("Conv", ["s3", "w4", "b4"], ["y"], kernel_shape=[3, 3], pads=[1, 1, 1, 1])]
save("conv_gemm_rule", nodes, rng.uniform(-1, 1, [1, 4, 19, 17]).astype(np.float32),
     [t("w1", w1), t("b1", rng.standard_normal(16) * 0.1), t("w2", w2), t("b2", rng.standard_normal(24) * 0.1),
      t("w3", w3), t("b3", rng.standard_normal(40) * 0.1), t("w4", w4), t("b4", rng4.standard_normal(8) * 0.1)])

# Grouped ConvTranspose: 2 groups, stride 2, output padding 1, bias.
save("convtranspose_groups_stride2",
     [h.make_node("ConvTranspose", ["x", "w", "b"], ["y"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1],
                  output_padding=[1, 1], group=2)],
     rng.uniform(-1, 1, [1, 8, 9, 7]).astype(np.float32),
     [t("w", rng.standard_normal([8, 6, 3, 3]) * 0.3), t("b", rng.standard_normal(12) * 0.1)])

# Gemm with constant B and every bias form; 37 rows and 1 row.
M, K, N = 37, 24, 48
B = rng.standard_normal([K, N]) * 0.2
for name, cshape in [("scalar", []), ("row", [N]), ("row2d", [1, N]), ("col", [M, 1]), ("full", [M, N])]:
    save("gemm_bias_" + name, [h.make_node("Gemm", ["x", "B", "C"], ["y"], alpha=0.5, beta=2.0)],
         rng.uniform(-1, 1, [M, K]).astype(np.float32), [t("B", B), t("C", rng.standard_normal(cshape))])
save("gemm_bias_transB_m1", [h.make_node("Gemm", ["x", "B", "C"], ["y"], transB=1, beta=0.5)],
     rng.uniform(-1, 1, [1, K]).astype(np.float32), [t("B", B.T), t("C", rng.standard_normal([N]))])
# MatMul + Add on a 3D input: the Gemm with a leading batch dimension and more than 32 rows.
save("matmul_add_bias_3d", [h.make_node("MatMul", ["x", "B"], ["mm"]), h.make_node("Add", ["mm", "C"], ["y"])],
     rng.uniform(-1, 1, [2, 40, K]).astype(np.float32), [t("B", B), t("C", rng.standard_normal([N]))])
