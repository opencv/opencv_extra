"""Writes the RMSNormalization models for the tests of the OpenCV DNN module."""

import os
import onnx
from onnx import helper, TensorProto

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")


def rms_norm(name, inputs, output):
    return helper.make_node("RMSNormalization", inputs, [output], name=name, axis=-1, epsilon=1e-5)


def save_model(name, nodes, **inputs):
    values = [helper.make_tensor_value_info(i, TensorProto.FLOAT, dims) for i, dims in inputs.items()]
    output = helper.make_tensor_value_info("Y", TensorProto.FLOAT, ["B", "S", "C"])
    model = helper.make_model(helper.make_graph(nodes, name, values, [output]),
                              opset_imports=[helper.make_opsetid("", 23)], producer_name="opencv-rmsnorm-gen")
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, os.path.join(MODELS_DIR, name + ".onnx"))


# two pre-norm feed-forward blocks of a language model
nodes = []
for b, (x, y) in enumerate([("X", "x1"), ("x1", "Y")]):
    nodes += [
        rms_norm(f"rms{b}", [x, "S"], f"h{b}"),
        helper.make_node("MatMul", [f"h{b}", "W1"], [f"u{b}"], name=f"mm1_{b}"),
        helper.make_node("Gelu", [f"u{b}"], [f"a{b}"], name=f"gelu{b}"),
        helper.make_node("MatMul", [f"a{b}", "W2"], [f"d{b}"], name=f"mm2_{b}"),
        helper.make_node("Add", [x, f"d{b}"], [y], name=f"add{b}"),
    ]
save_model("rms_norm_prenorm_ffn", nodes, X=["B", "S", "C"], S=["C"], W1=["C", "F"], W2=["F", "C"])

# casts to DOUBLE, which have no CUDA version
nodes = [
    helper.make_node("Cast", ["X"], ["x64"], name="cast_x", to=TensorProto.DOUBLE),
    helper.make_node("Cast", ["S"], ["s64"], name="cast_s", to=TensorProto.DOUBLE),
    rms_norm("rms0", ["x64", "s64"], "y64"),
    helper.make_node("Cast", ["y64"], ["Y"], name="cast_y", to=TensorProto.FLOAT),
]
save_model("rms_norm_double", nodes, X=["B", "S", "C"], S=["C"])
