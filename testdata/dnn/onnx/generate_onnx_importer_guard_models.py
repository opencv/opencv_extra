#!/usr/bin/env python3
"""Generate the ONNX importer guard models used by opencv#30543.

Requires numpy and onnx. Run from any directory; models are written beside this
script in models/. Intentionally malformed operator configurations skip the ONNX
checker so OpenCV can test its own validation paths.
"""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def generate_opencv_importer_guard_models():
    """Generate the small models used by Test_ONNX_Importer."""
    models = Path(__file__).resolve().parent / "models"
    models.mkdir(parents=True, exist_ok=True)

    def tensor(name, values, dtype):
        return numpy_helper.from_array(np.asarray(values, dtype=dtype), name)

    def value(name, dtype, shape):
        return helper.make_tensor_value_info(name, dtype, shape)

    def save(name, node, inputs, output, initializers, check=True):
        graph = helper.make_graph([node], name, inputs, [output], initializers)
        model = helper.make_model(
            graph, producer_name="opencv_extra",
            opset_imports=[helper.make_opsetid("", 13),
                           helper.make_opsetid("com.microsoft", 1)], ir_version=7,
        )
        if check:
            onnx.checker.check_model(model)
        onnx.save_model(model, models / (name + ".onnx"))

    def quantization(prefix):
        return [tensor(prefix + "_scale", [0.5], np.float32),
                tensor(prefix + "_zp", [0], np.int8)]

    def qconv(name="importer_qconv_bias", bias_values=(10, -10),
              bias_dtype=np.int32, check=True):
        initializers = quantization("x") + quantization("w") + quantization("y")
        initializers.append(tensor("w", np.ones((2, 1, 1, 1)), np.int8))
        initializers.append(tensor("b", bias_values, bias_dtype))
        node = helper.make_node(
            "QLinearConv", ["x", "x_scale", "x_zp", "w", "w_scale", "w_zp",
                            "y_scale", "y_zp", "b"], ["y"],
            kernel_shape=[1, 1], strides=[1, 1],
        )
        save(name, node, [value("x", TensorProto.INT8, [1, 1, 2, 2])],
             value("y", TensorProto.INT8, [1, 2, 2, 2]), initializers, check)

    def qgemm(bias, output_zero_point=True, name=None, bias_values=(5, -5),
              bias_shape=None, bias_dtype=np.int32, a_shape=(1, 2), check=True):
        initializers = quantization("a") + quantization("b") + quantization("y")
        initializers.append(tensor("b", [[1, 1], [1, 1]], np.int8))
        inputs = [value("a", TensorProto.INT8, list(a_shape))]
        if bias == "constant":
            bias_array = np.asarray(bias_values, dtype=bias_dtype)
            if bias_shape is not None:
                bias_array = bias_array.reshape(bias_shape)
            initializers.append(tensor("c", bias_array, bias_dtype))
        elif bias == "variable":
            inputs.append(value("c", TensorProto.INT32, [2]))
        node_inputs = ["a", "a_scale", "a_zp", "b", "b_scale", "b_zp",
                       "" if bias == "omitted" else "c", "y_scale"]
        if output_zero_point:
            node_inputs.append("y_zp")
        else:
            initializers = [item for item in initializers if item.name != "y_zp"]
        node = helper.make_node("QGemm", node_inputs, ["y"], domain="com.microsoft")
        suffix = "" if output_zero_point else "_no_output_zp"
        model_name = name if name is not None else "importer_qgemm_" + bias + suffix
        save(model_name, node, inputs,
             value("y", TensorProto.INT8, [a_shape[0], 2]), initializers, check)

    def lstm(name="importer_lstm_rank3", x_shape=(2, 1, 4), check=True):
        initializers = [tensor("W", np.full((1, 12, 4), 0.1), np.float32),
                        tensor("R", np.full((1, 12, 3), 0.1), np.float32),
                        tensor("B", np.zeros((1, 24)), np.float32)]
        node = helper.make_node("LSTM", ["X", "W", "R", "B"], ["Y"], hidden_size=3)
        save(name, node, [value("X", TensorProto.FLOAT, list(x_shape))],
             value("Y", TensorProto.FLOAT, [2, 1, 1, 3]), initializers, check)

    qconv()
    qconv("importer_qconv_float_bias", (1.0, 2.0), np.float32, False)
    qconv("importer_qconv_short_bias", (10,), np.int32, False)
    qgemm("omitted")
    qgemm("variable")
    qgemm("constant", name="importer_qgemm_float_bias", bias_values=(1.0, 2.0),
          bias_dtype=np.float32, check=False)

    # QGemm C broadcasts to (M, N) = (2, 2). OpenCV fuses C into a single bias
    # row, so the shapes that vary along M are rejected as unsupported.
    broadcast_models = [
        ("importer_qgemm_bias_scalar", (4,), ()),
        ("importer_qgemm_bias_vector", (2, 4), (2,)),
        ("importer_qgemm_bias_row", (2, 4), (1, 2)),
        ("importer_qgemm_bias_column", (2, 6), (2, 1)),
        ("importer_qgemm_bias_matrix", (2, 4, 6, 8), (2, 2)),
        ("importer_qgemm_bias_invalid_rank", (2, 4), (1, 1, 2)),
    ]
    for model_name, bias_values, bias_shape in broadcast_models:
        qgemm("constant", name=model_name, bias_values=bias_values,
              bias_shape=bias_shape, a_shape=(2, 2), check=False)

    lstm()
    lstm("importer_lstm_rank2", (2, 4), False)

if __name__ == "__main__":
    generate_opencv_importer_guard_models()
