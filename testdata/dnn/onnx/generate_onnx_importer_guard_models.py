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
        nodes = node if isinstance(node, list) else [node]
        graph = helper.make_graph(nodes, name, inputs, [output], initializers)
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
              bias_dtype=np.int32, check=True, bias_shape=None, fold_shape=None):
        initializers = quantization("x") + quantization("w") + quantization("y")
        initializers.append(tensor("w", np.ones((2, 1, 1, 1)), np.int8))
        bias_array = np.asarray(bias_values, dtype=bias_dtype)
        if bias_shape is not None:
            bias_array = bias_array.reshape(bias_shape)
        nodes = []
        if fold_shape is None:
            initializers.append(tensor("b", bias_array, bias_dtype))
        else:
            # B is produced by a Reshape that the importer folds into a constant.
            initializers += [tensor("b_data", bias_array, bias_dtype),
                             tensor("b_shape", list(fold_shape), np.int64)]
            nodes.append(helper.make_node("Reshape", ["b_data", "b_shape"], ["b"]))
        nodes.append(helper.make_node(
            "QLinearConv", ["x", "x_scale", "x_zp", "w", "w_scale", "w_zp",
                            "y_scale", "y_zp", "b"], ["y"],
            kernel_shape=[1, 1], strides=[1, 1],
        ))
        save(name, nodes, [value("x", TensorProto.INT8, [1, 1, 2, 2])],
             value("y", TensorProto.INT8, [1, 2, 2, 2]), initializers, check)

    def qgemm(bias, output_zero_point=True, name=None, bias_values=(5, -5),
              bias_shape=None, bias_dtype=np.int32, a_shape=(1, 2), check=True,
              fold=None):
        initializers = quantization("a") + quantization("b") + quantization("y")
        initializers.append(tensor("b", [[1, 1], [1, 1]], np.int8))
        inputs = [value("a", TensorProto.INT8, list(a_shape))]
        nodes = []
        if bias == "constant":
            bias_array = np.asarray(bias_values, dtype=bias_dtype)
            if bias_shape is not None:
                bias_array = bias_array.reshape(bias_shape)
            if fold is None:
                initializers.append(tensor("c", bias_array, bias_dtype))
            else:
                # C is produced by a Transpose or Reshape that the importer
                # folds into a constant without the original tensor rank.
                initializers.append(tensor("c_data", bias_array, bias_dtype))
                if fold == "transpose":
                    nodes.append(helper.make_node("Transpose", ["c_data"], ["c"], perm=[1, 0]))
                else:
                    initializers.append(tensor("c_shape", list(fold), np.int64))
                    nodes.append(helper.make_node("Reshape", ["c_data", "c_shape"], ["c"]))
        elif bias == "variable":
            inputs.append(value("c", TensorProto.INT32, [2]))
        node_inputs = ["a", "a_scale", "a_zp", "b", "b_scale", "b_zp",
                       "" if bias == "omitted" else "c", "y_scale"]
        if output_zero_point:
            node_inputs.append("y_zp")
        else:
            initializers = [item for item in initializers if item.name != "y_zp"]
        nodes.append(helper.make_node("QGemm", node_inputs, ["y"], domain="com.microsoft"))
        suffix = "" if output_zero_point else "_no_output_zp"
        model_name = name if name is not None else "importer_qgemm_" + bias + suffix
        save(model_name, nodes, inputs,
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
    qconv("importer_qconv_bias_rank2", bias_shape=(1, 2), check=False)
    qconv("importer_qconv_bias_constfold_rank3", fold_shape=(1, 1, 2), check=False)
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
    # Constant-folded C has no recorded ONNX rank; the importer uses the Mat rank.
    qgemm("constant", name="importer_qgemm_bias_constfold_column", bias_values=(2, 6),
          bias_shape=(1, 2), a_shape=(2, 2), check=False, fold="transpose")

    lstm()
    lstm("importer_lstm_rank2", (2, 4), False)

    # The single-node ConvTranspose cases are built in memory by the tests. These
    # models put other layers or a second graph input in front of ConvTranspose.
    # A dynamic dimension outside the deconvolution's spatial input dimensions
    # must not prevent a fixed output_shape from being imported.
    nodes = [helper.make_node("Identity", ["aux"], ["aux_out"]),
             helper.make_node("ConvTranspose", ["X", "W"], ["Y"],
                              kernel_shape=[3, 3], output_shape=[4, 4],
                              strides=[2, 2])]
    save("importer_deconv_unrelated_dynamic", nodes,
         [value("X", TensorProto.FLOAT, [1, 1, 2, 2]),
          value("aux", TensorProto.FLOAT, [1, "C", 4])],
         value("Y", TensorProto.FLOAT, [1, 1, 4, 4]),
         [tensor("W", np.full((1, 1, 3, 3), 0.5), np.float32)])

    # A same-rank elementwise operator ORs the per-axis flags of its data inputs, so a dynamic
    # batch axis stays on axis 0 only and the static spatial extents stay known.
    nodes = [
        helper.make_node("Add", ["X", "bias"], ["X_add"]),
        helper.make_node("ConvTranspose", ["X_add", "W"], ["Y"],
                         kernel_shape=[3, 3], strides=[2, 2], output_shape=[4, 4],
                         auto_pad="SAME_UPPER"),
    ]
    save("importer_deconv_add_dynamic_batch", nodes,
         [value("X", TensorProto.FLOAT, ["N", 1, 2, 2])],
         value("Y", TensorProto.FLOAT, [1, 1, 4, 4]),
         [tensor("bias", np.full((1, 1, 1, 1), 0.5), np.float32),
          tensor("W", np.full((1, 1, 3, 3), 0.5), np.float32)])

    # A dynamic non-data input (the weight of a preceding Conv declared as a graph input
    # with a dynamic extent) leaves the output spatially unknown, so a following
    # output_shape cannot be honored either.
    nodes = [
        helper.make_node("Conv", ["X", "W_dyn"], ["X_conv"], kernel_shape=[3, 3]),
        helper.make_node("ConvTranspose", ["X_conv", "W"], ["Y"],
                         kernel_shape=[3, 3], strides=[2, 2], output_shape=[4, 4]),
    ]
    save("importer_deconv_conv_dynamic_weight", nodes,
         [value("X", TensorProto.FLOAT, [1, 1, 4, 4]),
          value("W_dyn", TensorProto.FLOAT, [1, 1, "K", "K"])],
         value("Y", TensorProto.FLOAT, [1, 1, 4, 4]),
         [tensor("W", np.full((1, 1, 3, 3), 0.5), np.float32)])

    # With a fully static input, an unhandled multi-output node keeps the known
    # spatial extents that ConvTranspose needs for output_shape.
    nodes = [
        helper.make_node("Split", ["X", "split_len"], ["s0", "s1"], axis=1),
        helper.make_node("ConvTranspose", ["s1", "W"], ["Y"], strides=[2, 2], output_shape=[5, 5]),
    ]
    save("importer_deconv_static_split", nodes,
         [value("X", TensorProto.FLOAT, [1, 2, 2, 2])],
         value("Y", TensorProto.FLOAT, [1, 1, 5, 5]),
         [tensor("split_len", [1, 1], np.int64), tensor("W", np.ones((1, 1, 3, 3)), np.float32)])

    # Dynamic-batch graphs with static spatial extents behind rank-rearranging operators
    # (Transpose, Reshape, Squeeze/Unsqueeze, Flatten).
    def deconv_dynamic_batch_rearrange_chain(
            name, pre_nodes, x_shape, initializers=(), output_shape=(5, 5),
            weights_shape=(1, 1, 3, 3)):
        nodes = list(pre_nodes) + [
            helper.make_node("ConvTranspose", [pre_nodes[-1].output[0], "W"], ["Y"],
                             strides=[2, 2], output_shape=list(output_shape)),
        ]
        save("importer_deconv_" + name, nodes,
             [value("X", TensorProto.FLOAT, list(x_shape))],
             value("Y", TensorProto.FLOAT, ["N", 1] + list(output_shape)),
             list(initializers) + [tensor("W", np.ones(weights_shape), np.float32)])

    deconv_dynamic_batch_rearrange_chain(
        "transpose_dynamic_batch",
        [helper.make_node("Transpose", ["X"], ["T"], perm=[0, 1, 3, 2])],
        ("N", 1, 2, 2))
    deconv_dynamic_batch_rearrange_chain(
        "squeeze_unsqueeze_dynamic_batch",
        [helper.make_node("Reshape", ["X", "S"], ["R"]),
         helper.make_node("Squeeze", ["R", "ax"], ["Sq"]),
         helper.make_node("Unsqueeze", ["Sq", "ax"], ["U"])], ("N", 4),
        [tensor("S", [-1, 1, 2, 2], np.int64),
         tensor("ax", [1], np.int64)])
    deconv_dynamic_batch_rearrange_chain(
        "flatten_reshape_dynamic_batch",
        [helper.make_node("Flatten", ["X"], ["F"], axis=1),
         helper.make_node("Reshape", ["F", "S"], ["R"])], ("N", 1, 2, 2),
        [tensor("S", [-1, 1, 2, 2], np.int64)])

    # Genuine dynamic-spatial negatives through right-aligned broadcast, unhandled
    # multi-output Split -> Relu, Transpose moving batch onto a spatial axis, and
    # Flatten(axis=0) -> Unsqueeze.
    nodes = [
        helper.make_node("Add", ["X", "B"], ["A"]),
        helper.make_node("ConvTranspose", ["A", "W"], ["Y"],
                         kernel_shape=[3, 3], strides=[2, 2], output_shape=[3, 5]),
    ]
    save("importer_deconv_add_dynamic_broadcast_spatial", nodes,
         [value("X", TensorProto.FLOAT, ["N", 1, 1, 2]),
          value("B", TensorProto.FLOAT, [None, 1])],
         value("Y", TensorProto.FLOAT, ["N", 1, 3, 5]),
         [tensor("W", np.full((1, 1, 3, 3), 0.5), np.float32)])

    nodes = [
        helper.make_node("Pad", ["X", "P"], ["Xp"], mode="constant"),
        helper.make_node("Split", ["Xp", "sp"], ["s0", "s1"], axis=1),
        helper.make_node("Relu", ["s1"], ["r"]),
        helper.make_node("ConvTranspose", ["r", "W"], ["Y"],
                         kernel_shape=[3, 3], strides=[2, 2], output_shape=[4, 4]),
    ]
    save("importer_deconv_split_relu_dynamic_spatial", nodes,
         [value("X", TensorProto.FLOAT, [1, 2, "H", "W"])],
         value("Y", TensorProto.FLOAT, [1, 1, 4, 4]),
         [tensor("P", [0, 0, 1, 1, 0, 0, 1, 1], np.int64),
          tensor("sp", [1, 1], np.int64),
          tensor("W", np.full((1, 1, 3, 3), 0.5), np.float32)])

    deconv_dynamic_batch_rearrange_chain(
        "transpose_batch_to_spatial",
        [helper.make_node("Transpose", ["X"], ["T"], perm=[1, 2, 0, 3])],
        ("N", 1, 2, 2), output_shape=(3, 5), weights_shape=(2, 1, 3, 3))
    deconv_dynamic_batch_rearrange_chain(
        "flatten_axis0_dynamic_spatial",
        [helper.make_node("Flatten", ["X"], ["F"], axis=0),
         helper.make_node("Unsqueeze", ["F", "ax"], ["U1"]),
         helper.make_node("Unsqueeze", ["U1", "ax"], ["U2"])],
        ("N", 1, 2, 2), [tensor("ax", [1], np.int64)],
        output_shape=(3, 9))


if __name__ == "__main__":
    generate_opencv_importer_guard_models()
