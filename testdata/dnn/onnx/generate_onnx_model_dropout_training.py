import numpy as np
import onnx
from onnx import TensorProto, checker, helper, numpy_helper


def make_two_seedless_dropouts_model(path):
    # Two seedless training-mode Dropout nodes with the same inputs. They must draw separate
    # masks, so the importer must not merge them; Identity keeps the masks off graph outputs,
    # which the importer never merges.
    nodes = [
        helper.make_node("Dropout", ["x", "ratio", "training_mode"], ["y1", "d1"], name="dropout1"),
        helper.make_node("Dropout", ["x", "ratio", "training_mode"], ["y2", "d2"], name="dropout2"),
        helper.make_node("Identity", ["d1"], ["mask1"], name="identity1"),
        helper.make_node("Identity", ["d2"], ["mask2"], name="identity2"),
    ]
    graph = helper.make_graph(
        nodes,
        "dropout_training_two_seedless",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1000])],
        [
            helper.make_tensor_value_info("mask1", TensorProto.BOOL, [1, 1000]),
            helper.make_tensor_value_info("mask2", TensorProto.BOOL, [1, 1000]),
        ],
        initializer=[
            numpy_helper.from_array(np.array(0.5, dtype=np.float32), "ratio"),
            numpy_helper.from_array(np.array(True), "training_mode"),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="dropout-training-regression",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 9
    checker.check_model(model)
    onnx.save(model, path)


def make_seedless_dropout_on_initializer_model(path):
    # A seedless training-mode Dropout whose inputs are all initializers. It must draw a new
    # mask on every forward, so it must not be constant-folded at load time.
    nodes = [
        helper.make_node("Dropout", ["p", "ratio", "training_mode"], ["d"], name="dropout"),
        helper.make_node("Add", ["x", "d"], ["y"], name="add"),
    ]
    graph = helper.make_graph(
        nodes,
        "dropout_training_initializer_seedless",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1000])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1000])],
        initializer=[
            numpy_helper.from_array(np.ones((1, 1000), dtype=np.float32), "p"),
            numpy_helper.from_array(np.array(0.5, dtype=np.float32), "ratio"),
            numpy_helper.from_array(np.array(True), "training_mode"),
        ],
    )
    model = helper.make_model(
        graph,
        producer_name="dropout-training-regression",
        opset_imports=[helper.make_operatorsetid("", 13)],
    )
    model.ir_version = 9
    checker.check_model(model)
    onnx.save(model, path)


make_two_seedless_dropouts_model("models/dropout_training_two_seedless.onnx")
make_seedless_dropout_on_initializer_model("models/dropout_training_initializer_seedless.onnx")
