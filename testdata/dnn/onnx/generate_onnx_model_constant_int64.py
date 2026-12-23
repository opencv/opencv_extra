import numpy as np
import onnx
from onnx import TensorProto, checker, helper


# output = input + Constant, where the constant has int64 values outside the int32 range
def make_constant_add_model(name, constant_attrs, inp):
    nodes = [
        helper.make_node("Constant", [], ["c"], name="constant", **constant_attrs),
        helper.make_node("Add", ["input", "c"], ["output"], name="add"),
    ]
    graph = helper.make_graph(
        nodes,
        name,
        [helper.make_tensor_value_info("input", TensorProto.INT64, list(inp.shape))],
        [helper.make_tensor_value_info("output", TensorProto.INT64, list(inp.shape))],
    )
    model = helper.make_model(graph, producer_name="constant-int64-regression",
                              opset_imports=[helper.make_operatorsetid("", 13)])
    model.ir_version = 9
    checker.check_model(model)
    onnx.save(model, "models/" + name + ".onnx")

    value = constant_attrs.get("value_int", constant_attrs.get("value_ints"))
    out = inp + np.array(value, dtype=np.int64)
    np.save("data/input_" + name + ".npy", inp)
    np.save("data/output_" + name + ".npy", out)


inp = np.array([1, 2, 3], dtype=np.int64)
make_constant_add_model("constant_value_int_large", {"value_int": 4000000000}, inp)
make_constant_add_model("constant_value_ints_large", {"value_ints": [3000000000, -3000000000, 5]}, inp)
