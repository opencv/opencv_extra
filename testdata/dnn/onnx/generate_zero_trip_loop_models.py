"""
Create a Loop and a Scan that run no iterations and pass their state input, a Reshape of the model
input, straight to the output. Later layers write the output's buffer, and then the model input is
read again; the output must not share memory with the input.

Both models take X [2, 3] (the Loop also its trip count M) and give
Y = 4 * (reshape(X) + M + 10) + 20 + 3 * reshape(X), with M = 0 for the Scan.
"""

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


def const(name, value):
    return helper.make_node("Constant", [], [name], value=numpy_helper.from_array(np.array(value), name))


def build_model(kind):
    nodes = [const("shape", np.array([6], np.int64)), helper.make_node("Reshape", ["X", "shape"], ["R"])]
    inputs = [helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3])]
    state = lambda name: helper.make_tensor_value_info(name, TensorProto.FLOAT, [6])
    if kind == "loop":
        # state += 1 on every iteration
        body = helper.make_graph(
            [helper.make_node("Identity", ["cond_in"], ["cond_out"]),
             const("one", np.ones(1, np.float32)),
             helper.make_node("Add", ["s_in", "one"], ["s_out"])], "body",
            [helper.make_tensor_value_info("iter", TensorProto.INT64, []),
             helper.make_tensor_value_info("cond_in", TensorProto.BOOL, []), state("s_in")],
            [helper.make_tensor_value_info("cond_out", TensorProto.BOOL, []), state("s_out")])
        nodes += [const("cond", np.array(True)), helper.make_node("Loop", ["M", "cond", "R"], ["L"], body=body)]
        inputs.append(helper.make_tensor_value_info("M", TensorProto.INT64, []))
    else:
        # the scanned input has no slices
        body = helper.make_graph(
            [helper.make_node("Add", ["s_in", "x_in"], ["s_out"]),
             helper.make_node("Identity", ["x_in"], ["y_out"])], "body",
            [state("s_in"), state("x_in")], [state("s_out"), state("y_out")])
        nodes += [const("empty", np.zeros((0, 6), np.float32)),
                  helper.make_node("Scan", ["R", "empty"], ["L", "scanned"], body=body, num_scan_inputs=1)]
    # enough layers after the Loop/Scan that one of them reuses its buffer, then R is read again
    nodes += [const("ten", np.full(6, 10, np.float32)), const("two", np.full(6, 2, np.float32)),
              const("three", np.full(6, 3, np.float32)),
              helper.make_node("Add", ["L", "ten"], ["A"]), helper.make_node("Mul", ["A", "two"], ["C"]),
              helper.make_node("Add", ["C", "ten"], ["D"]), helper.make_node("Mul", ["D", "two"], ["E"]),
              helper.make_node("Mul", ["R", "three"], ["B"]), helper.make_node("Add", ["E", "B"], ["Y"])]
    name = kind + "_zero_trip_reshape_input"
    graph = helper.make_graph(nodes, name, inputs, [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [6])])
    model = helper.make_model(graph, producer_name="github.com/opencv/opencv_extra",
                              opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, "models/" + name + ".onnx")
    print("Saved: models/" + name + ".onnx")


if __name__ == "__main__":
    for kind in ("loop", "scan"):
        build_model(kind)
