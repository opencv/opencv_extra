import numpy as np
import onnx
from onnx import TensorProto, checker, helper


# ONNX-ML LinearClassifier and LinearRegressor models with one node each
def make_linear_model(name, op_type, inp, outputs, **attrs):
    node = helper.make_node(op_type, ["input"], [out_name for out_name, _ in outputs],
                            name=name, domain="ai.onnx.ml", **attrs)
    graph = helper.make_graph(
        [node],
        name,
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, list(inp.shape))],
        [helper.make_tensor_value_info(out_name, helper.np_dtype_to_tensor_dtype(out.dtype), list(out.shape))
         for out_name, out in outputs],
    )
    model = helper.make_model(graph, producer_name="linear-ml-regression",
                              opset_imports=[helper.make_operatorsetid("", 13),
                                             helper.make_operatorsetid("ai.onnx.ml", 1)])
    model.ir_version = 9
    checker.check_model(model)
    onnx.save(model, "models/" + name + ".onnx")

    np.save("data/input_" + name + ".npy", inp)
    for i, (_, out) in enumerate(outputs):
        suffix = "_%d" % i if len(outputs) > 1 else ""
        np.save("data/output_" + name + suffix + ".npy", out)


x = np.array([[1, 2], [-1, -2], [0, 0], [0.5, -3]], dtype=np.float32)

# 3 classes, 2 features; two class labels are outside the int32 range
coefficients = np.array([[1, 0.5], [-1, 0.25], [0.2, -0.7]], dtype=np.float32)
intercepts = np.array([0.1, -0.2, 0.3], dtype=np.float32)
labels = np.array([3000000000, 6, -3000000000], dtype=np.int64)
scores = x @ coefficients.T + intercepts
softmax = np.exp(scores - scores.max(axis=1, keepdims=True))
softmax /= softmax.sum(axis=1, keepdims=True)
make_linear_model("linear_classifier", "LinearClassifier", x,
                  [("label", labels[scores.argmax(axis=1)]), ("scores", softmax)],
                  coefficients=coefficients.flatten().tolist(), intercepts=intercepts.tolist(),
                  classlabels_ints=labels.tolist(), post_transform="SOFTMAX")

# 2 targets, 2 features
coefficients = np.array([[1, 0.5], [-2, 3]], dtype=np.float32)
intercepts = np.array([0.1, 0.2], dtype=np.float32)
make_linear_model("linear_regressor", "LinearRegressor", x,
                  [("output", x @ coefficients.T + intercepts)],
                  coefficients=coefficients.flatten().tolist(), intercepts=intercepts.tolist(), targets=2)
