import os
import onnx
from onnx import TensorProto, helper


# The rank, the data type and the data of a TensorProto are independent fields of the file.
# These files are not valid ONNX, except for tensor_string.onnx.
def save_model(name, op, tensors):
    graph = helper.make_graph(
        [helper.make_node(op, ["x"], ["y"])],
        name,
        [],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [])],
        initializer=tensors,
    )
    model = helper.make_model(graph, producer_name="opencv_test", opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    onnx.save(model, os.path.join("models", name + ".onnx"))


# more dimensions than MatShape::MAX_DIMS (10)
for rank in (11, 36):
    save_model("tensor_rank_%d" % rank, "Identity",
               [TensorProto(name="x", data_type=TensorProto.FLOAT, dims=[1] * rank)])

# one element, but no data
save_model("tensor_scalar_no_data", "ReduceSum", [TensorProto(name="x", data_type=TensorProto.FLOAT)])

# strings are valid, but the importer does not load them
save_model("tensor_string", "Identity", [
    TensorProto(name="x", data_type=TensorProto.FLOAT, float_data=[1]),
    TensorProto(name="scalar", data_type=TensorProto.STRING, string_data=[b"a"]),
    TensorProto(name="rank_10", data_type=TensorProto.STRING, dims=[1] * 10, string_data=[b"a"]),
])

# 4096 values for two elements: 1, 2, then zeros
with open(os.path.join("models", "tensor_fp16_extra_values.pb"), "wb") as f:
    f.write(TensorProto(data_type=TensorProto.FLOAT16, dims=[2],
                        int32_data=[0x3C00, 0x4000] + [0] * 4094).SerializeToString())
