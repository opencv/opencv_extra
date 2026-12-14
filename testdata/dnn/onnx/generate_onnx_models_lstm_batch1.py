# Batch-1 LSTM test models: a small hidden size with initial states and a bidirectional LSTM whose hidden
# size is not a multiple of 16. References from ONNX Runtime. The large hidden sizes, where a step is split
# across threads, are tested in test_layers.cpp with generated weights.
# Usage: python generate_onnx_models_lstm_batch1.py   (from testdata/dnn/onnx)
import os
import numpy as np
import onnx
import onnxruntime as rt
from onnx import helper as h, TensorProto as TP, numpy_helper as nh

rng = np.random.default_rng(14)


def lstm(name, seq, inp, hidden, bidirectional=False, init_states=False):
    D = 2 if bidirectional else 1
    s = 1.0 / np.sqrt(hidden)
    inits = [nh.from_array(rng.uniform(-s, s, [D, 4 * hidden, inp]).astype(np.float32), "W"),
             nh.from_array(rng.uniform(-s, s, [D, 4 * hidden, hidden]).astype(np.float32), "R"),
             nh.from_array(rng.uniform(-s, s, [D, 8 * hidden]).astype(np.float32), "B")]
    ins = ["x", "W", "R", "B"]
    if init_states:
        inits += [nh.from_array(rng.uniform(-0.5, 0.5, [D, 1, hidden]).astype(np.float32), "h0"),
                  nh.from_array(rng.uniform(-0.5, 0.5, [D, 1, hidden]).astype(np.float32), "c0")]
        ins += ["", "h0", "c0"]
    node = h.make_node("LSTM", ins, ["y"], hidden_size=hidden,
                       direction="bidirectional" if bidirectional else "forward")
    m = h.make_model(h.make_graph([node], "g", [h.make_tensor_value_info("x", TP.FLOAT, [seq, 1, inp])],
                                  [h.make_tensor_value_info("y", TP.FLOAT, None)], inits),
                     opset_imports=[h.make_opsetid("", 14)])
    m.ir_version = 7
    path = os.path.join("models", name + ".onnx")
    onnx.save(m, path)
    x = rng.uniform(-1, 1, [seq, 1, inp]).astype(np.float32)
    y = rt.InferenceSession(path, providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    np.save(os.path.join("data", "input_" + name), x)
    np.save(os.path.join("data", "output_" + name), np.ascontiguousarray(y))
    print(name, x.shape, "->", y.shape)


lstm("lstm_batch1_hidden20", 7, 12, 20, init_states=True)
lstm("lstm_batch1_bidirectional_hidden36", 6, 10, 36, bidirectional=True)
