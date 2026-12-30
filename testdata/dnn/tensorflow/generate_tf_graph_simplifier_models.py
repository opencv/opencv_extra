#!/usr/bin/env python3
# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.

"""Generate the graph_simplifier_*_net.pb models for test_tf_importer.cpp.

The nodes are written as NodeDef messages, because TensorFlow refuses to build
the malformed graphs. Requires TensorFlow 2. Run in testdata/dnn/tensorflow.
"""

import numpy as np
import tensorflow as tf

AttrValue = tf.compat.v1.AttrValue
F32, F64, I32 = tf.float32, tf.float64, tf.int32


def node(name, op, inputs=(), **attrs):
    result = tf.compat.v1.NodeDef(name=name, op=op, input=inputs)
    for key, value in attrs.items():
        if isinstance(value, tf.DType):
            value = AttrValue(type=value.as_datatype_enum)
        result.attr[key].CopyFrom(value)
    return result


def const(name, values, dtype, cut=0):
    """Const that keeps its value in tensor_content, without the last `cut` bytes."""
    values = np.array(values, dtype.as_numpy_dtype)
    tensor = tf.make_tensor_proto(values)
    for field in ("half_val", "float_val", "double_val", "int_val"):
        tensor.ClearField(field)
    data = values.tobytes()
    tensor.tensor_content = data[:len(data) - cut]
    return node(name, "Const", dtype=dtype, value=AttrValue(tensor=tensor))


def const_without_value(name, dtype):
    return node(name, "Const", dtype=dtype)


def save(name, *nodes):
    graph = tf.compat.v1.GraphDef(node=nodes)
    with open("graph_simplifier_%s_net.pb" % name, "wb") as f:
        f.write(graph.SerializeToString(deterministic=True))


def placeholder(name="x", dtype=F32):
    return node(name, "Placeholder", dtype=dtype)


def dim_slice(name, dim):
    """Takes one dimension of the node "shape", like tf.shape(x)[dim]."""
    return [const(name + "/begin", [dim], I32),
            const(name + "/end", [dim + 1], I32),
            const(name + "/strides", [1], I32),
            node(name, "StridedSlice", ["shape", name + "/begin", name + "/end", name + "/strides"],
                 T=I32, Index=I32, shrink_axis_mask=AttrValue(i=1))]


### Identity and Switch ########################################################
save("identity_chain",
     placeholder(),
     node("id1", "Identity", ["x"], T=F32),
     node("id2", "Identity", ["id1:0"], T=F32),
     node("relu", "Relu", ["id2:0", "^id2:0"], T=F32))

# A control input must not become the second input of Add.
save("identity_control_input",
     placeholder(),
     node("id", "Identity", ["x"], T=F32),
     node("sum", "Add", ["x", "^id"], T=F32))

switch = [placeholder(),
          placeholder("training", tf.bool),
          node("switch", "Switch", ["x", "training"], T=F32),
          node("noop", "NoOp", ["^x:0"])]
save("switch", *switch, node("sum", "Add", ["switch", "switch:0"], T=F32))
save("switch_control_input", *switch, node("sum", "Add", ["x", "^switch:0"], T=F32))


### tensor_content with an incomplete last element #############################
def bias_add(bias):
    return [placeholder(), bias, node("sum", "BiasAdd", ["x", "bias"], T=F32)]


save("float_content_size", *bias_add(const("bias", [1, 1], F32, cut=2)))
save("half_content_size", *bias_add(const("bias", [1, 1], tf.half, cut=1)))


### Reshape from Keras #########################################################
def reshape_keras(dim):
    return [placeholder(),
            node("id", "Identity", ["x"], T=F32),
            node("relu", "Relu", ["x", "^id"], T=F32),
            node("shape", "Shape", ["relu"], T=F32),
            *dim_slice("batch", 0),
            dim,
            const("dim2", 1, I32),
            const("dim3", 3, I32),
            node("pack", "Pack", ["batch", "dim1", "dim2", "dim3"], T=I32, N=AttrValue(i=4)),
            node("reshape", "Reshape", ["relu", "pack"], T=F32)]


save("reshape_keras", *reshape_keras(const("dim1", 2, I32)))
save("reshape_keras_no_value", *reshape_keras(const_without_value("dim1", I32)))
save("reshape_keras_two_values", *reshape_keras(const("dim1", [2, 2], I32)))
save("reshape_keras_float", *reshape_keras(const("dim1", 2, F32)))


### ResizeBilinear by a factor #################################################
def resize_down(factor):
    nodes = [placeholder(), node("shape", "Shape", ["x"], T=F32)]
    for dim, name in ((1, "height"), (2, "width")):
        nodes += dim_slice(name, dim)
        nodes += [node(name + "/float", "Cast", [name], SrcT=I32, DstT=F64),
                  factor(name + "/factor"),
                  node(name + "/div", "RealDiv", [name + "/float", name + "/factor"], T=F64),
                  node(name + "/int", "Cast", [name + "/div"], SrcT=F64, DstT=I32)]
    return nodes + [node("size", "Pack", ["height/int", "width/int"], T=I32, N=AttrValue(i=2)),
                    node("resize", "ResizeBilinear", ["x", "size"], T=F32)]


save("resize_down", *resize_down(lambda name: const(name, 2, F64)))
save("resize_down_no_value", *resize_down(lambda name: const_without_value(name, F64)))
save("resize_down_two_values", *resize_down(lambda name: const(name, [2, 2], F64)))
save("resize_down_float", *resize_down(lambda name: const(name, 2, F32)))
save("double_content_size", *resize_down(lambda name: const(name, [2, 2], F64, cut=4)))


### Maximum(Minimum(Relu(x), max), min) ########################################
def relu_clip(max_value, min_value):
    return [placeholder(),
            node("relu", "Relu", ["x"], T=F32),
            max_value,
            min_value,
            node("minimum", "Minimum", ["relu", "max"], T=F32),
            node("maximum", "Maximum", ["minimum", "min"], T=F32)]


six = const("max", 6, F32)
save("relu6_min_one", *relu_clip(six, const("min", 1, F32)))
save("relu6_min_two_values", *relu_clip(six, const("min", [0, 1], F32)))
save("relu6_min_double", *relu_clip(six, const("min", 0, F64)))
save("relu6_max_no_value", *relu_clip(const_without_value("max", F32), const("min", 0, F32)))
