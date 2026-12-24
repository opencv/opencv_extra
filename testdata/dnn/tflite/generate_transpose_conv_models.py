# Generates TFLite models with TRANSPOSE_CONV: two valid ones with reference outputs and
# transpose_conv_invalid_*.tflite, which the importer must reject. Requires TensorFlow 2.x.
import copy
import numpy as np
import tensorflow as tf
from tensorflow.lite.python import schema_py_generated as schema
from tensorflow.lite.tools import flatbuffer_utils

rng = np.random.default_rng(0)
inp = rng.standard_normal((1, 3, 4, 2), dtype=np.float32)


# Converts a transposed convolution with a 3x2 kernel, strides (2, 3) and 5 output channels.
def convert(padding, output_shape):
    weights = tf.constant(rng.standard_normal((3, 2, 5, 2), dtype=np.float32))
    bias = tf.constant(rng.standard_normal(5, dtype=np.float32))

    @tf.function(input_signature=[tf.TensorSpec(inp.shape, tf.float32)])
    def transpose_conv(x):
        return tf.nn.conv2d_transpose(x, weights, output_shape, (2, 3), padding) + bias

    converter = tf.lite.TFLiteConverter.from_concrete_functions([transpose_conv.get_concrete_function()])
    return flatbuffer_utils.convert_bytearray_to_object(converter.convert())


# Writes the model, its input and the output of the TFLite interpreter, both as NCHW.
def save(model, name):
    flatbuffer_utils.write_model(model, f'{name}.tflite')
    interpreter = tf.lite.Interpreter(f'{name}.tflite')
    interpreter.allocate_tensors()
    interpreter.set_tensor(interpreter.get_input_details()[0]['index'], inp)
    interpreter.invoke()
    out = interpreter.get_tensor(interpreter.get_output_details()[0]['index'])
    np.save(f'{name}_inp.npy', inp.transpose(0, 3, 1, 2).copy())
    np.save(f'{name}_out_Identity.npy', out.transpose(0, 3, 1, 2).copy())


# An index of -1 means that the input is omitted. Only the bias (input 3) is optional.
def set_input(op, i, index=-1):
    op.inputs = [*op.inputs[:i], index, *op.inputs[i + 1:]]


no_bias = convert('VALID', [1, 7, 11, 5])
set_input(no_bias.subgraphs[0].operators[0], 3)
save(no_bias, 'transpose_conv_no_bias')

valid = convert('SAME', [1, 6, 11, 5])
save(valid, 'transpose_conv')


# Applies edit(op, filter, bias, output) to a copy of the valid model. Tensor data is not changed.
def save_invalid(name, edit):
    model = copy.deepcopy(valid)
    graph = model.subgraphs[0]
    op = graph.operators[0]
    edit(op, graph.tensors[op.inputs[1]], graph.tensors[op.inputs[3]], graph.tensors[op.outputs[0]])
    flatbuffer_utils.write_model(model, f'transpose_conv_invalid_{name}.tflite')


def set_fields(obj, **fields):
    for name, value in fields.items():
        setattr(obj, name, value)


save_invalid('stride_w', lambda op, filt, bias, out: set_fields(op.builtinOptions, strideW=0))
save_invalid('stride_h', lambda op, filt, bias, out: set_fields(op.builtinOptions, strideH=0))
save_invalid('num_inputs', lambda op, filt, bias, out: set_fields(op, inputs=op.inputs[:2]))
save_invalid('excess_inputs', lambda op, filt, bias, out: set_fields(op, inputs=[*op.inputs, op.inputs[3]]))
save_invalid('excess_outputs', lambda op, filt, bias, out: set_fields(op, outputs=[*op.outputs, op.outputs[0]]))
# With an INT8 output the importer also reads the quantization parameters of input 0.
save_invalid('omitted_output_shape', lambda op, filt, bias, out: (
    set_input(op, 0), set_fields(out, type=schema.TensorType.INT8)))
save_invalid('omitted_filter', lambda op, filt, bias, out: set_input(op, 1))
save_invalid('omitted_input', lambda op, filt, bias, out: set_input(op, 2))
# Indices next to the valid range of the tensor table.
save_invalid('index_below_range', lambda op, filt, bias, out: set_input(op, 0, -2))
save_invalid('index_above_range', lambda op, filt, bias, out: set_input(op, 0, len(valid.subgraphs[0].tensors)))
save_invalid('filter_dims', lambda op, filt, bias, out: set_fields(filt, shape=[5, 3, 2, 2, 0]))
save_invalid('no_output_shape', lambda op, filt, bias, out: set_fields(out, shape=None))
save_invalid('output_dims', lambda op, filt, bias, out: set_fields(out, shape=[1, 6]))
save_invalid('output_height', lambda op, filt, bias, out: set_fields(out, shape=[1, -1, 11, 5]))
save_invalid('output_width', lambda op, filt, bias, out: set_fields(out, shape=[1, 6, 0, 5]))
save_invalid('bias_int8', lambda op, filt, bias, out: set_fields(bias, type=schema.TensorType.INT8))
save_invalid('bias_float16', lambda op, filt, bias, out: set_fields(bias, type=schema.TensorType.FLOAT16))
save_invalid('bias_size', lambda op, filt, bias, out: set_fields(bias, shape=[1]))
