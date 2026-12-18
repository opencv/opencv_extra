#!/usr/bin/env python3
# This file is part of OpenCV project.
# It is subject to the license terms in the LICENSE file found in the top-level directory
# of this distribution and at http://opencv.org/license.html.

"""Regenerate ONNX Pad validation test models in models/ without dependencies.

Run ``python3 testdata/dnn/onnx/generate_onnx_pad_bounds_models.py`` from
the opencv_extra root. ``--models DIR`` selects another output directory.
The encoder writes only the protobuf fields these small models need; field
numbers follow ONNX's ModelProto, GraphProto, NodeProto, AttributeProto,
TensorProto, and ValueInfoProto definitions.
"""

import argparse
import hashlib
import struct
from pathlib import Path

FLOAT = 1
INT8 = 3
INT32 = 6
INT64 = 7


def varint(value):
    if value < 0:
        value += 1 << 64
    out = bytearray()
    while value > 127:
        out.append((value & 0x7f) | 0x80)
        value >>= 7
    out.append(value)
    return bytes(out)


def vint(number, value):
    return varint(number << 3) + varint(value)


def data(number, value):
    if isinstance(value, str):
        value = value.encode('utf-8')
    return varint((number << 3) | 2) + varint(len(value)) + value


def tensor(name, dims, element_type, payload):
    # TensorProto: dims=1, data_type=2, name=8, raw_data=9.
    return (b''.join(vint(1, d) for d in dims)
            + vint(2, element_type) + data(8, name) + data(9, payload))


def value_info(name, element_type, dims):
    # ValueInfoProto -> TypeProto -> TypeProto.Tensor -> TensorShapeProto.
    shape = b''.join(data(1, vint(1, d)) for d in dims)
    tensor_type = vint(1, element_type) + data(2, shape)
    return data(1, name) + data(2, data(1, tensor_type))


def attr_string(name, value):
    # AttributeProto: name=1, s=4, type=20 (STRING=3).
    return data(1, name) + data(4, value) + vint(20, 3)


def attr_tensor(name, value):
    # AttributeProto: name=1, t=5, type=20 (TENSOR=4).
    return data(1, name) + data(5, value) + vint(20, 4)


def attr_ints(name, values):
    # AttributeProto: name=1, ints=8, type=20 (INTS=7).
    return data(1, name) + b''.join(vint(8, v) for v in values) + vint(20, 7)


def node(op_type, inputs, output, attrs=()):
    # NodeProto: input=1, output=2, op_type=4, attribute=5.
    return (b''.join(data(1, i) for i in inputs)
            + data(2, output) + data(4, op_type)
            + b''.join(data(5, a) for a in attrs))


def pad_node(inputs, output='out'):
    return node('Pad', inputs, output, [attr_string('mode', 'constant')])


def constant_node(tensor_proto):
    return node('Constant', [], 'cval', [attr_tensor('value', tensor_proto)])


def valid_pads():
    # Pads one element at the start of H and end of W on [1, 1, 2, 2] -> [1, 1, 3, 3].
    return tensor('pads', [8], INT64, struct.pack('<8q', 0, 0, 1, 0, 0, 0, 0, 1))


def pad_model(nodes, initializers, opset=11):
    # GraphProto: node=1, name=2, initializer=5, input=11, output=12.
    graph = (b''.join(data(1, n) for n in nodes)
             + data(2, 'pad')
             + b''.join(data(5, init) for init in initializers)
             + data(11, value_info('data', FLOAT, [1, 1, 2, 2]))
             + data(12, value_info('out', FLOAT, [1, 1, 3, 3])))
    # ModelProto: ir_version=1, graph=7, opset_import=8.
    return vint(1, 8) + data(7, graph) + data(8, vint(2, opset))


def float_pad(const_tensor):
    return pad_model([constant_node(const_tensor), pad_node(['data', 'pads', 'cval'])],
                     [valid_pads()])


def int8_pad(const_tensor):
    return pad_model(
        [node('QuantizeLinear', ['data', 'q_scale', 'q_zp'], 'q_data'),
         constant_node(const_tensor),
         pad_node(['q_data', 'pads', 'cval'], 'q_out'),
         node('DequantizeLinear', ['q_out', 'q_scale', 'q_zp'], 'out')],
        [tensor('q_scale', [], FLOAT, struct.pack('<f', 1.0)),
         tensor('q_zp', [], INT8, b'\x00'),
         valid_pads()])


def bad_pads_model(pads_tensor):
    return pad_model([pad_node(['data', 'pads'])], [pads_tensor])


def cases():
    # CV_MAX_DIM is 32 in OpenCV; 2 * CV_MAX_DIM + 2 = 66 exceeds the rank bound.
    oversized_pads = 66
    return [
        # Valid inputs
        ('pad_valid_float_const.onnx',
         'Float Pad with FLOAT scalar constant_value = 7.5',
         float_pad(tensor('', [], FLOAT, struct.pack('<f', 7.5)))),
        ('pad_valid_int64_const.onnx',
         'Float Pad with INT64 scalar constant_value = -3 (CV_32SC1 path)',
         float_pad(tensor('', [], INT64, struct.pack('<q', -3)))),
        ('pad_valid_two_inputs.onnx',
         'Float Pad with 2 inputs (constant_value absent, defaults to 0)',
         pad_model([pad_node(['data', 'pads'])], [valid_pads()])),
        ('pad_valid_omitted_const.onnx',
         'Float Pad with 3rd input omitted ("", defaults to 0)',
         pad_model([pad_node(['data', 'pads', ''])], [valid_pads()])),
        ('pad_valid_int8_const.onnx',
         'Quantized int8 Pad with INT8 scalar constant_value = 12',
         int8_pad(tensor('', [], INT8, struct.pack('<b', 12)))),

        # Invalid inputs: arity
        ('pad_invalid_zero_inputs.onnx',
         'Pad node with 0 inputs',
         pad_model([node('Pad', [], 'out',
                         [attr_string('mode', 'constant'),
                          attr_ints('pads', [0, 0, 1, 0, 0, 0, 0, 1])])],
                   [])),
        ('pad_invalid_four_inputs.onnx',
         'Opset-18 Pad node with 4 inputs (axes)',
         pad_model([node('Pad', ['data', 'pads', '', 'axes'], 'out',
                         [attr_string('mode', 'constant'),
                          attr_ints('pads', [0, 0, 1, 0, 0, 0, 0, 1])])],
                   [valid_pads(), tensor('axes', [1], INT64, struct.pack('<q', 2))],
                   opset=18)),

        # Invalid inputs: pads tensor
        ('pad_invalid_pads_empty.onnx',
         'Pad with empty pads tensor (no payload)',
         bad_pads_model(tensor('pads', [], INT64, b''))),
        ('pad_invalid_pads_type_int8.onnx',
         'Pad with INT8 pads tensor (triggers heap-buffer-overflow unpatched)',
         bad_pads_model(tensor('pads', [8], INT8, bytes([0, 0, 1, 0, 0, 0, 0, 1])))),
        ('pad_invalid_pads_2d.onnx',
         'Pad with 2D [2, 4] pads tensor',
         bad_pads_model(tensor('pads', [2, 4], INT64, struct.pack('<8q', *([0] * 8))))),
        ('pad_invalid_pads_odd_len.onnx',
         'Pad with odd-length [3] pads tensor',
         bad_pads_model(tensor('pads', [3], INT64, struct.pack('<3q', 0, 1, 0)))),
        ('pad_invalid_pads_oversized.onnx',
         'Pad with 66-element pads tensor (> 2 * CV_MAX_DIM)',
         bad_pads_model(tensor('pads', [oversized_pads], INT64,
                               struct.pack('<%dq' % oversized_pads, *([0] * oversized_pads))))),

        # Invalid inputs: constant_value tensor
        ('pad_invalid_const_empty.onnx',
         'Float Pad with empty FLOAT constant_value (null deref unpatched)',
         float_pad(tensor('', [], FLOAT, b''))),
        ('pad_invalid_const_multi_elem.onnx',
         'Float Pad with 2-element FLOAT constant_value',
         float_pad(tensor('', [2], FLOAT, struct.pack('<2f', 1.0, 2.0)))),
        ('pad_invalid_const_int8_on_float.onnx',
         'Float Pad with 1-byte INT8 constant_value (4-byte OOB read unpatched)',
         float_pad(tensor('', [], INT8, struct.pack('<b', 5)))),
        ('pad_invalid_const_int32_multi_elem.onnx',
         'Float Pad with 2-element INT32 constant_value (CV_32SC1 scalar check)',
         float_pad(tensor('', [2], INT32, struct.pack('<2i', 1, 2)))),
        ('pad_invalid_int8_const_empty.onnx',
         'Int8 Pad with empty INT8 constant_value (null deref unpatched)',
         int8_pad(tensor('', [], INT8, b''))),
        ('pad_invalid_int8_const_float_type.onnx',
         'Int8 Pad with FLOAT constant_value (CV_8S scalar type check)',
         int8_pad(tensor('', [], FLOAT, struct.pack('<f', 1.0)))),
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--models', type=Path, default=Path(__file__).resolve().with_name('models'))
    args = parser.parse_args()
    args.models.mkdir(parents=True, exist_ok=True)
    for filename, _, blob in cases():
        (args.models / filename).write_bytes(blob)
        print('%s  %s' % (hashlib.sha256(blob).hexdigest(), filename))


if __name__ == '__main__':
    main()
