"""Qdq operator fixtures built with torq.testing.onnx_builder."""

from functools import partial

import numpy as np

from torq.testing.onnx_builder import F32, I8, OnnxGraph

KIND = "onnx"


# int8 quantization parameters (scale, zero point) of the MobileNet QDQ mul.
_X = (0.00784313678741455, -1)
_Y = (0.007843135856091976, 0)
_OUT = (0.007838194258511066, -1)


def _qdq_mul(g, a, b, shape, *, annotate=False):
    """Quantized Mul of two int8 operands, each given as (tensor, (scale, zero point)).

    annotate declares the f32 types of the intermediates.
    """
    def types(x_shape):
        return {"dtype": F32, "shape": x_shape} if annotate else {}

    (a, a_q), (b, b_q) = a, b
    product = g.op("Mul", g.dequantize(a, *a_q, **types(a.shape)),
                   g.dequantize(b, *b_q, **types(b.shape)), **types(shape))
    return g.export(g.quantize(product, *_OUT, dtype=I8, shape=shape))


def make_qdq_mul():
    g = OnnxGraph(opset=17)
    shape = [1, 32, 112, 112]
    x = g.input("input_0", I8, shape)
    y = g.input("input_1", I8, shape)
    return _qdq_mul(g, (y, _Y), (x, _X), shape)


def make_qdq_mul_broadcast_const_scale_1ch_remainder():
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=17)
    shape = [1, 9, 112, 112]
    x = g.input("x", I8, shape)
    y = g.const(rng.integers(-50, 7, [1, 9, 1, 1], dtype=np.int8), I8)
    return _qdq_mul(g, (x, _X), (y, _Y), shape)


def make_qdq_mul_scalar_const():
    g = OnnxGraph(opset=17)
    shape = [1, 32, 112, 112]
    x = g.input("x", I8, shape)
    return _qdq_mul(g, (x, _X), (g.const(37, I8), _Y), shape)


def make_qdq_sigmoid():
    g = OnnxGraph(opset=17)
    x = g.input("x", I8, [1, 32, 112, 112])
    sigmoid = g.op("Sigmoid", g.dequantize(x, 0.007843135856091976, 0))
    return g.export(g.quantize(sigmoid, 0.0028668963350355625, -128, dtype=I8,
                               shape=[1, 32, 112, 112]))


def _qdq_unary(op, x_q, out_q, shape, **attrs):
    """A QDQ unary op of an int8 tensor: dequantize, op in f32, quantize to int8."""
    g = OnnxGraph(opset=17)
    x = g.input("x", I8, shape)
    y = g.op(op, g.dequantize(x, *x_q), **attrs)
    return g.export(g.quantize(y, *out_q, dtype=I8, shape=shape))


def make_qdq_tanh():
    return _qdq_unary("Tanh", (0.03125, 3), (0.0078125, 0), [1, 16, 32, 32])


def make_qdq_elu():
    # ONNX lowers Elu to several float generics (max, min, exp, sub, add) between the
    # dequantize and the quantize, not to one.
    return _qdq_unary("Elu", (0.0205, 16), (0.0126, -53), [1, 16, 32, 32], alpha=1.0)


def make_qdq_elu_alpha():
    return _qdq_unary("Elu", (0.0205, -20), (0.0126, -20), [1, 64], alpha=0.5)


def make_qdq_tanh_sigmoid_shared_input():
    # One dequantized tensor read by two chains (as the cell state of an LSTM): each chain
    # becomes a table of the same int8 input.
    g = OnnxGraph(opset=17)
    shape = [1, 64]
    x = g.dequantize(g.input("x", I8, shape), 0.04970, -20)
    tanh = g.quantize(g.op("Tanh", x), 0.0078125, 0, dtype=I8, shape=shape)
    sigmoid = g.quantize(g.op("Sigmoid", x), 0.00390625, -128, dtype=I8, shape=shape)
    return g.export(tanh, sigmoid)


def _qdq_concat(inputs, out_q, axis):
    """QDQ Concat of int8 tensors, each given as (shape, (scale, zero point))."""
    g = OnnxGraph(opset=17)
    parts = [g.dequantize(g.input(f"x{i}", I8, shape), *q) for i, (shape, q) in enumerate(inputs)]
    shape = list(inputs[0][0])
    shape[axis] = sum(s[axis] for s, _ in inputs)
    y = g.op("Concat", *parts, axis=axis, dtype=F32, shape=shape)
    return g.export(g.quantize(y, *out_q, dtype=I8, shape=shape))


def make_qdq_concat():
    # As the output of an LSTM policy: actions, h and c of different scales; c has the scale
    # and zero point of the output (its requantization is the identity).
    out_q = (0.0497, -20)
    return _qdq_concat([([1, 12], (0.023, -41)), ([1, 64], (0.0069, 5)), ([1, 64], out_q)], out_q, 1)


def make_qdq_concat_tiled():
    return _qdq_concat([([1, 32, 56, 56], (0.0235, 3)), ([1, 48, 56, 56], (0.0412, -7))],
                       (0.0451, -2), 1)


def _qdq_concat_shared_dequant(c_q):
    # As the cell state c of an LSTM: c is dequantized once, and the dequantized value feeds a
    # Tanh and the output concat. c_q equal to the output scale and zero point makes the
    # requantization of c the identity.
    g = OnnxGraph(opset=17)
    out_q = (0.0497, -20)
    a = g.dequantize(g.input("a", I8, [1, 12]), 0.023, -41)
    c = g.dequantize(g.input("c", I8, [1, 64]), *c_q)
    tanh = g.quantize(g.op("Tanh", c), 0.0078125, 0, dtype=I8, shape=[1, 64])
    y = g.op("Concat", a, c, axis=1, dtype=F32, shape=[1, 76])
    return g.export(tanh, g.quantize(y, *out_q, dtype=I8, shape=[1, 76]))


def make_qdq_min_i8():
    g = OnnxGraph(opset=19)
    x = g.input("x", F32, [1, 64, 64])
    return g.export(g.qdq(x, 0.007843137718737125, -7, dtype=F32, shape=[1, 64, 64]))


def make_qdq_mul_broadcast_const_scale():
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=17)
    shape = [1, 32, 112, 112]
    x = g.input("x", I8, shape)
    y = g.const(rng.integers(-50, 49, [1, 32, 1, 1], dtype=np.int8), I8)
    return _qdq_mul(g, (x, _X), (y, _Y), shape, annotate=True)


def make_qdq_mul_broadcast():
    g = OnnxGraph(opset=17)
    shape = [1, 32, 112, 112]
    x = g.input("x", I8, shape)
    y = g.input("y", I8, [1, 32, 1, 1])
    return _qdq_mul(g, (x, _X), (y, _Y), shape, annotate=True)


CASES = {
    "qdq-mul-broadcast-const-scale": make_qdq_mul_broadcast_const_scale,
    "qdq-mul-broadcast": make_qdq_mul_broadcast,
    "qdq-mul": make_qdq_mul,
    "qdq-mul-broadcast-const-scale-1ch-remainder": make_qdq_mul_broadcast_const_scale_1ch_remainder,
    "qdq-mul-scalar-const": make_qdq_mul_scalar_const,
    "qdq-sigmoid": make_qdq_sigmoid,
    "qdq-tanh": make_qdq_tanh,
    "qdq-elu": make_qdq_elu,
    "qdq-elu-alpha": make_qdq_elu_alpha,
    "qdq-tanh-sigmoid-shared-input": make_qdq_tanh_sigmoid_shared_input,
    "qdq-concat": make_qdq_concat,
    "qdq-concat-tiled": make_qdq_concat_tiled,
    "qdq-concat-shared-dequant": partial(_qdq_concat_shared_dequant, (0.0497, -20)),
    "qdq-concat-shared-dequant-rescaled": partial(_qdq_concat_shared_dequant, (0.0313, 4)),
    "qdq_min_i8": make_qdq_min_i8,
}

CONFIG = {
    # int8 QDQ zero-point regression: the residual is bf16 MulOp rounding.
    "qdq_min_i8": {"comparison": {"fp_max_tol": 0.2, "allowed_wrong": 0.06}},
}
