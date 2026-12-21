"""Conv operator fixtures built with torq.testing.onnx_builder."""

from functools import partial

import numpy as np

from torq.testing.onnx_builder import BF16, F32, I8, I32, I64, OnnxGraph

KIND = "onnx"


def _dequantized(g, values, scale, zero_point=0):
    """DequantizeLinear of constant int8 weights or int32 bias (zero point of the same type)."""
    dtype = I32 if values.dtype == np.int32 else I8
    return g.dequantize(g.const(values, dtype), scale, zero_point, zp_dtype=dtype)


def _make_qdq_conv1d(
    *,
    quantized_weights_shape,
    channels=64,
    length=6401,
    output_zero_point_value=-7,
    output_scale_value=0.014526698738336563,
    weight_scale_value=0.000876599398907274,
    quantized_weights_low=-119,
    quantized_weights_high=128,
    quantized_bias_low=-7386,
    quantized_bias_high=6499,
    bias_scale_value=6.875288363517029e-06,
    **attrs
):
    """A QDQ conv1d, run as a 1xW conv2d between reshapes."""
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=19)
    x = g.input("x", F32, [1, channels, length])
    weights = _dequantized(
        g,
        rng.integers(quantized_weights_low, quantized_weights_high, quantized_weights_shape,
                     dtype=np.int8),
        weight_scale_value,
    )
    bias = _dequantized(
        g,
        rng.integers(quantized_bias_low, quantized_bias_high, [channels], dtype=np.int32),
        g.const([bias_scale_value], F32),
    )
    x = g.op("Reshape", x, g.const([1, channels, 1, length], I64))
    y = g.op("Conv", g.qdq(x, 0.007843135856091976, 0), weights, bias, **attrs)
    y = g.qdq(y, output_scale_value, output_zero_point_value)
    shape = [1, channels, length]
    return g.export(g.op("Reshape", y, g.const(shape, I64), dtype=F32, shape=shape))


def _make_conv(
    input_shape,
    weight_shape,
    output_shape,
    *,
    weight_range=None,
    weight_value=None,
    bias_range=None,
    bias_value=None,
    bias_first=False,
    activation=None,
    op="Conv",
    opset=22,
    **attrs
):
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset)
    x = g.input("x", BF16, input_shape)
    channels = [output_shape[1]]
    # Preserve RNG order for cases whose original graph initialized bias first.
    bias = rng.uniform(*bias_range, channels) if bias_first else None
    if weight_range is not None:
        weights = rng.uniform(*weight_range, weight_shape)
    else:
        weights = np.full(weight_shape, weight_value)
    if bias is None and bias_range is not None:
        bias = rng.uniform(*bias_range, channels)
    elif bias is None and bias_value is not None:
        bias = np.full(channels, bias_value)
    inputs = [x, g.const(weights, BF16)] + ([] if bias is None else [g.const(bias, BF16)])
    output = {"dtype": BF16, "shape": output_shape}
    if activation is None:
        return g.export(g.op(op, *inputs, **attrs, **output))
    y = g.op(op, *inputs, **attrs)
    if activation == "relu":
        y = g.op("Relu", y, **output)
    elif activation == "clip":
        y = g.op("Clip", y, g.const(0.0, BF16), g.const(6.0, BF16), **output)
    elif activation == "clip_constants":  # Clip bounds from Constant nodes
        bounds = [g.op("Constant", value=g.const(v, BF16, name="value")) for v in (0.0, 6.0)]
        y = g.op("Clip", y, *bounds, **output)
    return g.export(y)


def make_conv_izp_i8():
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=19)
    x = g.input("x", F32, [1, 4, 1, 16])
    weights = _dequantized(g, rng.integers(1, 10, [4, 4, 1, 3], dtype=np.int8),
                           0.014546649530529976)
    bias = _dequantized(g, np.array([1, 3, 5, 7], dtype=np.int32), 0.00011364569945726544)
    y = g.op("Conv", g.qdq(x, 0.0078125, -23), weights, bias, dilations=[1, 1], group=1,
             kernel_shape=[1, 3], pads=[0, 1, 0, 1], strides=[1, 1])
    return g.export(g.qdq(y, 0.014546649530529976, 0, dtype=F32, shape=[1, 4, 1, 16]))


def _make_conv_relu_conv(
    *,
    convolved_shape,
    output_shape,
    weights1_shape,
    input_shape=(1, 8, 8, 40),
    consumer_group=1,
    consumer_pads=(1, 1, 1, 1),
    weights1_low=-0.38671875,
    weights1_high=0.439453125,
    bias1_low=-0.04541015625,
    bias1_high=0.203125,
    weights2_low=-0.3515625,
    weights2_high=0.33203125,
    bias2_low=-0.10107421875,
    bias2_high=0.0947265625,
    **attrs
):
    """Conv (attrs) -> Relu -> 3x3 stride-2 Conv (consumer_group, consumer_pads)."""
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=22)
    x = g.input("x", BF16, input_shape)
    weights1 = g.const(rng.uniform(weights1_low, weights1_high, weights1_shape), BF16)
    bias1 = g.const(rng.uniform(bias1_low, bias1_high, [8]), BF16)
    weights2 = g.const(
        rng.uniform(weights2_low, weights2_high, [8, 8 // consumer_group, 3, 3]), BF16
    )
    bias2 = g.const(rng.uniform(bias2_low, bias2_high, [8]), BF16)
    y = g.op("Conv", x, weights1, bias1, dtype=BF16, shape=convolved_shape, **attrs)
    y = g.op("Relu", y, dtype=BF16, shape=convolved_shape)
    y = g.op("Conv", y, weights2, bias2, auto_pad="NOTSET", dilations=[1, 1],
             group=consumer_group, kernel_shape=[3, 3], pads=list(consumer_pads), strides=[2, 2],
             dtype=BF16, shape=output_shape)
    return g.export(y)


def make_depthwise_conv1d_bf16_c64_w32():
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=22)
    shape = [1, 64, 32]
    x = g.input("x", BF16, shape)
    bias = g.const(rng.uniform(-1.0390625, 1.3046875, [64]), BF16)
    weights = g.const(rng.uniform(-2.671875, 2.359375, [64, 1, 3]), BF16)
    y = g.op("Conv", x, weights, bias, dilations=[1], group=64, kernel_shape=[3], pads=[1, 1],
             strides=[1], dtype=BF16, shape=shape)
    return g.export(g.op("Clip", y, g.const(0.0, BF16), g.const(6.0, BF16), dtype=BF16,
                         shape=shape))


def _make_qdq_depthwise_conv1d(channels=8, length=100, kernel=3, dilation=1, same=True):
    """An int8 QDQ depthwise Conv1d (rank 3), which torch-mlir lifts to a 2-D conv with the length
    on H. With SAME padding the pad comes before the lift; without, the input is expanded from
    rank 3."""
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=19)
    x = g.input("x", F32, [1, channels, length])
    weights = _dequantized(g, rng.integers(-127, 128, [channels, 1, kernel], dtype=np.int8), 0.01)
    bias = _dequantized(g, rng.integers(-2000, 2000, [channels], dtype=np.int32),
                        g.const([0.01 * 0.0078125], F32))
    pad = (kernel - 1) * dilation // 2 if same else 0
    y = g.op("Conv", g.qdq(x, 0.0078125, 3), weights, bias, dilations=[dilation], group=channels,
             kernel_shape=[kernel], pads=[pad, pad], strides=[1])
    out_length = length + 2 * pad - (kernel - 1) * dilation
    return g.export(g.qdq(y, 0.03, -2, dtype=F32, shape=[1, channels, out_length]))


def _make_qdq_depthwise_conv_row(channels=8, length=100, kernel=3, dilation=4):
    """An int8 QDQ depthwise conv along one row ([1, C, 1, L]) with SAME padding."""
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=19)
    x = g.input("x", F32, [1, channels, 1, length])
    weights = _dequantized(g, rng.integers(-127, 128, [channels, 1, 1, kernel], dtype=np.int8),
                           0.01)
    bias = _dequantized(g, rng.integers(-2000, 2000, [channels], dtype=np.int32),
                        g.const([0.01 * 0.0078125], F32))
    pad = (kernel - 1) * dilation // 2
    y = g.op("Conv", g.qdq(x, 0.0078125, 3), weights, bias, dilations=[1, dilation],
             group=channels, kernel_shape=[1, kernel], pads=[0, pad, 0, pad], strides=[1, 1])
    return g.export(g.qdq(y, 0.03, -2, dtype=F32, shape=[1, channels, 1, length]))


def _make_qdq_dilated_conv2d(channels=8, size=20, kernel=3, dilation=4, depthwise=False,
                             same=True):
    """An int8 QDQ conv2d, or depthwise conv2d, with a dilation in both spatial dims, on int8
    data."""
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=19)
    x = g.input("x", I8, [1, channels, size, size])
    weight_shape = [channels, 1 if depthwise else channels, kernel, kernel]
    weights = _dequantized(g, rng.integers(-127, 128, weight_shape, dtype=np.int8), 0.01)
    bias = _dequantized(g, rng.integers(-2000, 2000, [channels], dtype=np.int32),
                        g.const([0.01 * 0.0078125], F32))
    pad = (kernel - 1) * dilation // 2 if same else 0
    y = g.op("Conv", g.dequantize(x, 0.0078125, 3), weights, bias, dilations=[dilation, dilation],
             group=channels if depthwise else 1, kernel_shape=[kernel, kernel], pads=[pad] * 4,
             strides=[1, 1])
    out = size + 2 * pad - (kernel - 1) * dilation
    return g.export(g.quantize(y, 0.03 if depthwise else 0.06, -2, dtype=I8,
                               shape=[1, channels, out, out]))


def make_convtranspose1d_s2_crop_bf16():
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=22)
    x = g.input("x", BF16, [1, 1, 128])
    weights = g.const(rng.uniform(0.5234375, 2.5, [1, 1, 3]), BF16)
    y = g.op("ConvTranspose", x, weights, g.const([-6.75], BF16), dilations=[1], group=1,
             kernel_shape=[3], pads=[0, 0], strides=[2])
    crop = g.op("Slice", y, g.const([0, 0, 0], I64), g.const([1, 1, 256], I64), dtype=BF16,
                shape=[1, 1, 256])
    return g.export(crop)


def make_qdq_conv2d():
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=18)
    x = g.input("x", I8, [1, 3, 224, 224])
    weights = _dequantized(g, rng.integers(-127, 102, [64, 3, 7, 7], dtype=np.int8),
                           0.022440632805228233)
    bias = _dequantized(g, rng.integers(-30607, 25279, [64], dtype=np.int32),
                        g.const([0.00017600483261048794], F32))
    y = g.op("Conv", g.dequantize(x, 0.007843131199479103, -1), weights, bias,
             dilations=[1, 1], group=1, kernel_shape=[7, 7], pads=[3, 3, 3, 3], strides=[2, 2])
    return g.export(g.quantize(y, 0.13208869099617004, -22, dtype=I8, shape=[1, 64, 112, 112]))


def make_conv_qdq_sliced_remainder_i8():
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=19)
    x = g.input("x", F32, [1, 16, 12, 12])
    weights = _dequantized(g, rng.integers(-7, 8, [20, 16, 3, 3], dtype=np.int8),
                           0.014546649530529976)
    bias = _dequantized(g, rng.integers(-50, 48, [20], dtype=np.int32), 0.00011364569945726544)
    y = g.op("Conv", g.qdq(x, 0.0078125, -23), weights, bias, dilations=[1, 1], group=1,
             kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1])
    return g.export(g.qdq(y, 0.0625, 0, dtype=F32, shape=[1, 20, 12, 12]))


def make_conv2d_bf16_chain_k5s2_k3s2_k3s2():
    """5x5 then two 3x3 stride-2 SAME convs with Relu, tiled and fused on 32x240x320."""
    rng = np.random.default_rng(0)
    g = OnnxGraph(22)
    y = g.input("x", BF16, [1, 32, 240, 320])
    for i, (k, out_hw) in enumerate([(5, [120, 160]), (3, [60, 80]), (3, [30, 40])]):
        weights = g.const(rng.uniform(-0.1, 0.1, [32, 32, k, k]), BF16)
        bias = g.const(rng.uniform(-0.1, 0.1, [32]), BF16)
        y = g.op("Conv", y, weights, bias, auto_pad="NOTSET", dilations=[1, 1], group=1,
                 kernel_shape=[k, k], pads=[k // 2] * 4, strides=[2, 2], dtype=BF16,
                 shape=[1, 32, *out_hw])
        if i < 2:
            y = g.op("Relu", y, dtype=BF16, shape=[1, 32, *out_hw])
    return g.export(y)


def _make_f32_conv_add(addend_shape, channels=4, height=6, width=8):
    """An f32 3x3 SAME conv with a bias, then Add of a constant, for --torq-convert-dtypes."""
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=22)
    shape = [1, channels, height, width]
    x = g.input("x", F32, shape)
    weights = rng.uniform(-0.5, 0.5, [channels, channels, 3, 3])
    bias = rng.uniform(-1, 1, [channels])
    y = g.op("Conv", x, g.const(weights, F32), g.const(bias, F32), dilations=[1, 1], group=1,
             kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1])
    addend = g.const(rng.uniform(-2, 2, addend_shape), F32)
    return g.export(g.op("Add", y, addend, dtype=F32, shape=shape))


# Weights per channel of the 2-channel depthwise convs, from the tosa_ops MLIR files they replace
# (dw_16x16-bf16 and dw_f5_16x16-bf16)
_DW_3X3_WEIGHTS = [[[15, 18, 12], [14, 9, 8], [16, 11, 19.25]],
                   [[7, 8, 8.5], [4, 9, 6], [9.5, 6, 7]]]
_DW_5X5_WEIGHTS = [[[15, 18, 12, 15, 17], [14, 9, 10, 2, 8], [16, 11, 19.25, 16, 1],
                    [15, 18, 12, 5, 17], [15, 18, 12, 10, 17]],
                   [[7, 8, 8.5, 18, 12.5], [4, 9, 9, 4.5, 6], [9.5, 6, 7, 6, 3.5],
                    [7, 8, 8.5, 18, 1.5], [17, 8, 18.5, 18, 12.5]]]


def _make_depthwise_16x16(weights, channels):
    """A stride-1 SAME depthwise conv of a 16x16 frame, with the per-channel weights repeated
    over the channels and a bias of 11, 22, 33, ..."""
    g = OnnxGraph(opset=22)
    shape = [1, channels, 16, 16]
    k = len(weights[0])
    x = g.input("x", BF16, shape)
    w = np.resize(np.asarray(weights), (channels, k, k))[:, None]
    bias = 11 * np.arange(1, channels + 1)
    y = g.op("Conv", x, g.const(w, BF16), g.const(bias, BF16), dilations=[1, 1],
             group=channels, kernel_shape=[k, k], pads=[k // 2] * 4, strides=[1, 1], dtype=BF16,
             shape=shape)
    return g.export(y)


def _make_f32_conv_activation(activation, channels=16, width=64):
    """An f32 1x3 SAME conv with a bias, then Relu or Clip(-1, 1), for --torq-convert-dtypes."""
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=22)
    shape = [1, channels, 1, width]
    x = g.input("x", F32, shape)
    weights = rng.standard_normal([channels, channels, 1, 3]) / np.sqrt(channels * 3)
    bias = rng.standard_normal([channels]) * 0.5
    y = g.op("Conv", x, g.const(weights, F32), g.const(bias, F32), dilations=[1, 1], group=1,
             kernel_shape=[1, 3], pads=[0, 1, 0, 1], strides=[1, 1])
    if activation == "relu":
        return g.export(g.op("Relu", y, dtype=F32, shape=shape))
    return g.export(g.op("Clip", y, g.const(-1.0, F32), g.const(1.0, F32), dtype=F32, shape=shape))


# Conv attributes as the original models spelled them out.
_CONV_3X3_ATTRS = {"auto_pad": "NOTSET", "dilations": [1, 1], "kernel_shape": [3, 3],
               "pads": [1, 1, 1, 1]}

CASES = {
    "conv2d_bf16_8x8x3x3_s1_into_dw_s2_segment_output_8x7x40": partial(
        _make_conv_relu_conv, input_shape=[1, 8, 7, 40], convolved_shape=[1, 8, 7, 40],
        output_shape=[1, 8, 3, 20], weights1_shape=[8, 8, 3, 3], consumer_group=8,
        consumer_pads=[0, 0, 0, 1], **_CONV_3X3_ATTRS, group=1, strides=[1, 1],
    ),
    "conv2d_bf16_8x8x3x3_s1_into_dw_s2_valid_8x8x40": partial(
        _make_conv_relu_conv, input_shape=[1, 8, 8, 40], convolved_shape=[1, 8, 8, 40],
        output_shape=[1, 8, 3, 19], weights1_shape=[8, 8, 3, 3], consumer_group=8,
        consumer_pads=[0, 0, 0, 0], **_CONV_3X3_ATTRS, group=1, strides=[1, 1],
    ),
    "conv2d_bf16_8x8x3x3_s1_into_s2_segment_output_8x8x40": partial(
        _make_conv_relu_conv, convolved_shape=[1, 8, 8, 40], output_shape=[1, 8, 4, 20],
        weights1_shape=[8, 8, 3, 3], **_CONV_3X3_ATTRS, group=1, strides=[1, 1],
    ),
    "conv2d_bf16_8x8x3x3_s2_into_s2_segment_output_8x8x40": partial(
        _make_conv_relu_conv, convolved_shape=[1, 8, 4, 20], output_shape=[1, 8, 2, 10],
        weights1_shape=[8, 8, 3, 3], **_CONV_3X3_ATTRS, group=1, strides=[2, 2],
    ),
    "conv2d_bf16_8x4x3x3_stride2x2_pad1_4x513x1025": partial(
        _make_conv, [1, 4, 513, 1025], [8, 4, 3, 3], [1, 8, 257, 513], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[3, 3], pads=[1, 1, 1, 1],
        strides=[2, 2],
    ),
    "conv2d_bf16_16x3x3x3_stride2x2_pad1_3x241x320": partial(
        _make_conv, [1, 3, 241, 320], [16, 3, 3, 3], [1, 16, 121, 160], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[3, 3], pads=[1, 1, 1, 1],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x3x3_stride2x2_mixed_phase_pad_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 3, 3], [1, 8, 16, 16], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[3, 3], pads=[0, 1, 1, 0],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x3x5_stride2x2_pads1001_mixed_phase_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 3, 5], [1, 8, 16, 15], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[3, 5], pads=[1, 0, 0, 1],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x3x5_stride2x2_pads0111_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 3, 5], [1, 8, 16, 15], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[3, 5], pads=[0, 1, 1, 1],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x5x5_stride2x2_pads0011_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 5, 5], [1, 8, 15, 15], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[5, 5], pads=[0, 0, 1, 1],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x5x5_stride2x2_pads1111_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 5, 5], [1, 8, 15, 15], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[5, 5], pads=[1, 1, 1, 1],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x5x5_stride2x2_pads2111_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 5, 5], [1, 8, 16, 15], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[5, 5], pads=[2, 1, 1, 1],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x7x7_stride2x2_pads1122_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 7, 7], [1, 8, 15, 15], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[7, 7], pads=[1, 1, 2, 2],
        strides=[2, 2],
    ),
    "conv2d_bf16_chain_k5s2_k3s2_k3s2_32x240x320": make_conv2d_bf16_chain_k5s2_k3s2_k3s2,
    # f32 conv + Add of a constant, converted to bf16: the float fusion folds the constant into
    # the conv's bias only if it's the same along H and W (4x1x1); the others stay an add.
    "conv2d_f32_4x4x3x3_add_4x1x1_4x6x8": partial(_make_f32_conv_add, [4, 1, 1]),
    "conv2d_f32_4x4x3x3_add_1x4x6x8_4x6x8": partial(_make_f32_conv_add, [1, 4, 6, 8]),
    "conv2d_f32_4x4x3x3_add_1x1x6x8_4x6x8": partial(_make_f32_conv_add, [1, 1, 6, 8]),
    "conv2d_f32_4x4x3x3_add_8_4x6x8": partial(_make_f32_conv_add, [8]),
    "depthwise_conv2d_bf16_8x3x5_stride2x2_pads1001_mixed_phase_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 1, 3, 5], [1, 8, 16, 15], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[3, 5], pads=[1, 0, 0, 1],
        strides=[2, 2],
    ),
    "depthwise_conv2d_bf16_8x5x5_stride2x2_pads0011_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 1, 5, 5], [1, 8, 15, 15], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[5, 5], pads=[0, 0, 1, 1],
        strides=[2, 2],
    ),
    # Stride (2, 2) with a kernel of 1 on one axis or on both, which the compiler thins
    # (synaptics-torq/torq-compiler-dev#2890). The 1x3 depthwise conv is not thinned.
    "conv2d_bf16_8x8x1x3_stride2x2_pads0101_8x1x64": partial(
        _make_conv, [1, 8, 1, 64], [8, 8, 1, 3], [1, 8, 1, 32], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[1, 3], pads=[0, 1, 0, 1],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x1x3_stride2x2_pads0101_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 1, 3], [1, 8, 16, 16], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[1, 3], pads=[0, 1, 0, 1],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x1x3_stride2x2_pad0_8x31x31": partial(
        _make_conv, [1, 8, 31, 31], [8, 8, 1, 3], [1, 8, 16, 15], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[1, 3], pads=[0, 0, 0, 0],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x3x1_stride2x2_pads1010_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 3, 1], [1, 8, 16, 16], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[3, 1], pads=[1, 0, 1, 0],
        strides=[2, 2],
    ),
    "conv2d_bf16_8x8x3x1_stride2x2_pads1111_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 3, 1], [1, 8, 16, 17], weight_range=(-0.5, 0.5),
        bias_range=(-0.5, 0.5), auto_pad="NOTSET", dilations=[1, 1], group=1, kernel_shape=[3, 1],
        pads=[1, 1, 1, 1], strides=[2, 2],
    ),
    "depthwise_conv2d_bf16_8x3x1_stride2x2_pad0_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 1, 3, 1], [1, 8, 15, 16], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[3, 1], pads=[0, 0, 0, 0],
        strides=[2, 2],
    ),
    # The input does not fit in LRAM, so the conv is tiled by rows.
    "depthwise_conv2d_bf16_8x3x1_stride2x2_pad0_8x512x1024": partial(
        _make_conv, [1, 8, 512, 1024], [8, 1, 3, 1], [1, 8, 255, 512], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[3, 1], pads=[0, 0, 0, 0],
        strides=[2, 2],
    ),
    "depthwise_conv2d_bf16_8x3x1_stride2x2_pads1010_8x31x31": partial(
        _make_conv, [1, 8, 31, 31], [8, 1, 3, 1], [1, 8, 16, 16], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[3, 1], pads=[1, 0, 1, 0],
        strides=[2, 2],
    ),
    "depthwise_conv2d_bf16_8x1x3_stride2x2_pads0101_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 1, 1, 3], [1, 8, 16, 16], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[1, 3], pads=[0, 1, 0, 1],
        strides=[2, 2],
    ),
    "depthwise_conv2d_bf16_8x1x1_stride2x2_pad0_8x18x14": partial(
        _make_conv, [1, 8, 18, 14], [8, 1, 1, 1], [1, 8, 9, 7], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[1, 1], pads=[0, 0, 0, 0],
        strides=[2, 2],
    ),
    # Depthwise convs with one output on each strided axis: the stride has no effect, and the conv
    # runs with a stride of (1, 1) (synaptics-torq/torq-compiler-dev#1789). The first three are
    # the NNR 301 layers dw023, dw025 and dw026 of keras_ops in bf16: a W of 1 with a "same" pad.
    # The depthwise lowering also takes the fourth conv with its stride of (2, 2). The image of
    # the last two convs has one element that the conv does not read: in the border, and in the
    # input.
    "depthwise_conv2d_bf16_32x1x3_stride1x2_pads0101_32x128x1": partial(
        _make_conv, [1, 32, 128, 1], [32, 1, 1, 3], [1, 32, 128, 1], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=32, kernel_shape=[1, 3], pads=[0, 1, 0, 1],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_64x1x3_stride1x2_pads0101_64x64x1": partial(
        _make_conv, [1, 64, 64, 1], [64, 1, 1, 3], [1, 64, 64, 1], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=64, kernel_shape=[1, 3], pads=[0, 1, 0, 1],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_64x1x3_stride1x2_pads0101_64x32x1": partial(
        _make_conv, [1, 64, 32, 1], [64, 1, 1, 3], [1, 64, 32, 1], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=64, kernel_shape=[1, 3], pads=[0, 1, 0, 1],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x3x3_stride2x2_pad0_8x3x3": partial(
        _make_conv, [1, 8, 3, 3], [8, 1, 3, 3], [1, 8, 1, 1], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[3, 3], pads=[0, 0, 0, 0],
        strides=[2, 2],
    ),
    "depthwise_conv2d_bf16_8x1x3_stride1x2_pads0001_8x32x3": partial(
        _make_conv, [1, 8, 32, 3], [8, 1, 1, 3], [1, 8, 32, 1], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[1, 3], pads=[0, 0, 0, 1],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x1x3_stride1x2_pad0_8x32x4": partial(
        _make_conv, [1, 8, 32, 4], [8, 1, 1, 3], [1, 8, 32, 1], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[1, 3], pads=[0, 0, 0, 0],
        strides=[1, 2],
    ),
    # Stride (1, 2) depthwise convs with one output row: the H stride has no effect, so the
    # compiler rewrites them to stride (2, 2) to run on the slices. Covers 1xW, 3xW, H padding,
    # narrow (1x2, 3x1), dilated width 5, and the 1x7 and 7x3 kernel limits.
    "depthwise_conv2d_bf16_8x1x2_stride1x2_pads0001_8x1x33": partial(
        _make_conv, [1, 8, 1, 33], [8, 1, 1, 2], [1, 8, 1, 17], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[1, 2], pads=[0, 0, 0, 1],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x3x1_stride1x2_pad0_8x3x33": partial(
        _make_conv, [1, 8, 3, 33], [8, 1, 3, 1], [1, 8, 1, 17], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[3, 1], pads=[0, 0, 0, 0],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x1x3_stride1x2_pad0_8x1x33": partial(
        _make_conv, [1, 8, 1, 33], [8, 1, 1, 3], [1, 8, 1, 16], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[1, 3], pads=[0, 0, 0, 0],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x1x5_stride1x2_pads0202_8x1x33": partial(
        _make_conv, [1, 8, 1, 33], [8, 1, 1, 5], [1, 8, 1, 17], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[1, 5], pads=[0, 2, 0, 2],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x3x3_stride1x2_pads0101_8x3x33": partial(
        _make_conv, [1, 8, 3, 33], [8, 1, 3, 3], [1, 8, 1, 17], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[3, 3], pads=[0, 1, 0, 1],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x3x5_stride1x2_pads0202_8x3x33": partial(
        _make_conv, [1, 8, 3, 33], [8, 1, 3, 5], [1, 8, 1, 17], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[3, 5], pads=[0, 2, 0, 2],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x3x3_stride1x2_pads1111_8x1x33": partial(
        _make_conv, [1, 8, 1, 33], [8, 1, 3, 3], [1, 8, 1, 17], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[3, 3], pads=[1, 1, 1, 1],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x1x7_stride1x2_pads0303_8x1x33": partial(
        _make_conv, [1, 8, 1, 33], [8, 1, 1, 7], [1, 8, 1, 17], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[1, 7], pads=[0, 3, 0, 3],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x7x3_stride1x2_pads0101_8x7x33": partial(
        _make_conv, [1, 8, 7, 33], [8, 1, 7, 3], [1, 8, 1, 17], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[7, 3], pads=[0, 1, 0, 1],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x1x3_d1x2_stride1x2_pads0202_8x1x33": partial(
        _make_conv, [1, 8, 1, 33], [8, 1, 1, 3], [1, 8, 1, 17], weight_range=(-0.5, 0.5),
        auto_pad="NOTSET", dilations=[1, 2], group=8, kernel_shape=[1, 3], pads=[0, 2, 0, 2],
        strides=[1, 2],
    ),
    "encoder_bf16_layer_Conv_2-sim-sl2610-v1": partial(
        _make_conv, [1, 1, 80000], [288, 1, 127], [1, 288, 1249], weight_range=(-1.6875, 1.71875),
        auto_pad="NOTSET", dilations=[1], group=1, kernel_shape=[127], pads=[0, 0], strides=[64],
    ),
    "conv1d_295_qdq_tiled": partial(
        _make_qdq_conv1d, quantized_weights_shape=[64, 64, 1, 11],
        dilations=[1, 1], group=1, kernel_shape=[1, 11], pads=[0, 5, 0, 5], strides=[1, 1],
    ),
    "conv1d_307_qdq_tiled": partial(
        _make_qdq_conv1d,
        output_zero_point_value=0,
        output_scale_value=0.014546649530529976,
        weight_scale_value=0.0009804072324186563,
        quantized_weights_low=-127,
        quantized_weights_high=113,
        quantized_weights_shape=[64, 64, 1, 7],
        quantized_bias_low=-5937,
        quantized_bias_high=8256,
        bias_scale_value=7.689467565796804e-06,
        dilations=[1, 1], group=1, kernel_shape=[1, 7], pads=[0, 3, 0, 3], strides=[1, 1],
    ),
    # Quantized conv1ds with a kernel wider than 7 columns, SAME padding: they run on the
    # EasyKernel 1D valid path. k9 is a multiple of the ALU kernel width (3); k11 is not.
    "conv1d-qdq-wide-kernel-k9-8x100-i8": partial(
        _make_qdq_conv1d, channels=8, length=100, quantized_weights_low=-128,
        quantized_weights_shape=[8, 8, 1, 9], quantized_bias_low=-1833, quantized_bias_high=1288,
        dilations=[1, 1], group=1, kernel_shape=[1, 9], pads=[0, 4, 0, 4], strides=[1, 1],
    ),
    "conv1d-qdq-wide-kernel-k11-8x100-i8": partial(
        _make_qdq_conv1d, channels=8, length=100, quantized_weights_low=-128,
        quantized_weights_shape=[8, 8, 1, 11], quantized_bias_low=-1393, quantized_bias_high=2979,
        dilations=[1, 1], group=1, kernel_shape=[1, 11], pads=[0, 5, 0, 5], strides=[1, 1],
    ),
    # LinalgSlicing splits its 20 output channels over the two SL2610 slices: 16 in the
    # scf.forall and a peeled remainder of 4, with a nonzero input zero point.
    "conv-qdq-sliced-remainder-i8": make_conv_qdq_sliced_remainder_i8,
    "conv1d_matmul_bf16_bias": partial(
        _make_conv, [1, 3, 4], [2, 3, 1], [1, 2, 4], weight_range=(1.0, 6.0),
        bias_range=(1.0, 2.0),
        auto_pad="NOTSET", dilations=[1], group=1, kernel_shape=[1], pads=[0, 0], strides=[1],
    ),
    "conv1d_matmul_bf16_tile_and_fuse": partial(
        _make_conv, [1, 288, 207], [1152, 288, 1], [1, 1152, 207], weight_value=0.010009765625,
        auto_pad="NOTSET", dilations=[1], group=1, kernel_shape=[1], pads=[0, 0], strides=[1],
    ),
    "conv1d_nobias_clip_bf16_16x16x3_s3_16x64": partial(
        _make_conv, [1, 16, 64], [16, 16, 3], [1, 16, 22], weight_range=(-0.14453125, 0.14453125),
        activation="clip_constants",
        dilations=[1], group=1, kernel_shape=[3], pads=[1, 1], strides=[3],
    ),
    "conv2d-nchw-clip-bf16": partial(
        _make_conv, [1, 3, 224, 224], [32, 3, 3, 3], [1, 32, 112, 112],
        weight_range=(-4.875, 5.6875), bias_range=(-5.59375, 6.4375), activation="clip",
        auto_pad="NOTSET", dilations=[1, 1], group=1, pads=[1, 1, 1, 1], strides=[2, 2],
    ),
    "conv2d_clip_bf16_32x3x56x56_k3x3_s1_g1": partial(
        _make_conv, [1, 3, 56, 56], [32, 3, 3, 3], [1, 32, 56, 56],
        weight_range=(-4.875, 5.6875), bias_range=(-5.59375, 6.4375), activation="clip",
        auto_pad="NOTSET", dilations=[1, 1], group=1, pads=[1, 1, 1, 1], strides=[1, 1],
    ),
    "conv2d_clip_bf16_32x3x56x56_k3x3_s2_g1": partial(
        _make_conv, [1, 3, 56, 56], [32, 3, 3, 3], [1, 32, 28, 28],
        weight_range=(-4.875, 5.6875), bias_range=(-5.59375, 6.4375), activation="clip",
        auto_pad="NOTSET", dilations=[1, 1], group=1, pads=[1, 1, 1, 1], strides=[2, 2],
    ),
    "conv2d_dw_clip_bf16_32x112x112_k3x3_g32": partial(
        _make_conv, [1, 32, 112, 112], [32, 1, 3, 3], [1, 32, 112, 112],
        weight_range=(-7.59375, 7.96875), bias_range=(-0.9296875, 5.90625), activation="clip",
        auto_pad="NOTSET", dilations=[1, 1], group=32, pads=[1, 1, 1, 1], strides=[1, 1],
    ),
    "conv2d_nobias_clip_bf16_8x8x3x3_s1_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 3, 3], [1, 8, 32, 32],
        weight_range=(-0.3828125, 0.298828125), activation="clip_constants",
        **_CONV_3X3_ATTRS, group=1, strides=[1, 1],
    ),
    "conv2d_nobias_relu_bf16_8x8x3x3_s1_8x32x32": partial(
        _make_conv, [1, 8, 32, 32], [8, 8, 3, 3], [1, 8, 32, 32],
        weight_range=(-0.3828125, 0.298828125), activation="relu",
        **_CONV_3X3_ATTRS, group=1, strides=[1, 1],
    ),
    # The nonzero input zero point (si8 -23) must fold into the bias (the NSS does not subtract it).
    "conv_izp_i8": make_conv_izp_i8,
    "depthwise-conv1d-bf16-c464-k5": partial(
        _make_conv, [1, 464, 320], [464, 1, 5], [1, 464, 320], weight_value=0.30078125,
        bias_value=0.10009765625, opset=19,
        dilations=[1], group=464, kernel_shape=[5], pads=[2, 2], strides=[1],
    ),
    "depthwise-conv1d-bf16-c64-w32": make_depthwise_conv1d_bf16_c64_w32,
    # Int8 depthwise Conv1d on the NPU: padded, dilated (the 7-tap dilated kernel is the largest
    # the NPU takes), unpadded, and tiled on both chips.
    "depthwise_conv1d_qdq_8x3_8x100_i8": _make_qdq_depthwise_conv1d,
    "depthwise_conv1d_qdq_8x3_d3_8x100_i8": partial(_make_qdq_depthwise_conv1d, dilation=3),
    "depthwise_conv1d_qdq_8x3_valid_8x100_i8": partial(_make_qdq_depthwise_conv1d, same=False),
    "depthwise_conv1d_qdq_64x3_64x8000_i8": partial(
        _make_qdq_depthwise_conv1d, channels=64, length=8000,
    ),
    "depthwise_conv1d_qdq_64x3_valid_64x8000_i8": partial(
        _make_qdq_depthwise_conv1d, channels=64, length=8000, same=False,
    ),
    # An undilated bf16 1x9 depthwise conv whose channels are not whole blocks of 16 runs as an
    # H-live (9x1) conv, whose output is reshaped back to the one-row layout.
    "depthwise_conv2d_bf16_24x1x9_24x1x100": partial(
        _make_conv, [1, 24, 1, 100], [24, 1, 1, 9], [1, 24, 1, 100], weight_range=(-0.5, 0.5),
        bias_range=(-0.25, 0.25),
        dilations=[1, 1], group=24, kernel_shape=[1, 9], pads=[0, 4, 0, 4], strides=[1, 1],
    ),
    # Whole blocks of 16 channels run H-live too. On SR200 the 128x1000 output (250 KB) takes
    # most of the LRAM, so it is tiled.
    "depthwise_conv2d_bf16_32x1x9_32x1x100": partial(
        _make_conv, [1, 32, 1, 100], [32, 1, 1, 9], [1, 32, 1, 100], weight_range=(-0.5, 0.5),
        bias_range=(-0.25, 0.25),
        dilations=[1, 1], group=32, kernel_shape=[1, 9], pads=[0, 4, 0, 4], strides=[1, 1],
    ),
    "depthwise_conv2d_bf16_128x1x31_128x1x1000": partial(
        _make_conv, [1, 128, 1, 1000], [128, 1, 1, 31], [1, 128, 1, 1000],
        weight_range=(-0.5, 0.5), bias_range=(-0.25, 0.25),
        dilations=[1, 1], group=128, kernel_shape=[1, 31], pads=[0, 15, 0, 15], strides=[1, 1],
    ),
    # Depthwise convs whose dilated kernel ((3 - 1) * d + 1 taps) is wider than the NPU takes:
    # they run as a dilation-1 conv over the input cut into rows of d columns. A conv1d is lifted
    # to 2-D with the length on H; the 1xK conv2d has it on W. The 64x8000 ones are tiled.
    "depthwise_conv1d_qdq_8x3_d4_8x100_i8": partial(_make_qdq_depthwise_conv1d, dilation=4),
    "depthwise_conv2d_qdq_8x1x3_d1x4_8x1x100_i8": _make_qdq_depthwise_conv_row,
    "depthwise_conv1d_qdq_64x3_d9_64x8000_i8": partial(
        _make_qdq_depthwise_conv1d, channels=64, length=8000, dilation=9,
    ),
    "depthwise_conv1d_bf16_8x3_d4_8x100": partial(
        _make_conv, [1, 8, 100], [8, 1, 3], [1, 8, 100], weight_range=(-0.5, 0.5),
        bias_range=(-0.25, 0.25), opset=19,
        dilations=[4], group=8, kernel_shape=[3], pads=[4, 4], strides=[1],
    ),
    "depthwise_conv1d_bf16_64x3_d9_64x8000": partial(
        _make_conv, [1, 64, 8000], [64, 1, 3], [1, 64, 8000], weight_range=(-0.5, 0.5),
        bias_range=(-0.25, 0.25), opset=19,
        dilations=[9], group=64, kernel_shape=[3], pads=[9, 9], strides=[1],
    ),
    "depthwise_conv2d_bf16_8x1x3_d1x4_8x1x100": partial(
        _make_conv, [1, 8, 1, 100], [8, 1, 1, 3], [1, 8, 1, 100], weight_range=(-0.5, 0.5),
        bias_range=(-0.25, 0.25),
        dilations=[1, 4], group=8, kernel_shape=[1, 3], pads=[0, 4, 0, 4], strides=[1, 1],
    ),
    # "same" 3x3 convs with dilation 4 (a 9x9 dilated kernel): one dilation-1 conv per phase of
    # the dilation, each with its own padding.
    "conv2d_bf16_8x8x3x3_d4_pad4_8x20x20": partial(
        _make_conv, [1, 8, 20, 20], [8, 8, 3, 3], [1, 8, 20, 20], weight_range=(-0.5, 0.5),
        bias_range=(-0.25, 0.25),
        dilations=[4, 4], group=1, kernel_shape=[3, 3], pads=[4, 4, 4, 4], strides=[1, 1],
    ),
    "depthwise_conv2d_bf16_8x3x3_d4_pad4_8x20x20": partial(
        _make_conv, [1, 8, 20, 20], [8, 1, 3, 3], [1, 8, 20, 20], weight_range=(-0.5, 0.5),
        bias_range=(-0.25, 0.25),
        dilations=[4, 4], group=8, kernel_shape=[3, 3], pads=[4, 4, 4, 4], strides=[1, 1],
    ),
    # The same convs in int8 QDQ form, "same" and "valid": the quantized convs of the torch
    # frontend, split the same way.
    "conv2d_qdq_8x8x3x3_d4_pad4_8x20x20_i8": _make_qdq_dilated_conv2d,
    "conv2d_qdq_8x8x3x3_d4_valid_8x20x20_i8": partial(_make_qdq_dilated_conv2d, same=False),
    "depthwise_conv2d_qdq_8x3x3_d4_pad4_8x20x20_i8": partial(
        _make_qdq_dilated_conv2d, depthwise=True,
    ),
    "depthwise_conv2d_qdq_8x3x3_d4_valid_8x20x20_i8": partial(
        _make_qdq_dilated_conv2d, depthwise=True, same=False,
    ),
    "depthwise_conv2d_bf16_8x3x3_s2_into_s2_segment_output_8x8x40": partial(
        _make_conv_relu_conv,
        convolved_shape=[1, 8, 4, 20],
        output_shape=[1, 8, 2, 10],
        weights1_shape=[8, 1, 3, 3],
        weights1_low=-0.84375,
        weights1_high=0.92578125,
        bias1_low=-0.142578125,
        bias1_high=0.1796875,
        weights2_low=-0.38671875,
        weights2_high=0.439453125,
        bias2_low=-0.1669921875,
        bias2_high=0.1962890625,
        **_CONV_3X3_ATTRS, group=8, strides=[2, 2],
    ),
    "depthwise_conv1d_bf16_stride2_valid_pad": partial(
        _make_conv, [1, 32, 128], [32, 1, 3], [1, 32, 64], weight_range=(-3.203125, 2.0),
        bias_range=(-0.75, 2.03125), bias_first=True,
        dilations=[1], group=32, kernel_shape=[3], pads=[0, 1], strides=[2],
    ),
    "dw1d_k5_d2_s1": partial(
        _make_conv, [1, 64, 1, 9], [64, 1, 1, 5], [1, 64, 1, 1],
        weight_range=(-0.447265625, 0.44140625), bias_range=(-0.4375, 0.43359375),
        dilations=[1, 2], group=64, kernel_shape=[1, 5], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "dw1d_k5_d4_s1": partial(
        _make_conv, [1, 64, 1, 17], [64, 1, 1, 5], [1, 64, 1, 1],
        weight_range=(-0.44140625, 0.4453125), bias_range=(-0.419921875, 0.443359375),
        dilations=[1, 4], group=64, kernel_shape=[1, 5], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "dw1d_k5_d8_s1": partial(
        _make_conv, [1, 64, 1, 33], [64, 1, 1, 5], [1, 64, 1, 1],
        weight_range=(-0.447265625, 0.44140625), bias_range=(-0.4375, 0.392578125),
        dilations=[1, 8], group=64, kernel_shape=[1, 5], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "dw1d_k5_dilation16_stride1": partial(
        _make_conv, [1, 64, 1, 65], [64, 1, 1, 5], [1, 64, 1, 1],
        weight_range=(-0.4453125, 0.4453125), bias_range=(-0.4375, 0.44140625),
        dilations=[1, 16], group=64, kernel_shape=[1, 5], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    # The next two cases have an output width above 1: each output column must be computed. The
    # 1D depthwise kernel runs the dilated one; the undilated one runs H-live.
    "dw1d_k31_s1_valid_w16": partial(
        _make_conv, [1, 64, 1, 46], [64, 1, 1, 31], [1, 64, 1, 16],
        weight_range=(-0.4453125, 0.4453125), bias_range=(-0.4375, 0.44140625),
        dilations=[1, 1], group=64, kernel_shape=[1, 31], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "dw1d_k5_d8_s1_w4": partial(
        _make_conv, [1, 64, 1, 36], [64, 1, 1, 5], [1, 64, 1, 4],
        weight_range=(-0.447265625, 0.44140625), bias_range=(-0.4375, 0.392578125),
        dilations=[1, 8], group=64, kernel_shape=[1, 5], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "dw_1x4_dilation_1x2_expanded_1x7": partial(
        _make_conv, [1, 64, 1, 10], [64, 1, 1, 4], [1, 64, 1, 4],
        weight_range=(-0.8984375, 0.8984375), bias_range=(-0.2001953125, 0.30078125),
        dilations=[1, 2], group=64, kernel_shape=[1, 4], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "dw_bf16_f5x2_s2x1_2x256x2": partial(
        _make_conv, [1, 2, 256, 2], [2, 1, 5, 2], [1, 2, 128, 1],
        weight_range=(-0.095703125, 0.07080078125), bias_value=0.0,
        dilations=[1, 1], group=2, kernel_shape=[5, 2], pads=[2, 0, 2, 0], strides=[2, 1],
    ),
    "conv_transpose_bf16_stride_2x2_interleave": partial(
        _make_conv, [1, 8, 4, 16], [8, 8, 2, 2], [1, 8, 8, 32], weight_range=(-1.625, 1.125),
        op="ConvTranspose", kernel_shape=[2, 2], pads=[0, 0, 0, 0], strides=[2, 2],
    ),
    "conv_transpose_bf16_stride_5x2": partial(
        _make_conv, [1, 1, 16, 2], [1, 1, 5, 2], [1, 1, 32, 1],
        weight_range=(-0.062255859375, 0.07421875), bias_value=0.0, op="ConvTranspose",
        dilations=[1, 1], group=1, kernel_shape=[5, 2], output_padding=[1, 0],
        pads=[2, 1, 2, 1], strides=[2, 1],
    ),
    "convtranspose1d-s2-crop-bf16": make_convtranspose1d_s2_crop_bf16,
    "Conv2d_bf16_1x1x256x256": partial(
        _make_conv, [1, 256, 128, 1], [256, 256, 1, 1], [1, 256, 128, 1],
        bias_range=(-0.0625, 0.062255859375), weight_range=(-0.0625, 0.0625),
        dilations=[1, 1], group=1, kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "Conv2d_bf16_1x1x2x256": partial(
        _make_conv, [1, 2, 128, 1], [256, 2, 1, 1], [1, 256, 128, 1],
        weight_range=(-0.1455078125, 0.1552734375), bias_value=0.0,
        dilations=[1, 1], group=1, kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "Conv2d_bf16_1x1x64x8192": partial(
        _make_conv, [1, 64, 1, 1], [8192, 64, 1, 1], [1, 8192, 1, 1],
        bias_range=(-0.125, 0.125), weight_range=(-0.125, 0.125),
        dilations=[1, 1], group=1, kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "conv2d-relu": partial(
        _make_conv, [1, 192, 35, 35], [64, 192, 1, 1], [1, 64, 35, 35],
        bias_range=(-30.875, 11.625), weight_range=(-0.80859375, 2.46875), activation="relu",
        opset=18,
        dilations=[1, 1], group=1, kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "qdq-conv2d": make_qdq_conv2d,
    "ConvTranspose_bf16_1x1x512x512": partial(
        _make_conv, [1, 512, 16, 1], [512, 512, 1, 1], [1, 512, 16, 1],
        weight_range=(-0.2255859375, 0.2412109375), bias_value=0.0, op="ConvTranspose",
        dilations=[1, 1], group=1, kernel_shape=[1, 1], pads=[0, 0, 0, 0], strides=[1, 1],
    ),
    "conv2d-host": partial(
        _make_conv, [1, 3, 224, 224], [64, 3, 11, 11], [1, 64, 55, 55],
        bias_range=(-2.796875, 1.640625), bias_first=True, weight_range=(-0.78125, 0.93359375),
        opset=16,
        dilations=[1, 1], group=1, kernel_shape=[11, 11], pads=[2, 2, 2, 2], strides=[4, 4],
    ),
    "conv1d-bf16-k127-s64": partial(
        _make_conv, [1, 1, 191], [288, 1, 127], [1, 288, 2], weight_range=(-1.6796875, 1.71875),
        auto_pad="NOTSET", dilations=[1], group=1, kernel_shape=[127], pads=[0, 0], strides=[64],
    ),
    "conv1d-bf16-c288-k7-s3": partial(
        _make_conv, [1, 288, 7], [576, 288, 7], [1, 576, 1],
        bias_range=(-1.3515625, 0.494140625), weight_range=(-2.171875, 1.8671875),
        auto_pad="NOTSET", dilations=[1], group=1, kernel_shape=[7], pads=[0, 0], strides=[3],
    ),
    "conv1d-bf16-c576-k3-s2": partial(
        _make_conv, [1, 576, 5], [288, 576, 3], [1, 288, 2],
        bias_range=(-0.77734375, 3.390625), weight_range=(-3.8125, 1.203125),
        auto_pad="NOTSET", dilations=[1], group=1, kernel_shape=[3], pads=[0, 0], strides=[2],
    ),
    # NCHW versions of the former tosa_ops cases dw_16x16-bf16 and dw_f5_16x16-bf16, and the
    # same convs with 4 channels
    "depthwise_conv2d_bf16_2x3x3_pad1_2x16x16": partial(_make_depthwise_16x16, _DW_3X3_WEIGHTS, 2),
    "depthwise_conv2d_bf16_2x5x5_pad2_2x16x16": partial(_make_depthwise_16x16, _DW_5X5_WEIGHTS, 2),
    "depthwise_conv2d_bf16_4x3x3_pad1_4x16x16": partial(_make_depthwise_16x16, _DW_3X3_WEIGHTS, 4),
    "depthwise_conv2d_bf16_4x5x5_pad2_4x16x16": partial(_make_depthwise_16x16, _DW_5X5_WEIGHTS, 4),
    # f32 conv -> activation converted to bf16: the activation arrives as its own bf16 generic
    # after the conv, which the float fusion must not fold into the bias and erase.
    "conv2d_f32_16x16x1x3_relu_16x1x64": partial(_make_f32_conv_activation, "relu"),
    "conv2d_f32_16x16x1x3_clip_m1_1_16x1x64": partial(_make_f32_conv_activation, "clip"),
}

CONFIG = {
    # The llvm-cpu reference accumulates bf16 convs and matmuls in bf16, and reads 2-element bf16
    # constants wrong (synaptics-torq/torq-compiler-dev#3053): these cases compare against
    # onnxruntime in fp32.
    "depthwise_conv2d_bf16_2x3x3_pad1_2x16x16": {"reference": "onnx_fp32_reference_results"},
    "depthwise_conv2d_bf16_2x5x5_pad2_2x16x16": {"reference": "onnx_fp32_reference_results"},
    "depthwise_conv2d_bf16_4x3x3_pad1_4x16x16": {"reference": "onnx_fp32_reference_results"},
    "Conv2d_bf16_1x1x64x8192": {"reference": "onnx_fp32_reference_results"},
    "conv1d_matmul_bf16_tile_and_fuse": {"reference": "onnx_fp32_reference_results"},
    # bf16 intermediates: ~0.1% of the outputs are 1 ULP off after each of the first two convs,
    # which the next convs amplify past the default tolerance on near-cancelling outputs.
    "conv2d_bf16_chain_k5s2_k3s2_k3s2_32x240x320": {"comparison": {"allowed_wrong": 0.002}},
    # Must run on the slices.
    "depthwise_conv2d_bf16_24x1x9_24x1x100": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css"],
    },
    "depthwise_conv2d_bf16_32x1x9_32x1x100": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css"],
    },
    "depthwise_conv2d_bf16_128x1x31_128x1x1000": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css"],
    },
    "conv2d_bf16_8x8x3x3_d4_pad4_8x20x20": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css"],
    },
    "depthwise_conv2d_bf16_8x3x3_d4_pad4_8x20x20": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css"],
    },
    # bf16 output of an f32 model: compared with the abs gate, at about one bf16 ULP of the
    # output range.
    "conv2d_f32_4x4x3x3_add_4x1x1_4x6x8": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css",
                             "--torq-convert-dtypes", "--torq-convert-io-dtype"],
        "reference": "onnx_fp32_reference_results", "input_range": [-1, 1],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.01},
    },
    "conv2d_f32_4x4x3x3_add_1x4x6x8_4x6x8": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css",
                             "--torq-convert-dtypes", "--torq-convert-io-dtype"],
        "reference": "onnx_fp32_reference_results", "input_range": [-1, 1],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.01},
    },
    "conv2d_f32_4x4x3x3_add_1x1x6x8_4x6x8": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css",
                             "--torq-convert-dtypes", "--torq-convert-io-dtype"],
        "reference": "onnx_fp32_reference_results", "input_range": [-1, 1],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.01},
    },
    "conv2d_f32_4x4x3x3_add_8_4x6x8": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css",
                             "--torq-convert-dtypes", "--torq-convert-io-dtype"],
        "reference": "onnx_fp32_reference_results", "input_range": [-1, 1],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.01},
    },
    # Gates of one int8 step, not two: a few outputs differ from the float reference by one step.
    "conv-qdq-sliced-remainder-i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.03},
    },
    "conv1d-qdq-wide-kernel-k9-8x100-i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.01},
    },
    "conv1d-qdq-wide-kernel-k11-8x100-i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.01},
    },
    # Gates of one int8 step: Torq quantizes the f32 input in bf16 and rounds requant ties away
    # from zero, so up to 0.4% of the outputs differ from the reference by one step (0.03).
    # The outputs only reach about 3, so the gate is 0.012 of that range, just above one step.
    "depthwise_conv1d_qdq_8x3_8x100_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.012},
    },
    "depthwise_conv1d_qdq_8x3_d3_8x100_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.012},
    },
    "depthwise_conv1d_qdq_8x3_valid_8x100_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.012},
    },
    "depthwise_conv1d_qdq_64x3_64x8000_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.012},
    },
    "depthwise_conv1d_qdq_64x3_valid_64x8000_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.012},
    },
    "depthwise_conv1d_qdq_8x3_d4_8x100_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.012},
    },
    "depthwise_conv2d_qdq_8x1x3_d1x4_8x1x100_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.012},
    },
    "depthwise_conv1d_qdq_64x3_d9_64x8000_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.012},
    },
    # The reduced Moonshine encoder convs and conv2d-host keep the host/CSS fallback.
    "conv1d-bf16-c288-k7-s3": {"compiler_options": []},
    "conv1d-bf16-c576-k3-s2": {"compiler_options": []},
    "conv1d-bf16-k127-s64": {"compiler_options": [], "reference": "onnx_fp32_reference_results"},
    "conv2d-host": {"compiler_options": []},
    # Tiled int8 QDQ conv W-shift regressions, one per conv lowering path: conv1d_307 (kw=7)
    # goes through the EK kernel; conv1d_295 (kw=11) takes the legacy path, whose baseOffset
    # W-correction the fix restores (without it, ~80% of the outputs are wrong). The residual
    # is bf16 requant rounding. conv1d_295's 1x64x6401 output spans a wide dynamic range
    # (~1.0 down to ~1e-4), so the near-zero tail trips the relative-error metric on a few
    # percent of the elements, more on sr200 (~2%) than on sl2610.
    "conv1d_295_qdq_tiled": {"comparison": {"fp_max_tol": 0.2, "allowed_wrong": 0.05}},
    "conv1d_307_qdq_tiled": {"comparison": {"fp_max_tol": 0.2, "allowed_wrong": 0.02}},
    # The S2D fold accumulates this stride-64 conv1d (audio-encoder layer) in a different order
    # than the llvm-cpu f32 reference: a few near-cancellation outputs (~3.5e-5) are ~1 bf16 ULP
    # off, beyond the default relative fp_max_tol. Measured on sim-sl2610: 9/359712 differ (max
    # relative 0.016). A real regression would affect thousands of elements.
    "encoder_bf16_layer_Conv_2-sim-sl2610-v1": {"comparison": {"allowed_wrong": 1e-4}},
    # The zero kernel rows of this stride [2, 1] conv read the grown input row, which must hold a
    # defined value (synaptics-torq/torq-compiler-dev#3038). The simulator starts with zeroed
    # memory, so fill it with NaN to fail when the row is not written.
    "depthwise_conv2d_bf16_8x3x1_stride2x2_pad0_8x512x1024": {
        "runtime_options": ["--torq_fill_memory=0xff"],
    },
    # bf16 output: unit inputs keep the Clip(-1, 1) range meaningful, and near-zero outputs are
    # judged by the absolute gate, about one bf16 ULP of the output range.
    "conv2d_f32_16x16x1x3_relu_16x1x64": {
        "compiler_options": [
            "--torq-disable-host", "--torq-disable-css", "--torq-convert-dtypes",
            "--torq-convert-io-dtype",
        ],
        "reference": "onnx_fp32_reference_results",
        "input_range": [-1, 1],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.01},
    },
    "conv2d_f32_16x16x1x3_clip_m1_1_16x1x64": {
        "compiler_options": [
            "--torq-disable-host", "--torq-disable-css", "--torq-convert-dtypes",
            "--torq-convert-io-dtype",
        ],
        "reference": "onnx_fp32_reference_results",
        "input_range": [-1, 1],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.01},
    },
}
