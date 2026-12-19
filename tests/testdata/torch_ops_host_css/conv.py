"""Conv operator fixtures that keep the host/CSS fallback."""

from functools import partial

import numpy as np

from torq.testing.onnx_builder import BF16, F32, I8, I32, I64, OnnxGraph

KIND = "onnx"


def _make_depthwise_conv(input_shape, weight_shape, output_shape, **attrs):
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=22)
    x = g.input("x", BF16, input_shape)
    weights = rng.uniform(-0.5, 0.5, weight_shape)
    return g.export(
        g.op("Conv", x, g.const(weights, BF16), dtype=BF16, shape=output_shape, **attrs)
    )


def _make_f32_conv_reshape(height=4, width=80):
    """An f32 1x1 conv (16 bins to 1) and a Reshape: f32 convs are not lowered to the NPU
    (synaptics-torq/torq-compiler-dev#3151), so the conv runs on the CSS."""
    g = OnnxGraph(opset=22)
    x = g.input("x", F32, [1, 16, height, width])
    weights = np.arange(16, dtype=np.float32).reshape(1, 16, 1, 1)
    y = g.op("Conv", x, g.const(weights, F32), kernel_shape=[1, 1])
    return g.export(g.op("Reshape", y, g.const([1, height, width], I64), dtype=F32,
                         shape=[1, height, width]))


def _make_qdq_depthwise_conv_row(channels=8, length=100, kernel=3, dilation=4, rank=4):
    """An int8 QDQ depthwise conv along one row with SAME padding: a 1xK conv2d (rank 4), or a
    conv1d (rank 3), which the compiler lifts to 2-D with the dilation on H."""
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=19)
    row = [] if rank == 3 else [1]  # the unit H of the rank-4 form
    x = g.input("x", F32, [1, channels, *row, length])
    weights = g.dequantize(
        g.const(rng.integers(-127, 128, [channels, 1, *row, kernel], dtype=np.int8), I8), 0.01, 0,
        zp_dtype=I8,
    )
    bias = g.dequantize(
        g.const(rng.integers(-2000, 2000, [channels], dtype=np.int32), I32),
        g.const([0.01 * 0.0078125], F32), 0, zp_dtype=I32,
    )
    pad = (kernel - 1) * dilation // 2
    pads = [0, pad, 0, pad] if row else [pad, pad]
    y = g.op("Conv", g.qdq(x, 0.0078125, 3), weights, bias, dilations=[*row, dilation],
             group=channels, kernel_shape=[*row, kernel], pads=pads, strides=[*row, 1])
    return g.export(g.qdq(y, 0.03, -2, dtype=F32, shape=[1, channels, *row, length]))


CASES = {
    "conv1x1_f32_16to1_reshape_4x80": _make_f32_conv_reshape,
    # Int8 QDQ depthwise convs whose dilated kernel ((3 - 1) * 4 + 1 = 9 taps) is wider than
    # the slices take: they must be refused to the CSS, as the plain conv is, and not run on the
    # slices at dilation 1. The conv2d has the dilation on W; the conv1d, lifted to 2-D, on H.
    "depthwise_conv2d_qdq_8x1x3_d1x4_8x1x100_i8": _make_qdq_depthwise_conv_row,
    "depthwise_conv1d_qdq_8x3_d4_8x100_i8": partial(_make_qdq_depthwise_conv_row, rank=3),
    # One-row stride (1, 2) depthwise convs whose dilated kernel width exceeds 7:
    # UnitOutputStrideDepthwisePattern keeps stride (1, 2) so they run on the CSS.
    "depthwise_conv2d_bf16_8x1x9_stride1x2_pads0404_8x1x33": partial(
        _make_depthwise_conv, [1, 8, 1, 33], [8, 1, 1, 9], [1, 8, 1, 17],
        auto_pad="NOTSET", dilations=[1, 1], group=8, kernel_shape=[1, 9], pads=[0, 4, 0, 4],
        strides=[1, 2],
    ),
    "depthwise_conv2d_bf16_8x1x5_d1x2_stride1x2_pads0404_8x1x33": partial(
        _make_depthwise_conv, [1, 8, 1, 33], [8, 1, 1, 5], [1, 8, 1, 17],
        auto_pad="NOTSET", dilations=[1, 2], group=8, kernel_shape=[1, 5], pads=[0, 4, 0, 4],
        strides=[1, 2],
    ),
}

# Gates of one int8 step, as for the other int8 QDQ convs: a few outputs differ from the float
# reference by one step.
CONFIG = {
    "depthwise_conv2d_qdq_8x1x3_d1x4_8x1x100_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.01},
    },
    "depthwise_conv1d_qdq_8x3_d4_8x100_i8": {
        "comparison": {"use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.01},
    },
}
