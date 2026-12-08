"""Conv operator fixtures that keep the host/CSS fallback."""

from functools import partial

import numpy as np

from torq.testing.onnx_builder import BF16, F32, I64, OnnxGraph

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


CASES = {
    "conv1x1_f32_16to1_reshape_4x80": _make_f32_conv_reshape,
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
