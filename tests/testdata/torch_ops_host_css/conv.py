"""Conv operator fixtures that keep the host/CSS fallback."""

from functools import partial

import numpy as np

from torq.testing.onnx_builder import BF16, OnnxGraph

KIND = "onnx"


def _make_depthwise_conv(input_shape, weight_shape, output_shape, **attrs):
    rng = np.random.default_rng(0)
    g = OnnxGraph(opset=22)
    x = g.input("x", BF16, input_shape)
    weights = rng.uniform(-0.5, 0.5, weight_shape)
    return g.export(
        g.op("Conv", x, g.const(weights, BF16), dtype=BF16, shape=output_shape, **attrs)
    )


CASES = {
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
