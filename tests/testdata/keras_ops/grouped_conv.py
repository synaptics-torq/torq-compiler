"""Keras test models: grouped Conv2D with one group per channel, as in ConvNeXt.

ConvNeXt builds its depthwise convs as Conv2D(C, 7, groups=C), not DepthwiseConv2D. The TFLite
to TOSA converter 2026.2.0 imports such a conv as C single-channel tosa.conv2d ops, each reading
one channel through tosa.slice, joined by a tosa.concat. torq-optimize-tosa-for-torq fuses them
back into one tosa.depthwise_conv2d (tests/compiler/test_depthwise_per_channel_fuse.py). Newer
converters import it as a depthwise conv directly.
"""

import tensorflow as tf

from torq.testing.keras_builder import functional

L = tf.keras.layers

QUANTIZE = "int8"


def _grouped_conv(channels, kernel_size):
    def build(x):
        return L.Conv2D(channels, kernel_size, padding="same", groups=channels)(x)
    return build


CASES = {
    "grouped_conv_k3_groups16_8x8x16": functional((8, 8, 16), _grouped_conv(16, 3)),
    "grouped_conv_k7_groups96_14x14x96": functional((14, 14, 96), _grouped_conv(96, 7)),
}
