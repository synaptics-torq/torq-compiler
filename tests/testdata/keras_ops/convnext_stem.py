"""Keras test models: the ConvNeXt stem, a stride-4 patchify Conv2D followed by LayerNormalization.

The LayerNorm reduces over the channels of the conv output, and its mean and variance are
expanded back to rank 4 (1xHxW -> 1xHxWx1) to be broadcast. The transpose layout pass propagates
the conv's NCHW layout to that expand_shape.
"""

import tensorflow as tf

from torq.testing.keras_builder import functional

L = tf.keras.layers

# The TFLite to TOSA converter has no int16 SQUARED_DIFFERENCE
QUANTIZE = "int8"


def _stem(filters):
    def build(x):
        init = tf.keras.initializers.RandomNormal
        x = L.Conv2D(filters, 4, strides=4)(x)
        return L.LayerNormalization(
            epsilon=1e-6,
            gamma_initializer=init(mean=1.0, stddev=0.2, seed=1),
            beta_initializer=init(stddev=0.2, seed=2),
        )(x)
    return build


CASES = {
    "convnext_stem_32x32x3_c16": functional((32, 32, 3), _stem(16)),
}
