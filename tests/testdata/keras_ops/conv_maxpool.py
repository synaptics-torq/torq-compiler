"""Keras test models: a Conv2D whose output a stride-2 MaxPooling2D reads.

The pool pads its odd input to an even size. On SL2610 the conv and the pool are each split over
the two slices by channels, so each slice of the pool reads its channels of the conv output from
XRAM into the padded buffer. tests/compiler/test_lram_loads.py checks that this pad is built in
LRAM.
"""

import tensorflow as tf

from torq.testing.keras_builder import functional

L = tf.keras.layers

QUANTIZE = "int8"


def _conv_maxpool(x):
    return L.MaxPooling2D(3, strides=2)(L.Conv2D(16, 3, padding="same")(x))


CASES = {
    "conv2d_k3x3_same_21x21x8_oc16_maxpool_k3x3_s2x2_valid": functional((21, 21, 8), _conv_maxpool),
}
