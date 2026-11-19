"""Keras test models: LayerNormalization over the last axis, as in transformer blocks."""

import tensorflow as tf

from torq.testing.keras_builder import functional

L = tf.keras.layers

# The TFLite to TOSA converter has no int16 SQUARED_DIFFERENCE
QUANTIZE = "int8"

# The converter computes part of the int8 LayerNorm in f32; in bf16 it runs on the NPU instead of
# the host, with the same results
DEFAULT_CONFIG = {"compiler_options": ["--torq-convert-dtypes"]}


def _layer_norm(tokens, features):
    def build(x):
        init = tf.keras.initializers.RandomNormal
        return L.LayerNormalization(
            gamma_initializer=init(mean=1.0, stddev=0.2, seed=1),
            beta_initializer=init(stddev=0.2, seed=2),
        )(x)
    return functional((tokens, features), build)


CASES = {
    "layer_norm_1x16x32": _layer_norm(16, 32),
    "layer_norm_1x128x768": _layer_norm(128, 768),
}

# 8 of the 98304 outputs differ from TFLite by 2 (int8 rounding of the normalization)
CONFIG = {"layer_norm_1x128x768": {"comparison": {"int_tol": 2}}}
