"""Keras test models: nearest-neighbor resize (TFLite RESIZE_NEAREST_NEIGHBOR)."""

import tensorflow as tf

from torq.testing.keras_builder import functional


def _resize(shape, size, align_corners=False, half_pixel_centers=False):
    # tf.compat.v1.image.resize_nearest_neighbor maps 1:1 to tfl.resize_nearest_neighbor,
    # unlike UpSampling2D which lowers to reshape+tile and loses the op under quantization.
    # Keras 3 functional models can't call a raw TF op on a KerasTensor, so wrap it in a Lambda.
    def build(x):
        return tf.keras.layers.Lambda(
            lambda t: tf.compat.v1.image.resize_nearest_neighbor(
                t, size=size, align_corners=align_corners, half_pixel_centers=half_pixel_centers
            ),
            output_shape=(size[0], size[1], shape[-1]),
        )(x)
    return functional(shape, build)


CASES = {
    "model_resize_upsample_2x2": _resize((8, 8, 32), (16, 16)),
    "model_resize_upsample_2x3": _resize((5, 7, 16), (10, 21)),
    "model_resize_upsample_3x2": _resize((6, 10, 24), (18, 20)),
    "model_resize_upsample_3x3": _resize((7, 9, 8), (21, 27)),
    "model_resize_upsample_4x4": _resize((4, 6, 64), (16, 24)),
    "model_resize_upsample_3x4": _resize((9, 5, 32), (27, 20)),
    "model_resize_upsample_5x5": _resize((3, 4, 12), (15, 20)),
    "model_resize_downsample_2x2": _resize((8, 8, 32), (4, 4)),
    "model_resize_downsample_2x3": _resize((10, 21, 16), (5, 7)),
    "model_resize_downsample_3x2": _resize((18, 20, 24), (6, 10)),
    "model_resize_downsample_3x3": _resize((21, 27, 8), (7, 9)),
    "model_resize_downsample_3x4": _resize((27, 20, 32), (9, 5)),
    "model_resize_downsample_4x3": _resize((20, 18, 16), (5, 6)),
    "model_resize_downsample_5x5": _resize((15, 20, 12), (3, 4)),
    # One channel, H only: as NCHW [1,1,8,5] -> [1,1,4,5], the shapes also read as an NHWC
    # downsample, so the lowering must use the op's layout, not the shapes.
    "model_resize_downsample_2x1_c1": _resize((8, 5, 1), (4, 5)),
    # Other TOSA offsets (synaptics-torq/torq-compiler-dev#2881): floor indexing matches the
    # half-pixel offset, but not align_corners, which rounds and must take another lowering.
    "model_resize_upsample_half_pixel_2x2": _resize(
        (8, 8, 16), (16, 16), half_pixel_centers=True
    ),
    "model_resize_upsample_align_corners_5x9": _resize(
        (5, 5, 8), (9, 9), align_corners=True
    ),
}
