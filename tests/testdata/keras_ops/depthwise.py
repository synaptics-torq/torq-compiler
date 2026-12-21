"""Keras test models: DepthwiseConv2D followed by ReLU, and a global depthwise conv.

Each case name says what it tests: kernel, strides, padding, input shape (H x W x C) and the
activation after the conv, e.g. dw_k3x3_s1x1_valid_6x42x16_relu.
"""

from torq.testing.keras_builder import layers, sequential, depthwise

# int8 only: the TFLite converter fails to quantize DepthwiseConv2D to int16 ("Quantized dimension
# for tensor property and quantization parameters do not match").
QUANTIZE = ("int8",)

# (input H, W, C), kernel (h, w), padding; each followed by ReLU
_LAYERS = [
    ((6, 42, 16), (3, 3), "valid"),
    ((6, 4, 16), (3, 3), "valid"),
    ((6, 6, 2), (3, 3), "valid"),
    ((6, 6, 2), (3, 3), "same"),
    ((13, 15, 8), (3, 3), "valid"),
]


def _name(shape, kernel, padding, after="", strides=(1, 1)):
    h, w, c = shape
    return f"dw_k{kernel[0]}x{kernel[1]}_s{strides[0]}x{strides[1]}_{padding}_{h}x{w}x{c}{after}"


# A kernel as large as the (padded) frame with stride 2: one output, which the stride does not
# change. Without CSS, these did not compile (synaptics-torq/torq-compiler-dev#2806).
_GLOBAL_STRIDE2 = [
    ((3, 3, 8), (3, 3), "valid"),
    ((2, 2, 8), (3, 3), "same"),
    ((12, 12, 45), (12, 12), "valid"),
]

# Stride (1, 2) depthwise convs with one output row: the H stride has no effect, so the compiler
# rewrites them to stride (2, 2) to run on the slices. Covers 1xW, 3xW, H padding, and the 1x7
# and 7x3 kernel limits.
_ONE_ROW_STRIDE1X2_NSS = [
    ((1, 33, 12), (1, 2), "same"),
    ((3, 33, 12), (3, 1), "valid"),
    ((1, 33, 12), (1, 3), "valid"),
    ((1, 33, 12), (1, 5), "same"),
    ((3, 33, 12), (3, 3), "valid"),
    ((3, 33, 12), (3, 5), "valid"),
    ((1, 33, 12), (3, 3), "same"),
    ((1, 33, 12), (1, 7), "same"),
    ((7, 33, 12), (7, 3), "valid"),
]

# One-row stride (1, 2) depthwise conv wider than 7: keeps stride (1, 2) and runs on the CSS.
_ONE_ROW_STRIDE1X2_CSS = [
    ((1, 33, 12), (1, 9), "same"),
]

# Depthwise convs whose kernel, with its dilation, is wider than 7, and a 7-tap control: (input
# H, W, C), kernel, padding, dilation. A one-row (or one-column) dilated conv runs as a
# dilation-1 conv over the input cut into rows of d columns, unless its channels are whole blocks
# of 32 (int8): the 1D depthwise kernel takes those, when its channel tiles are whole blocks too
# (32 channels on SR200, not on the two slices of SL2610). The "valid" 3x3 conv is split into
# convs that fit; the others run on the CSS.
_WIDE = [
    ((1, 100, 8), (1, 3), "same", (1, 3)),
    ((1, 100, 8), (1, 3), "same", (1, 4)),
    ((1, 100, 8), (1, 3), "valid", (1, 4)),
    ((1, 100, 32), (1, 3), "valid", (1, 4)),
    ((1, 8000, 64), (1, 3), "same", (1, 9)),
    ((1, 16000, 8), (1, 3), "same", (1, 9)),
    ((1, 100, 8), (1, 9), "same", (1, 1)),
    ((1, 100, 32), (1, 9), "same", (1, 1)),
    ((100, 1, 8), (3, 1), "same", (4, 1)),
    ((20, 20, 8), (3, 3), "same", (4, 4)),
    ((20, 20, 8), (3, 3), "valid", (4, 4)),
]


CASES = {
    # a kernel as large as the frame
    _name((12, 12, 45), (12, 12), "valid"): depthwise((12, 12, 45), (12, 12)),
}
for _shape, _kernel, _padding in _GLOBAL_STRIDE2:
    CASES[_name(_shape, _kernel, _padding, strides=(2, 2))] = depthwise(
        _shape, _kernel, (2, 2), _padding
    )
for _shape, _kernel, _padding in _ONE_ROW_STRIDE1X2_NSS + _ONE_ROW_STRIDE1X2_CSS:
    CASES[_name(_shape, _kernel, _padding, strides=(1, 2))] = depthwise(
        _shape, _kernel, (1, 2), _padding
    )
for _shape, _kernel, _padding in _LAYERS:
    _key = _name(_shape, _kernel, _padding, "_relu")
    if _key in CASES:
        raise ValueError(f"depthwise: {_key} is listed twice")
    CASES[_key] = sequential(_shape, layers.DepthwiseConv2D(kernel_size=_kernel, padding=_padding),
                             layers.ReLU())
for _shape, _kernel, _padding, _dil in _WIDE:
    _after = f"_d{_dil[0]}x{_dil[1]}" if _dil != (1, 1) else ""
    CASES[_name(_shape, _kernel, _padding, _after)] = depthwise(
        _shape, _kernel, (1, 1), _padding, dilation_rate=_dil
    )

# The stride-2 global cases, the in-limit one-row stride (1, 2) cases, the 7-tap dilated conv and
# the one-row and one-column dilated convs but the 32-channel one must run on the slices.
_NSS_ONLY = {"compiler_options": ["--torq-disable-host", "--torq-disable-css"]}
CONFIG = {
    **{_name(shape, kernel, padding, strides=(2, 2)): _NSS_ONLY
       for shape, kernel, padding in _GLOBAL_STRIDE2},
    **{_name(shape, kernel, padding, strides=(1, 2)): _NSS_ONLY
       for shape, kernel, padding in _ONE_ROW_STRIDE1X2_NSS},
    _name((1, 100, 8), (1, 3), "same", "_d1x3"): _NSS_ONLY,
    _name((1, 100, 8), (1, 3), "same", "_d1x4"): _NSS_ONLY,
    _name((1, 100, 8), (1, 3), "valid", "_d1x4"): _NSS_ONLY,
    _name((1, 8000, 64), (1, 3), "same", "_d1x9"): _NSS_ONLY,
    _name((1, 16000, 8), (1, 3), "same", "_d1x9"): _NSS_ONLY,
    _name((100, 1, 8), (3, 1), "same", "_d4x1"): _NSS_ONLY,
}
