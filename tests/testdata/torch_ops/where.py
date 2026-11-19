"""Where operator fixtures built with torq.testing.onnx_builder."""

from functools import partial

import numpy as np

from torq.testing.onnx_builder import BF16, OnnxGraph

KIND = "onnx"

I16 = np.int16


def _make_where_cond_inner_broadcast(shape, dtype):
    # The condition has size 1 in the innermost dim and is broadcast over it, while both data
    # inputs are dense there: the select kernel vectorizes the innermost dim with one condition
    # value per vector.
    g = OnnxGraph(opset=20)
    cond = g.input("cond", np.bool_, shape[:-1] + [1])
    x = g.input("x", dtype, shape)
    y = g.input("y", dtype, shape)
    return g.export(g.op("Where", cond, x, y, dtype=dtype, shape=shape))


CASES = {
    "where_cond_inner_broadcast-1x4x16x16-bf16": partial(
        _make_where_cond_inner_broadcast, [1, 4, 16, 16], BF16
    ),
    "where_cond_inner_broadcast-1x2x8x32-i16": partial(
        _make_where_cond_inner_broadcast, [1, 2, 8, 32], I16
    ),
}

# Keep the select on the NPU: on the host the case would not test the select kernel
CONFIG = {
    "where_cond_inner_broadcast-1x4x16x16-bf16": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css"],
    },
    "where_cond_inner_broadcast-1x2x8x32-i16": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css"],
    },
}
