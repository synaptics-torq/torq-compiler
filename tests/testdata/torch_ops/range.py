"""Range operator fixtures built with torq.testing.onnx_builder."""

from functools import partial

import numpy as np

from torq.testing.onnx_builder import I32, I64, OnnxGraph

KIND = "onnx"


def _make_range_add(start, limit, delta, *, dtype=I32):
    """x + Range(start, limit, delta). The slices have no index kernel: the Range, computed from
    its indices alone, must be folded into a constant."""
    length = len(range(start, limit, delta))
    g = OnnxGraph(opset=22)
    x = g.input("x", dtype, [length])
    r = g.op("Range", g.const(start, dtype), g.const(limit, dtype), g.const(delta, dtype),
             dtype=dtype, shape=[length])
    return g.export(g.op("Add", x, r, dtype=dtype, shape=[length]))


CASES = {
    "range-add-64-i32": partial(_make_range_add, 1, 129, 2),
    # the position offsets of a decoder are int64
    "range-add-64-i64": partial(_make_range_add, 0, 64, 1, dtype=I64),
}

# the slices have no i64 add: the i64 model runs in i32
CONFIG = {
    "range-add-64-i64": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css",
                             "--torq-convert-dtypes", "--torq-convert-io-dtype"],
    },
}
