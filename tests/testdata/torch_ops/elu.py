"""Elu operator fixtures built with torq.testing.onnx_builder."""

from functools import partial

from torq.testing.onnx_builder import BF16, OnnxGraph

KIND = "onnx"


def _make_elu(shape, alpha=1.0):
    # ONNX lowers Elu to max(x, 0) + alpha * (exp(min(x, 0)) - 1): the exp of the negative branch
    # runs on the slices.
    g = OnnxGraph(opset=22)
    x = g.input("x", BF16, shape)
    return g.export(g.op("Elu", x, alpha=alpha, dtype=BF16, shape=shape))


CASES = {
    "elu-bf16-1x32": partial(_make_elu, [1, 32]),
    "elu-bf16-alpha-1x16x32x32": partial(_make_elu, [1, 16, 32, 32], alpha=0.5),
    # Large enough to tile: the min and the exp must stay in one generic through tiling (in
    # separate tiles the exp went to CSS, and 1x256x20x20 failed the LRAM allocation).
    "elu-bf16-1x64x56x56": partial(_make_elu, [1, 64, 56, 56]),
    "elu-bf16-1x256x20x20": partial(_make_elu, [1, 256, 20, 20]),
}

CONFIG = {
    # Near x = 0, exp(x) - 1 cancels in bf16: the exp on the slices and in the llvm-cpu reference
    # differ by 1 bf16 ulp (0.00195 at 0.25 to 0.5) on 13 of the 16384 outputs, and the relative
    # difference of such a small output reaches 1. A wrong exp gives errors of the size of the
    # outputs (up to 40 here).
    "elu-bf16-alpha-1x16x32x32": {
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.0001},
    },
    "elu-bf16-1x64x56x56": {
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.0001},
    },
    "elu-bf16-1x256x20x20": {
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.0001},
    },
}
