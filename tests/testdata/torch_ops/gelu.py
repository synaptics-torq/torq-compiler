"""Gelu operator fixtures built with torq.testing.onnx_builder."""

from functools import partial

import numpy as np

from torq.testing.onnx_builder import BF16, F32, OnnxGraph

KIND = "onnx"


def make_gelu_gemma():
    g = OnnxGraph(opset=22)
    x = g.input("x", BF16, [1, 1024, 64])
    return g.export(g.op("Gelu", x, approximate="tanh", dtype=BF16, shape=[1, 1024, 64]))


def make_gelu_exact(dtype):
    """The exact GELU as one ONNX Gelu, x * 0.5 * (1 + erf(x / sqrt(2))), which torch-mlir lowers
    to one linalg.generic: in f32 between an extf and a truncf for a bf16 model, in bf16 for an f32
    model compiled with --torq-convert-dtypes (e.g. the LFM2-VL vision projector).
    """
    g = OnnxGraph(opset=20)
    x = g.input("x", dtype, [1, 64, 1024])
    return g.export(g.op("Gelu", x, approximate="none", dtype=dtype, shape=[1, 64, 1024]))


def make_gelu_exact_decomposed_bf16():
    """The exact GELU as separate Div, Erf, Add and Mul nodes, as torch.onnx and PP-OCR export it:
    (x * (erf(x / sqrt(2)) + 1)) * 0.5. FuseDecomposedGeluPattern makes one op of the chain.
    """
    g = OnnxGraph(opset=18)
    shape = [1, 64, 1024]
    x = g.input("x", BF16, shape)

    def op(op_type, *inputs):
        return g.op(op_type, *inputs, dtype=BF16, shape=shape)

    erf = op("Erf", op("Div", x, g.const(1.4140625, BF16)))
    product = op("Mul", x, op("Add", erf, g.const(1.0, BF16)))
    return g.export(op("Mul", product, g.const(0.5, BF16)))


def make_gelu_tanh_const_first_bf16():
    """The tanh GELU as torch.onnx (opset 18) exports it, which the GELU fusion doesn't match:
    x * (0.5 * (1 + tanh(0.7978 * (x + 0.0447 * x^3)))). Three of its multiplies have the 1-element
    constant first, which used to drop x from the product (the chain returned x / 4). The
    gelu-tanh-decomposed-bf16-1x196x24 case of regressions.py has its 0-d constants second.
    """
    g = OnnxGraph(opset=18)
    shape = [1, 16, 64]
    x = g.input("x", BF16, shape)

    def const(value):
        return g.const([value], BF16)

    def op(op_type, *inputs):
        return g.op(op_type, *inputs, dtype=BF16, shape=shape)

    cube = op("Mul", op("Mul", x, x), x)
    inner = op("Add", x, op("Mul", const(0.044715), cube))
    tanh = op("Tanh", op("Mul", const(0.7978845834732056), inner))
    half = op("Mul", const(0.5), op("Add", const(1.0), tanh))
    return g.export(op("Mul", x, half))


def make_erf_mlp_dup_lram_load_bf16():
    """PP-OCR MLP regression for duplicate GELU operand loads in LRAM.

    At [1,192,3,608], two identical loads need 705,544 B; merging them needs
    472,072 B and fits the 523,008 B LRAM. Equal-index frees must precede
    allocations in the interval sweep or the merge can be rejected.
    Preserve the ONNX Div/Erf/Add/Mul/Mul layout and bf16-exact splat weights:
    torch.export changes the layout and does not reproduce this failure.
    Divide by 1.5, not sqrt(2): FuseDecomposedGeluPattern makes one op of the exact GELU, which
    loads its input once.
    """
    g = OnnxGraph(opset=22)
    x = g.input("x", BF16, [1, 96, 3, 608])
    hidden = {"dtype": BF16, "shape": [1, 192, 3, 608]}

    def conv1x1(x, weight, bias, out_channels, **kwargs):
        weights = g.const(np.full([out_channels, x.shape[1], 1, 1], weight), BF16)
        return g.op("Conv", x, weights, g.const(np.full([out_channels], bias), BF16),
                    dilations=[1, 1], group=1, kernel_shape=[1, 1], pads=[0, 0, 0, 0],
                    strides=[1, 1], **kwargs)

    convolved = conv1x1(x, 0.0625, 0.125, 192, **hidden)
    erf = g.op("Erf", g.op("Div", convolved, g.const(1.5, BF16), **hidden), **hidden)
    shifted = g.op("Add", erf, g.const(1.0, BF16), **hidden)
    product = g.op("Mul", convolved, shifted, **hidden)
    gelu = g.op("Mul", product, g.const(0.5, BF16), **hidden)
    return g.export(conv1x1(gelu, -0.03125, 0.09375, 160, dtype=BF16, shape=[1, 160, 3, 608]))


CASES = {
    "erf_mlp_dup_lram_load_bf16": make_erf_mlp_dup_lram_load_bf16,
    "gelu-exact-bf16": partial(make_gelu_exact, BF16),
    "gelu-exact-decomposed-bf16": make_gelu_exact_decomposed_bf16,
    "gelu-exact-f32-convert-dtypes": partial(make_gelu_exact, F32),
    "gelu-gemma": make_gelu_gemma,
    "gelu-tanh-const-first-bf16": make_gelu_tanh_const_first_bf16,
}

CONFIG = {
    # LRAM-limit regression pinned to the no-slicing path used for real models (the sliced path
    # fails this shape for an unrelated reason: an LRAM fragmentation failure).
    "erf_mlp_dup_lram_load_bf16": {
        "compiler_options": [
            "--torq-disable-slicing", "--torq-disable-host", "--torq-disable-css",
        ],
        "comparison": {
            "fp_max_tol": 0.2, "fp_avg_tol": 0.03,
            "use_abs_tol_gate": 1.0, "fp_abs_tol_frac": 0.001,
        },
    },
    # Torq computes the exact GELU with the tables of the tanh one, which differs from it by at most
    # 4.7e-4: in the far negative tail, where both are almost 0, the relative difference is large,
    # so gate with an absolute tolerance.
    "gelu-exact-bf16": {
        "reference": "onnx_fp32_reference_results", "input_range": [-8, 8],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.001},
    },
    "gelu-exact-decomposed-bf16": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css"],
        "reference": "onnx_fp32_reference_results", "input_range": [-8, 8],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.001},
    },
    "gelu-exact-f32-convert-dtypes": {
        "compiler_options": ["--torq-disable-host", "--torq-disable-css",
                             "--torq-convert-dtypes", "--torq-convert-io-dtype"],
        "reference": "onnx_fp32_reference_results", "input_range": [-8, 8],
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.001},
    },
    # GELU can produce tiny values in the far negative tail, where the true result is already
    # effectively zero. Observed: expected -1.611188e-7, observed -0.0.
    "gelu-gemma": {"comparison": {"epsilon": 2e-5}, "reference": "numpy_gelu_reference_results"},
    # Each bf16 step of the chain rounds at different points on Torq and in the llvm-cpu reference
    # (0.0042 % relL2): 1-ulp differences, and up to 0.003 in the negative tail, where 1 + tanh(x)
    # cancels in bf16 and the relative difference reaches 1. The bug this case guards against
    # returned x / 4 (79 % relL2).
    "gelu-tanh-const-first-bf16": {
        "comparison": {"use_abs_tol_gate": True, "fp_abs_tol_frac": 0.001},
    },
}
