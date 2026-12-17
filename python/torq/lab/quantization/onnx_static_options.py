# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Shared command-line options for ONNX static quantization.

This module is outside the ``onnx.static`` package on purpose: importing that package loads
``onnxruntime.quantization``, and the ``torq.testing`` plugin adds these options at every pytest
start.
"""

# Flag specs (name, kwargs_for_add_argument) for the static quantization format
# options accepted by every CLI surface (``torq-lab quantize static``,
# ``torq-gen-config quantize``, gen-config discover/run, and the ``--quantize``
# pytest options), so the same flags and help text are used everywhere.
_STATIC_QUANT_FLAGS = [
    (
        "--per-channel",
        {
            "action": "store_true",
            "default": False,
            "help": "Use per-channel weight quantization",
        },
    ),
    (
        "--full-integer",
        {
            "action": "store_true",
            "default": False,
            "help": "Rewrite I/O to integer (remove input Q and output DQ nodes)",
        },
    ),
    (
        "--quant-format",
        {
            "default": "qdq",
            "choices": ["qdq", "qoperator", "hybrid"],
            "help": (
                "ONNX quantization format: qdq (default), qoperator, or hybrid. "
                "Hybrid picks qoperator for ops with good qoperator support "
                "(Conv, Add, MatMul, ...) and qdq for the rest, applied per layer."
            ),
        },
    ),
    (
        "--quant-dtype",
        {
            "default": "A8W8",
            "choices": ["A8W8"],
            "help": (
                "Quantized activation/weight integer dtype combination "
                "(case-insensitive). Currently only A8W8 is supported."
            ),
        },
    ),
]

# Common option specs shared by the CLI and the test suite so the same flags
# are accepted everywhere. Each entry is (name, kwargs_for_add_argument).
ONNX_STATIC_QUANTIZATION_OPTIONS = [
    (
        "--quantize",
        {
            "action": "store_true",
            "default": False,
            "help": "Quantize ONNX models/layers to int8 before testing",
        },
    ),
] + _STATIC_QUANT_FLAGS


def add_onnx_static_quantization_args(parser):
    """Add the shared ONNX static quantization flags to an argparse parser."""
    for name, kwargs in ONNX_STATIC_QUANTIZATION_OPTIONS:
        parser.add_argument(name, **kwargs)
    return parser


def add_onnx_static_quantization_options(parser):
    """Add the shared ONNX static quantization flags to a pytest parser."""
    for name, kwargs in ONNX_STATIC_QUANTIZATION_OPTIONS:
        parser.addoption(name, **kwargs)
    return parser
