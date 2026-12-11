# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Source-model tools: importing, shape conversion, and extraction.

The domain boundary for working from source models (``.onnx`` / ``.tflite``)
before compilation: ``importers`` convert source models to MLIR,
``shape_conversion`` makes dynamic TFLite models static, ``input_conversion``
turns images into input tensors, and ``extraction`` splits models into layers
and subgraphs.  Model dtypes are narrowed by the compiler's
``--torq-convert-dtypes`` pass, not by rewriting the source model.
"""
