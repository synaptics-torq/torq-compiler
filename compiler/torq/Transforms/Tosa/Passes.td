// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TORQ_TRANSFORMS_TOSA_PASSES_TD_
#define TORQ_TRANSFORMS_TOSA_PASSES_TD_

include "mlir/Pass/PassBase.td"

def OptimizeTosaForTorq :
    InterfacePass<"torq-optimize-tosa-for-torq", "mlir::FunctionOpInterface"> {

  let summary = "Rewrites TOSA operations in a form more suitable for execution on Torq";
  let description = [{
    TOSA to TOSA rewrites that put TOSA operations in a form the Torq kernels support. They run
    before the upstream TOSA decompositions and the lowering to linalg.
  }];

  let constructor = "mlir::syna::torq::createOptimizeTosaForTorqPass()";

  let dependentDialects = [
    "tensor::TensorDialect",
    "tosa::TosaDialect"
  ];
}

def EliminateInputQuantizePrefix :
    InterfacePass<"torq-rewrite-raw-int8-input", "mlir::FunctionOpInterface"> {

  let summary = "Removes the fp32-to-int8 input quantization prefix in front of the first conv2d";
  let description = [{
    For a normalized NCHW image input quantized by a scale near 255 and zero point -128,
    accept NCHW i8 samples (UINT8 pixels minus 128) directly. Only the matching
    mul/cast/add/cast chain is removed; the NCHW-to-NHWC transpose remains.
    The host is responsible for providing correctly encoded input. Different floating-point
    rounding in the original path can produce different quantized values.
  }];

  let constructor = "mlir::syna::torq::createEliminateInputQuantizePrefixPass()";

  let dependentDialects = [
    "func::FuncDialect",
    "tosa::TosaDialect"
  ];
}

#endif // TORQ_TRANSFORMS_TOSA_PASSES_TD_
