// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "mlir/IR/PatternMatch.h"

namespace mlir::syna::torq {

// Lowers a transpose conv with a stride on one spatial axis to one stride-1 phase conv.
void populateTransposeConvPhaseConvPatterns(MLIRContext *context, RewritePatternSet &patterns);

// Splits a stride-2 transpose conv into four stride-1 phase convs.
void populateTransposeConvStride2PhaseSplitPatterns(
    MLIRContext *context, RewritePatternSet &patterns
);

// Re-fuses the per-channel decomposition of a depthwise conv (C single-channel
// slice+conv2d+rescale ops and a concat) back into one tosa.depthwise_conv2d.
void populateFusePerChannelDepthwiseConvPatterns(MLIRContext *context, RewritePatternSet &patterns);

} // namespace mlir::syna::torq
