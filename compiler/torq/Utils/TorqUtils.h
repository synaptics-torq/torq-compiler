// Copyright 2024 SYNAPTICS inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "torq/Utils/HwInfo.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Block.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/Region.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/MathExtras.h"

#include <optional>

#ifndef TORQ_EXPERIMENTAL_LINALG_CONV_TILING
// If != 0 enable experimental linalg conv tiling (1: per channel tiling, 2: y-axis tiling)
#define TORQ_EXPERIMENTAL_LINALG_CONV_TILING 0
#endif

extern llvm::cl::list<std::string> clExecuteOnHost;
extern llvm::cl::list<std::string> clExecuteOnCSS;

namespace mlir::syna {

namespace torq {

/// @return dividend / divisor rounded upward
constexpr uint32_t div_ceil(uint32_t dividend, uint32_t divisor) {
    return llvm::divideCeil(dividend, divisor);
}

/// @return val rounded upward to alignment a
constexpr uint32_t align_ceil(uint32_t val, uint32_t a) { return llvm::alignTo(val, a); }

/// Returns the midpoint rounded toward min. Requires min <= max and
/// max - min to be representable in int64_t.
inline int64_t midpoint(int64_t min, int64_t max) { return min + ((max - min) / 2); }

template <typename IntegerT> IntegerT doubleToInt(double value) {
    constexpr int intMin = std::numeric_limits<IntegerT>::min();
    constexpr int intMax = std::numeric_limits<IntegerT>::max();
    assert(!std::isnan(value) && !std::isinf(value));
    assert(value >= intMin);
    assert(value <= intMax);
    return static_cast<IntegerT>(value);
}

/// The dispatch functions of `module`, one per export of its executable variant, in export
/// ordinal order. A module with a single function needs no variant.
FailureOr<SmallVector<func::FuncOp>> getDispatchFunctions(ModuleOp module);

/// The prefix of the CPU program and host code symbols of `funcOp`: the function name when its
/// module has several functions, otherwise empty.
std::string getCpuProgramPrefix(func::FuncOp funcOp);

std::pair<bool, LogicalResult>
setTargetExecutorIfForced(Operation *op, PatternRewriter &rewriter, std::string opName);

/// True if the rank-4 shapes describe integer sampling with unchanged batch
/// and channels. A downsample is valid when its last sampled input coordinate
/// is in bounds. Upsample output sizes are exactly input * scale. `nhwc`
/// selects the channel axis.
inline bool matchesResizeShape(
    llvm::ArrayRef<int64_t> input, llvm::ArrayRef<int64_t> output, int64_t scaleH, int64_t scaleW,
    bool nhwc, bool downsample
) {
    if (input.size() != 4 || output.size() != 4 || scaleH <= 0 || scaleW <= 0) {
        return false;
    }
    int channelDim = nhwc ? 3 : 1;
    int heightDim = nhwc ? 1 : 2;
    int widthDim = nhwc ? 2 : 3;
    if (input[0] != output[0] || input[channelDim] != output[channelDim]) {
        return false;
    }
    int64_t largerH = downsample ? input[heightDim] : output[heightDim];
    int64_t smallerH = downsample ? output[heightDim] : input[heightDim];
    int64_t largerW = downsample ? input[widthDim] : output[widthDim];
    int64_t smallerW = downsample ? output[widthDim] : input[widthDim];
    if (downsample) {
        bool heightInBounds =
            smallerH == 0 || (largerH > 0 && smallerH - 1 <= (largerH - 1) / scaleH);
        bool widthInBounds =
            smallerW == 0 || (largerW > 0 && smallerW - 1 <= (largerW - 1) / scaleW);
        return heightInBounds && widthInBounds;
    }
    return largerH % scaleH == 0 && largerH / scaleH == smallerH && largerW % scaleW == 0 &&
           largerW / scaleW == smallerW;
}

} // namespace torq

} // namespace mlir::syna
