// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "Passes.h"

#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/Stream/IR/StreamDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilDialect.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Pass/Pass.h"
#include "torq/Dialect/TorqHL/TorqHLDialect.h"

namespace mlir::syna::torq {

#define GEN_PASS_DECL

#define GEN_PASS_DEF_APPLYTORQWRAPPER
#define GEN_PASS_DEF_CONVERTNHWCOPTONCHW
#define GEN_PASS_DEF_RAISERESIZENEARESTNEIGHBOR
#define GEN_PASS_DEF_FOLDUNITEXTENTWRAPPER
#define GEN_PASS_DEF_FOLDCONSTANTS
#define GEN_PASS_DEF_MAKESINGLEDISPATCH
#define GEN_PASS_DEF_GENERALIZELINALGNAMEDOPS
#define GEN_PASS_DEF_OPTIMIZELINALGFORTORQ
#define GEN_PASS_DEF_OPTIMIZETRANSPOSELAYOUT
#define GEN_PASS_DEF_TORQCONVERTF16TOBF16
#define GEN_PASS_DEF_TORQDEMOTEF32TOBF16
#define GEN_PASS_DEF_TORQDEMOTEI64TOI32
#define GEN_PASS_DEF_TORQCONVERTALLDTYPES
#define GEN_PASS_DEF_ANNOTATELINALGAFFINITIES
#define GEN_PASS_DEF_OUTLINETORQDISPATCHES
#define GEN_PASS_DEF_TORQNARROWWEIGHTCONST
#define GEN_PASS_DEF_ANNOTATETIEDOPERANDS
#define GEN_PASS_DEF_UNROLLSTATICSCFFORLOOPS
#define GEN_PASS_DEF_SINGLEPIXELCONVTOMATMUL
#define GEN_PASS_DEF_TORQANNOTATETORQRESOURCES
#define GEN_PASS_DEF_DECOMPOSECONVTOSPACETODEPTH
#define GEN_PASS_DEF_SPLITSMALLCHANNELTRANSPOSE
#define GEN_PASS_DEF_REMOVEISNAN
#define GEN_PASS_DEF_BROADCASTELEMENTWISEINPUTS
#define GEN_PASS_DEF_COLLAPSEUNROLLEDCONCAT

#include "torq/Transforms/Linalg/Passes.h.inc"

} // namespace mlir::syna::torq
