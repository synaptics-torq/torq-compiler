#pragma once

#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Serialization/DescGen.h"

namespace mlir::syna::torq {

// Exact CFG/NDL split of a slice program, recorded by SizeSliceCodeSections before
// XRAM layout and honoured by CompileSliceInvocations.
constexpr StringLiteral kSliceCfgSizeAttr = "torq.slice_cfg_size";
constexpr StringLiteral kSliceNdlSizeAttr = "torq.slice_ndl_size";

FailureOr<torq_hl::StartProgramOp> findStartProgramOp(torq_hl::CreateInvocationOp createInvocationOp
);

LogicalResult updateCode(DescGen &_npu, uint32_t xramAddress, SmallVector<int8_t> &code);

} // namespace mlir::syna::torq