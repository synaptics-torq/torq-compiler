#pragma once

#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "torq/Dialect/TorqHL/TorqHLAttrs.h"
#include <unordered_map>

namespace mlir::syna::torq {

using ExecutorMap = std::unordered_map<std::string, torq_hl::Executor>;
inline constexpr llvm::StringLiteral kDtypeBoundaryLocName = "dtype conversion";

StringRef getExecutorMapPath();
FailureOr<ExecutorMap> loadExecutorMap(StringRef executorMapFile);
std::string extractExecutorLocationKey(Location loc);

torq_hl::Executor getTargetExecutor(Operation *op);
torq_hl::Executor getTargetExecutor(Operation *op, torq_hl::Executor defaultExecutor);
void setTargetExecutorAttr(Operation *op, torq_hl::Executor executor);
void removeCompileTimeConst(Operation *op, RewriterBase &rewriter);
FailureOr<Value> createCompileTimeConstOp(Operation *op, RewriterBase &rewriter);
bool isCompileTimeConst(Operation *op);
SmallVector<Value> collectAllCompileTimeConstOps(Operation *op);
void setCompileTimeConstAttr(Operation *op);
bool isCompileTimeConstAttr(Operation *op);
void removeCompileTimeConstAttr(Operation *op);

} // namespace mlir::syna::torq
