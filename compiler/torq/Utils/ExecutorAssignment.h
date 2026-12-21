#pragma once

#include "mlir/IR/PatternMatch.h"
#include "mlir/Support/LogicalResult.h"
#include "torq/Dialect/TorqHL/TorqHLAttrs.h"
#include "llvm/ADT/StringRef.h"
#include <unordered_map>

namespace mlir::syna::torq {

/// Executor assignments keyed by extractExecutorLocationKey().
using ExecutorMap = std::unordered_map<std::string, torq_hl::Executor>;
inline constexpr llvm::StringLiteral kDtypeBoundaryLocName = "dtype conversion";

// Tile-fit probe marker on a function arg that stands for a value the dispatch computes from
// constants only. createCompileTimeConstOp cannot see its producers, so it keeps it constant.
inline constexpr llvm::StringLiteral kProbeComputedArgAttr = "torq.probe_computed";

/// Returns the configured executor map path, or an empty string if unset.
StringRef getExecutorMapPath();

/// Loads assignments from a compiler or discovery JSON file. For a .json
/// input, prefers a sibling _compiler.json file when present. An empty
/// path returns an empty map. Returns failure for an unreadable file or
/// an invalid top-level structure, and skips unrecognized entries.
FailureOr<ExecutorMap> loadExecutorMap(StringRef executorMapFile);

/// Returns the line:column key of a location, as used in ExecutorMap.
/// Searches call sites (callee first, then caller) and fused locations. A
/// name location returns its name without searching its child location.
/// Returns an empty string if no key is found.
std::string extractExecutorLocationKey(Location loc);

/// Returns the assigned executor, defaulting to Slice.
torq_hl::Executor getTargetExecutor(Operation *op);

/// Returns the assigned executor or defaultExecutor if none is assigned.
torq_hl::Executor getTargetExecutor(Operation *op, torq_hl::Executor defaultExecutor);

/// Records the executor on op for subsequent lowering.
void setTargetExecutorAttr(Operation *op, torq_hl::Executor executor);

/// Replaces a compile-time constant boundary with its input. Leaves other
/// operations unchanged.
void removeCompileTimeConst(Operation *op, RewriterBase &rewriter);

/// Creates a torq_hl.compile_input_to_const boundary for result zero of op
/// and assigns op, its nested ops and its producers to Host. Reuses an
/// existing boundary when op is one, and rewires operands of the producers
/// past existing boundaries. Returns the boundary's output; uses of the
/// result are not replaced. Fails, without changing the IR, for a null op
/// or a dependency on a dispatch input: a dispatch load, or a function
/// argument not marked kProbeComputedArgAttr.
FailureOr<Value> createCompileTimeConstOp(Operation *op, RewriterBase &rewriter);

/// Returns true if op is a torq_hl.compile_input_to_const boundary.
bool isCompileTimeConst(Operation *op);

/// Walks op for compile-time constant boundaries and collects result zero
/// of their underlying defining operations, following nested boundaries.
/// Skips a boundary whose underlying input is a block argument. A chain of
/// nested boundaries yields its value once per boundary.
SmallVector<Value> collectAllCompileTimeConstOps(Operation *op);

/// Marks op for compile-time evaluation with a boolean attribute.
void setCompileTimeConstAttr(Operation *op);

/// Returns true if op carries the compile-time constant marker attribute.
bool isCompileTimeConstAttr(Operation *op);

/// Clears the compile-time constant marker attribute on op.
void removeCompileTimeConstAttr(Operation *op);

} // namespace mlir::syna::torq
