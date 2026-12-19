#pragma once

#include "torq/Dialect/TorqHL/TorqHLAttrs.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"

#include "mlir/IR/SymbolTable.h"

namespace mlir::syna::torq {

using InvocationValue = TypedValue<torq_hl::InvocationType>;
using InvocationArguments = SmallVector<Value>;
using InvocationReturns = SmallVector<Value>;

struct WalkExecutionOptions {

    /// whether the invocation should be walked into
    std::function<bool(torq_hl::StartProgramOp, InvocationValue, const IRMapping &)> walkInto;

    /// an invocation is started
    std::function<LogicalResult(torq_hl::StartProgramOp, InvocationValue, const IRMapping &)>
        onStart;

    /// an invocation has been waited for
    std::function<LogicalResult(torq_hl::WaitProgramOp, InvocationValue, InvocationReturns)>
        onFinish;

    /// an operation is executed in a given invocation
    /// onExecute receives the current mapping. The mapping contains:
    ///   - block arguments (mapped via NextOp)
    ///   - wait program / return op results
    ///   - all intermediate op results (mapped during walk)
    /// Callbacks should use mapping.lookup() — missing keys indicate a bug
    /// in walkExecution and will trigger an assertion failure.
    std::function<LogicalResult(Operation *, InvocationValue, const IRMapping &)> onExecute;
};

/// simulate the execution of the program following any start_program operation
/// and notify the events object about the execution events
LogicalResult walkExecution(Operation *op, WalkExecutionOptions options);

/// Returns the invocation for the NSS program containing op. The program
/// result must have one use, a torq_hl.create_invocation op.
InvocationValue getNssInvocation(Operation *op);

/// Resolves the executor ID of invocation in contextInvocation.
/// Returns std::nullopt if the ID cannot be resolved.
std::optional<int64_t> getExecutorId(InvocationValue invocation, InvocationValue contextInvocation);

/// Returns true when the value (looking through views and block arguments) is a
/// program code block produced by a torq_hl.get_block op. The XRAM addresses such
/// values read from are assigned and resolved by AssignNSSProgramsAddresses, not by
/// general address resolution.
bool isGetBlockValue(Value value);

/// Resolves static addresses and caches results and symbol lookups.
/// Create a new resolver after changing the IR it has queried.
class AddressResolver {
  public:
    /// Resolves the base address of value, optionally in an invocation context.
    /// Returns std::nullopt if the address cannot be resolved.
    std::optional<int64_t> getAddress(Value value, InvocationValue invocation = nullptr);

    /// Returns the first byte address of a memref, including its layout offset.
    /// Returns std::nullopt if the base address cannot be resolved in the
    /// given context or the offset is dynamic.
    std::optional<int64_t> getDataStartAddress(Value value, InvocationValue invocation = nullptr);

    /// Returns the first byte address as seen by executor. Returns std::nullopt
    /// if the address cannot be resolved or executor cannot access the memory
    /// space.
    std::optional<int64_t> getExecutorDataStartAddress(
        torq_hl::Executor executor, Value value, InvocationValue invocation = nullptr
    );

    /// Returns the first byte address as seen by CDMA. Returns std::nullopt
    /// if the address cannot be resolved or CDMA cannot access the memory space.
    std::optional<int64_t>
    getCdmaDataStartAddress(Value value, InvocationValue invocation = nullptr);

  private:
    DenseMap<std::pair<Value, InvocationValue>, std::optional<int64_t>> addresses;
    SymbolTableCollection symbolTables;
};

/// Single-query form of AddressResolver::getAddress, for callers that resolve one value while
/// mutating the IR
std::optional<int64_t> getAddress(Value value, InvocationValue invocation = nullptr);

} // namespace mlir::syna::torq
