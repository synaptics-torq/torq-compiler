// Copyright 2024 SYNAPTICS inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TorqUtils.h"
#include "ExecutorAssignment.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "llvm/Support/Debug.h"

llvm::cl::list<std::string> clExecuteOnHost(
    "torq-execute-on-host", llvm::cl::desc("Force operation execution on host"),
    llvm::cl::ZeroOrMore, llvm::cl::CommaSeparated, llvm::cl::callback([](const std::string &Str) {
        llvm::dbgs() << "*** Forced Host Execution: " << Str << "\n";
    })
);

llvm::cl::list<std::string> clExecuteOnCSS(
    "torq-execute-on-css", llvm::cl::desc("Force operation execution on CSS"), llvm::cl::ZeroOrMore,
    llvm::cl::CommaSeparated, llvm::cl::callback([](const std::string &Str) {
        if (llvm::is_contained(clExecuteOnHost, Str)) {
            llvm::errs() << "*** Conflict Host/CSS Execution: " << Str << "\n";
            exit(1);
        }
        llvm::dbgs() << "*** Forced CSS Execution: " << Str << "\n";
    })
);

namespace mlir::syna {

namespace torq {

FailureOr<SmallVector<func::FuncOp>> getDispatchFunctions(ModuleOp module) {
    auto funcs = llvm::to_vector(module.getOps<func::FuncOp>());
    if (funcs.size() == 1)
        return funcs;
    auto variant = module->getParentOfType<iree_compiler::IREE::HAL::ExecutableVariantOp>();
    if (funcs.empty() || !variant)
        return module.emitOpError("expected a single function in the module");
    SmallVector<func::FuncOp> ordered(funcs.size());
    for (auto exportOp : variant.getOps<iree_compiler::IREE::HAL::ExecutableExportOp>()) {
        auto funcOp = module.lookupSymbol<func::FuncOp>(exportOp.getSymName());
        auto ordinal = exportOp.getOrdinalAttr();
        if (!funcOp || !ordinal || ordinal.getInt() >= (int64_t)ordered.size() ||
            ordered[ordinal.getInt()])
            return exportOp.emitOpError("expected one function per export, with ordinals 0 to ")
                   << ordered.size() - 1;
        ordered[ordinal.getInt()] = funcOp;
    }
    if (llvm::is_contained(ordered, nullptr))
        return module.emitOpError("expected an export for every function");
    return ordered;
}

std::string getCpuProgramPrefix(func::FuncOp funcOp) {
    auto module = funcOp->getParentOfType<ModuleOp>();
    return llvm::range_size(module.getOps<func::FuncOp>()) > 1 ? funcOp.getName().str() + "_" : "";
}

std::pair<bool, LogicalResult>
setTargetExecutorIfForced(Operation *op, PatternRewriter &rewriter, std::string opName) {
    if (llvm::is_contained(clExecuteOnHost, opName)) {
        if (getTargetExecutor(op) != torq_hl::Executor::Host) {
            setTargetExecutorAttr(op, torq_hl::Executor::Host);
            return {true, success()};
        }
        return {true, rewriter.notifyMatchFailure(op, "target executor is Host")};
    }
    if (llvm::is_contained(clExecuteOnCSS, opName)) {
        if (getTargetExecutor(op) != torq_hl::Executor::CSS) {
            setTargetExecutorAttr(op, torq_hl::Executor::CSS);
            return {true, success()};
        }
        return {true, rewriter.notifyMatchFailure(op, "target executor is CSS")};
    }
    return {false, failure()};
}

} // namespace torq
} // namespace mlir::syna
