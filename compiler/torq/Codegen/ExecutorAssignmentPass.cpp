// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"
#include "torq/Codegen/Passes.h"
#include "torq/Dialect/TorqHL/TorqHLDialect.h"
#include "torq/Utils/ExecutorAssignment.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"

#include <optional>

#define DEBUG_TYPE "torq-executor-assignment"

namespace mlir::syna::torq {

namespace {

class ExecutorAssignmentPass : public impl::ExecutorAssignmentBase<ExecutorAssignmentPass> {
  public:
    ExecutorAssignmentPass() = default;
    explicit ExecutorAssignmentPass(std::string executorMap) {
        executorMapFile = std::move(executorMap);
    }
    ExecutorAssignmentPass(const ExecutorAssignmentPass &pass) {}

    void runOnOperation() override;

  private:
    std::string generateOpIdentifier(Operation *op);

    // Cache the loaded executor map across function invocations
    std::optional<FailureOr<ExecutorMap>> cachedMap;
};

std::string ExecutorAssignmentPass::generateOpIdentifier(Operation *op) {
    // Generate unique identifier for operation
    // Use file:line:column location as key
    auto locKey = extractExecutorLocationKey(op->getLoc());
    if (!locKey.empty()) {
        return locKey;
    }

    // Fallback: use operation type + pointer (should not reach here if MLIR has proper locations)
    std::string fallbackName;
    llvm::raw_string_ostream os(fallbackName);
    os << op->getName().stripDialect();
    os << "_" << reinterpret_cast<uintptr_t>(op);
    return fallbackName;
}

void ExecutorAssignmentPass::runOnOperation() {
    auto funcOp = getOperation();

    // Load and cache the executor map on first use
    if (!cachedMap) {
        cachedMap = loadExecutorMap(executorMapFile);
    }
    const auto &mapOrErr = *cachedMap;
    if (failed(mapOrErr)) {
        return signalPassFailure();
    }

    auto &executorMap = *mapOrErr;
    if (executorMap.empty()) {
        LLVM_DEBUG(
            llvm::dbgs(
            ) << "[ExecutorAssignmentPass] No executor map provided, using default behavior\n";
        );
        return;
    }

    LLVM_DEBUG({
        llvm::dbgs() << "[ExecutorAssignmentPass] Loaded " << executorMap.size()
                     << " executor assignments\n";
        for (const auto &[name, executor] : executorMap) {
            llvm::dbgs() << "[ExecutorAssignmentPass]   Map entry: " << name << " -> "
                         << stringifyExecutor(executor) << "\n";
        }
    });

    int assignedCount = 0;
    int skippedCount = 0;
    int linalgCount = 0;
    int tensorCount = 0;

    // Assign executors based on the map
    funcOp.walk([&](Operation *op) {
        std::string dialect = op->getDialect()->getNamespace().str();

        // Skip operations that don't support executor assignment
        if (dialect != linalg::LinalgDialect::getDialectNamespace() &&
            dialect != tensor::TensorDialect::getDialectNamespace()) {
            return;
        }

        if (dialect == linalg::LinalgDialect::getDialectNamespace()) {
            linalgCount++;
        }
        else {
            tensorCount++;
        }

        // Get operation identifier
        std::string opName = generateOpIdentifier(op);
        LLVM_DEBUG(llvm::dbgs() << "[ExecutorAssignmentPass] Checking op: " << opName
                                << " (dialect: " << dialect << ")\n";);

        auto it = executorMap.find(opName);
        if (it != executorMap.end()) {
            auto executor = it->second;
            setTargetExecutorAttr(op, executor);
            assignedCount++;
            LLVM_DEBUG(llvm::dbgs() << "[ExecutorAssignmentPass] Assigned " << opName << " to "
                                    << stringifyExecutor(executor) << "\n";);
        }
        else {
            skippedCount++;
            LLVM_DEBUG(llvm::dbgs()
                           << "[ExecutorAssignmentPass] Op " << opName << " NOT found in map\n";);
        }
    });

    LLVM_DEBUG(llvm::dbgs() << "[ExecutorAssignmentPass] Summary: linalg=" << linalgCount
                            << " tensor=" << tensorCount << " assigned=" << assignedCount
                            << " skipped=" << skippedCount << "\n";);
    LLVM_DEBUG(llvm::dbgs() << "ExecutorAssignmentPass: assigned=" << assignedCount
                            << " skipped=" << skippedCount << "\n";);
}

} // namespace

std::unique_ptr<OperationPass<func::FuncOp>> createExecutorAssignmentPass(StringRef executorMapPath
) {
    return std::make_unique<ExecutorAssignmentPass>(executorMapPath.str());
}

} // namespace mlir::syna::torq
