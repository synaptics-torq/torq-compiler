// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "torq/Dialect/TorqHL/TorqHLDialect.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/Pass.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/MemoryUtils.h"
#include "torq/Utils/TorqUtils.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-assign-nss-programs-addresses"

extern llvm::cl::opt<int> clMaxNssProgramsSize;

namespace mlir::syna::torq {

LogicalResult
measureBlockSizes(torq_hl::CreateInvocationOp createInvocationOp, bool isDispatchLast);
LogicalResult resolveGetBlockReadAddresses(torq_hl::CreateInvocationOp createInvocationOp);
LogicalResult updateGetBlockOperations(torq_hl::CreateInvocationOp createInvocationOp);

namespace {

class AssignNSSProgramsAddressesPass
    : public impl::AssignNSSProgramsAddressesBase<AssignNSSProgramsAddressesPass> {
  public:
    using AssignNSSProgramsAddressesBase::AssignNSSProgramsAddressesBase;
    void runOnOperation() override;
};

FailureOr<SmallVector<torq_hl::CreateInvocationOp>> findNSSInvocations(FunctionOpInterface funcOp) {

    SmallVector<torq_hl::CreateInvocationOp> nssInvocations;

    for (auto invocationOp : funcOp.getFunctionBody().getOps<torq_hl::CreateInvocationOp>()) {

        if (invocationOp.getProgram().getType().getExecutor() != torq_hl::Executor::NSS) {
            continue;
        }

        auto programOp = invocationOp.getProgram().getDefiningOp<torq_hl::ProgramOp>();

        if (!programOp) {
            return invocationOp.emitError(
                "NSS program operand is not defined by a torq_hl::ProgramOp"
            );
        }

        nssInvocations.push_back(invocationOp);
    }

    return nssInvocations;
}

// Lay the programs out contiguously in XRAM starting from nssProgramBase, using their block_sizes,
// and set each invocation's xram_code_address. Returns the end of the laid-out range.
int64_t assignXramCodeAddresses(
    ArrayRef<torq_hl::CreateInvocationOp> nssInvocations, int64_t nssProgramBase
) {

    int64_t nextNssProgramAddress = nssProgramBase;

    for (auto invocationOp : nssInvocations) {

        auto programOp = invocationOp.getProgram().getDefiningOp<torq_hl::ProgramOp>();

        assert(
            programOp.getBlockSizes() && "block_sizes missing: SegmentNSSPrograms must run first"
        );

        nextNssProgramAddress = llvm::alignTo(nextNssProgramAddress, 4);

        invocationOp.setXramCodeAddress(nextNssProgramAddress);

        nextNssProgramAddress += programOp.getBlockOffsets().back();
    }

    return nextNssProgramAddress;
}

// Places the NSS programs of `funcOp` from nssProgramBase and returns the end of their range.
static FailureOr<int64_t>
assignNSSProgramsAddresses(func::FuncOp funcOp, int64_t nssProgramBase, int64_t maxAddress) {

    auto nssInvocations = findNSSInvocations(funcOp);

    if (failed(nssInvocations)) {
        return failure();
    }

    // Assign provisional addresses from the upper-bound block sizes so the programs
    // can be compiled. The compiled size of each block is address-independent, so
    // the real addresses can be assigned afterwards.
    assignXramCodeAddresses(nssInvocations.value(), nssProgramBase);

    for (auto invocationOp : nssInvocations.value()) {
        if (failed(resolveGetBlockReadAddresses(invocationOp))) {
            return failure();
        }
    }

    for (auto invocationOp : nssInvocations.value()) {
        // the dispatch-last program (IR order is execution order) carries
        // the cross-dispatch preload tail on its chain end; reserve its room
        bool isDispatchLast = invocationOp == nssInvocations.value().back();
        if (failed(measureBlockSizes(invocationOp, isDispatchLast))) {
            return failure();
        }
    }

    // the final assignment, now from the measured sizes
    int64_t nextNssProgramAddress = assignXramCodeAddresses(nssInvocations.value(), nssProgramBase);

    if (nextNssProgramAddress > maxAddress) {
        return funcOp.emitError(
            "Not enough space available for NSS programs (required " +
            std::to_string(nextNssProgramAddress - nssProgramBase) + " bytes, available " +
            std::to_string(maxAddress - nssProgramBase) +
            " bytes) (this can be increased with the --torq-max-nss-programs-size option)"
        );
    }

    for (auto invocationOp : nssInvocations.value()) {
        if (failed(updateGetBlockOperations(invocationOp))) {
            return failure();
        }
    }

    return nextNssProgramAddress;
}

void AssignNSSProgramsAddressesPass::runOnOperation() {

    auto funcOps = getDispatchFunctions(getOperation());

    if (failed(funcOps)) {
        signalPassFailure();
        return;
    }

    // The functions of an executable share the NSS program range reserved in the
    // AssignAddressesPass: each function's programs follow the previous function's.
    int64_t nssProgramBase =
        funcOps->front()->getAttrOfType<IntegerAttr>("torq-nss-program-base").getInt();
    int64_t maxNssProgramAddress = nssProgramBase + clMaxNssProgramsSize;

    for (auto funcOp : *funcOps) {
        auto end = assignNSSProgramsAddresses(funcOp, nssProgramBase, maxNssProgramAddress);
        if (failed(end)) {
            signalPassFailure();
            return;
        }
        nssProgramBase = *end;
    }
}

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createAssignNSSProgramsAddressesPass() {
    return std::make_unique<AssignNSSProgramsAddressesPass>();
}

} // namespace mlir::syna::torq
