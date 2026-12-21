// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Codegen/PrefetchPassUtils.h"
#include "torq/Codegen/Passes.h"

#include "mlir/IR/Diagnostics.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/Support/Threading.h"

#include <set>

#define DEBUG_TYPE "torq-prefetch-inputs"

namespace mlir::syna::torq {

// Defined in CompileNSSInvocationsPass.cpp.
extern llvm::cl::opt<unsigned> clDmaInMtu;
extern llvm::cl::opt<unsigned> clDmaOutMtu;

/// True if the alloc lives in LRAM (the buffers we care about prefetching).
bool isLramAlloc(memref::AllocOp allocOp) {
    return getEncodingMemorySpace(allocOp.getType()) == torq_hl::MemorySpace::Lram;
}

/// Byte footprint of a statically-shaped LRAM alloc (0 for dynamic shapes,
/// which we conservatively never touch).
int64_t lramAllocBytes(memref::AllocOp allocOp) {
    auto memrefType = allocOp.getType();
    if (!memrefType.hasStaticShape()) {
        return 0;
    }
    return getEncodedTotalSizeBytes(memrefType);
}

/// Follow view/reshape ops back to the value that actually owns the storage.
Value resolveMemRefBase(Value memref) {
    while (Operation *defOp = memref.getDefiningOp()) {
        if (isDerivedMemRefOperation(defOp)) {
            memref = getDerivedMemRefBase(defOp).get();
            continue;
        }
        break;
    }
    return memref;
}

/// Return the underlying LRAM alloc backing `memref`, or null if there is none.
memref::AllocOp getBaseAlloc(Value memref) {
    Value base = resolveMemRefBase(memref);
    return base.getDefiningOp<memref::AllocOp>();
}

/// Return the first wait_program (after `startOp`) that waits on the same
/// invocation, or null. The IR is not mutated during planning, so walking the
/// block by IR order here is stable.
/// Collect the programs of the block in program order, in one scan: a wait completes
/// the program of the last start on its invocation.
SmallVector<Program> collectPrograms(ArrayRef<Operation *> order) {
    SmallVector<Program> programs;
    // The program of each started invocation that has no wait yet.
    llvm::DenseMap<Value, size_t> pending;
    for (Operation *op : order) {
        if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(op)) {
            pending[startOp.getInvocation()] = programs.size();
            programs.push_back(Program{startOp, {}});
        }
        else if (auto waitOp = dyn_cast<torq_hl::WaitProgramOp>(op)) {
            auto it = pending.find(waitOp.getInvocation());
            if (it != pending.end()) {
                programs[it->second].waitOp = waitOp;
                pending.erase(it);
            }
        }
    }
    // defensive: a start without a wait is not a program to schedule
    llvm::erase_if(programs, [](const Program &program) { return !program.waitOp; });
    LLVM_DEBUG(
        llvm::dbgs() << "[prefetch] collectPrograms found " << programs.size() << " programs\n"
    );
    return programs;
}

/// Ops that are pure setup and can always be relocated earlier without changing
/// semantics: view/reshape ops, constants, bindings, and the program-setup ops
/// (create_invocation just wires a program to an executor; program is
/// IsolatedFromAbove).
bool isPureProducer(Operation *op) {
    return isDerivedMemRefOperation(op) || isa<torq_hl::ConstOp, torq_hl::MapBindingOp,
                                               torq_hl::CreateInvocationOp, torq_hl::ProgramOp>(op);
}

/// Counts top-level DMA loads and stores in `funcOp`.
static size_t countDmaTransfers(FunctionOpInterface funcOp) {
    size_t count = 0;
    for (Operation &op : funcOp.getFunctionBody().front()) {
        if (isa<torq_hl::LoadOp, torq_hl::StoreOp>(op)) {
            ++count;
        }
    }
    return count;
}

/// A diagnostic handler that swallows the diagnostics of the calling thread. The handler is on
/// the context, which the functions compiling in parallel share, so it must leave their
/// diagnostics alone: swallowing one would hide why that function failed to compile.
static auto swallowThisThread() {
    return [ownerThreadId = llvm::get_threadid()](Diagnostic &) {
        return success(llvm::get_threadid() == ownerThreadId);
    };
}

/// Ground truth for a candidate order: run the allocation tail of the NSS pipeline,
/// the same builder the real pipeline uses, on a clone, and time what comes out,
/// swaps included. A failed allocation is not an error here, so its diagnostics are
/// swallowed.
AllocOutcome measureRealAllocation(FunctionOpInterface funcOp, int64_t poolSize) {
    AllocOutcome outcome;
    Operation *clonedOp = funcOp->clone();
    auto clone = cast<FunctionOpInterface>(clonedOp);
    const size_t transfersBefore = countDmaTransfers(clone);
    {
        ScopedDiagnosticHandler swallow(funcOp.getContext(), swallowThisThread());
        PassManager pm(funcOp.getContext(), clone->getName().getStringRef());
        pm.enableVerifier(false);
        addNssLramAllocationPasses(pm, /*isRealPipeline=*/true, poolSize);
        outcome.ok = succeeded(pm.run(clone));
    }
    if (outcome.ok) {
        outcome.noSwaps = countDmaTransfers(clone) <= transfersBefore;
        outcome.simulatedMakespan = simulateStream(clone);
    }
    clonedOp->erase();
    return outcome;
}

/// Marks the position of each op of a function on its clone, so the order of the clone maps
/// back to the ops of the function. The ops that a pass adds to the clone have no mark.
constexpr llvm::StringLiteral kStreamPositionAttr = "torq-prefetch-position";

/// Runs PrefetchConstantLoads on a clone, after AddDeallocation as in the allocation tail
/// (the pass reads the deallocations), and maps the order of the clone back to `funcOp`.
/// When `outcome` is non-null and the order changed, assigns LRAM addresses on the same
/// clone and fills `outcome`.
SmallVector<Operation *>
constantLoadsOrder(FunctionOpInterface funcOp, AllocOutcome *outcome, int64_t poolSize) {
    SmallVector<Operation *> original;
    for (Operation &op : funcOp.getFunctionBody().front()) {
        original.push_back(&op);
    }
    Operation *clonedOp = funcOp->clone();
    auto clone = cast<FunctionOpInterface>(clonedOp);
    Builder builder(funcOp.getContext());
    for (auto [i, op] : llvm::enumerate(clone.getFunctionBody().front())) {
        op.setAttr(kStreamPositionAttr, builder.getI64IntegerAttr(i));
    }
    SmallVector<Operation *> order;
    {
        ScopedDiagnosticHandler swallow(funcOp.getContext(), swallowThisThread());
        PassManager pm(funcOp.getContext(), clone->getName().getStringRef());
        pm.enableVerifier(false);
        pm.addPass(createAddDeallocationPass());
        pm.addPass(createPrefetchConstantLoadsPass());
        if (succeeded(pm.run(clone))) {
            for (Operation &op : clone.getFunctionBody().front()) {
                if (auto mark = op.getAttrOfType<IntegerAttr>(kStreamPositionAttr)) {
                    order.push_back(original[mark.getInt()]);
                }
            }
            if (outcome && !order.empty() && !llvm::equal(order, original)) {
                const size_t transfersBefore = countDmaTransfers(clone);
                PassManager allocPm(funcOp.getContext(), clone->getName().getStringRef());
                allocPm.enableVerifier(false);
                allocPm.addPass(createAssignLramAddressesPass(/*replan=*/true, poolSize));
                outcome->ok = succeeded(allocPm.run(clone));
                if (outcome->ok) {
                    outcome->noSwaps = countDmaTransfers(clone) <= transfersBefore;
                    outcome->simulatedMakespan = simulateStream(clone);
                }
            }
        }
    }
    clonedOp->erase();
    return order;
}

int64_t simulateStream(FunctionOpInterface funcOp) {
    llvm::DenseMap<Operation *, int64_t> programCycles;
    computeProgramCycles(funcOp, programCycles);
    Block &block = funcOp.getFunctionBody().front();
    llvm::DenseSet<Value> codeBuffers;
    for (Operation &op : block) {
        if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(&op)) {
            for (Value code : startOp.getCodeSections()) {
                codeBuffers.insert(resolveMemRefBase(code));
            }
        }
    }
    auto transferCycles = [](Operation *op, ArrayRef<int64_t> shape, int64_t elementSize,
                             unsigned mtu) -> int64_t {
        if (auto attr = op->getAttrOfType<IntegerAttr>(kAsyncDurationAttr)) {
            return attr.getInt();
        }
        return estimateDmaCycles(
            transferBytes(shape, elementSize), dmaThroughputBytesPerCycle(mtu)
        );
    };
    int64_t t = 0, dmaFree = 0;
    llvm::DenseMap<Value, int64_t> endOfInvocation;
    for (Operation &op : block) {
        if (auto loadOp = dyn_cast<torq_hl::LoadOp>(&op)) {
            int64_t cycles =
                transferCycles(&op, loadOp.getShape(), loadOp.getElementSizeBytes(), clDmaInMtu);
            if (codeBuffers.contains(resolveMemRefBase(loadOp.getOutput()))) {
                cycles = std::min<int64_t>(cycles, 90);
            }
            t = std::max(t, dmaFree) + cycles;
            dmaFree = t;
        }
        else if (auto storeOp = dyn_cast<torq_hl::StoreOp>(&op)) {
            t = std::max(t, dmaFree) +
                transferCycles(&op, storeOp.getShape(), storeOp.getElementSizeBytes(), clDmaOutMtu);
            dmaFree = t;
        }
        else if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(&op)) {
            torq_hl::ProgramOp programOp = getProgramOp(startOp);
            int64_t cycles = programOp ? programCycles.lookup(programOp.getOperation()) : 0;
            endOfInvocation[startOp.getInvocation()] = t + cycles;
            t += 1;
        }
        else if (auto waitOp = dyn_cast<torq_hl::WaitProgramOp>(&op)) {
            t = std::max(t, endOfInvocation.lookup(waitOp.getInvocation()));
        }
    }
    return std::max(t, dmaFree);
}

/// Rewrite the block so its ops appear in exactly the sequence `order`.
void applyOrderToBlock(ArrayRef<Operation *> order) {
    for (size_t i = 1; i < order.size(); ++i) {
        order[i]->moveAfter(order[i - 1]);
    }
}

/// Trace a start_program back to the torq_hl.program it launches, or null.
torq_hl::ProgramOp getProgramOp(torq_hl::StartProgramOp startOp) {
    Value invocation = startOp.getInvocation();
    auto createOp = invocation.getDefiningOp<torq_hl::CreateInvocationOp>();
    if (!createOp) {
        return {};
    }
    return createOp.getProgram().getDefiningOp<torq_hl::ProgramOp>();
}

/// Fill `programCycles` with each program's compute-cycle estimate, read straight
/// from the torq_hw.slice_profiling annotations written into every slice program body (max_cycle
/// per slice task). No clone or re-lowering: the slice programs are torq_hw with cycle annotations
/// by the time this pass runs. Returns false if no annotation is present, in which case there
/// is no window budget to fill and the caller leaves the block alone.
bool computeProgramCycles(
    FunctionOpInterface funcOp, llvm::DenseMap<Operation *, int64_t> &programCycles
) {
    bool sawProfiling = false;
    funcOp->walk([&](torq_hl::ProgramOp programOp) {
        int64_t cycles = 0;
        programOp.walk([&](torq_hw::SliceProfilingOp prof) {
            cycles += static_cast<int64_t>(prof.getMaxCycle());
            sawProfiling = true;
        });
        programCycles[programOp.getOperation()] = cycles;
    });
    return sawProfiling;
}

/// DMA transfer cycles for one load, read from the "torq-async-duration-cycles"
/// attribute. Returns 0 if the load is not annotated
int64_t dmaCyclesForLoad(torq_hl::LoadOp loadOp) {
    if (auto attr = loadOp->getAttrOfType<IntegerAttr>(kAsyncDurationAttr)) {
        return attr.getInt();
    }
    return 0;
}

Extent extentOf(Value view) {
    Extent e;
    e.base = resolveMemRefBase(view);
    auto type = dyn_cast<MemRefType>(view.getType());
    if (!type || !type.hasStaticShape()) {
        return e;
    }
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(type.getStridesAndOffset(strides, offset)) || ShapedType::isDynamic(offset)) {
        return e;
    }
    int64_t hi = offset;
    for (auto [size, stride] : llvm::zip(type.getShape(), strides)) {
        if (ShapedType::isDynamic(stride) || stride < 0) {
            return e;
        }
        if (size == 0) {
            return e;
        }
        hi += (size - 1) * stride;
    }
    e.lo = offset;
    e.hi = hi;
    return e;
}

bool overlaps(const Extent &a, const Extent &b) {
    return a.base == b.base && a.lo <= b.hi && b.lo <= a.hi;
}

/// What a program touches in LRAM, from its start_program.
SmallVector<Access> programAccesses(torq_hl::StartProgramOp startOp) {
    SmallVector<Access> accesses;
    std::optional<ArrayAttr> kinds = startOp.getArgAccesses();
    for (auto [i, arg] : llvm::enumerate(startOp.getArgs())) {
        if (!isa<MemRefType>(arg.getType())) {
            continue;
        }
        bool write = true;
        if (kinds && i < kinds->size()) {
            if (auto kind = dyn_cast<torq_hl::ArgAccessBitfieldAttr>((*kinds)[i])) {
                write = bitEnumContainsAny(kind.getValue(), torq_hl::ArgAccessBitfield::Write);
            }
        }
        accesses.push_back({extentOf(arg), write});
    }
    for (Value code : startOp.getCodeSections()) {
        accesses.push_back({extentOf(code), false});
    }
    return accesses;
}

} // namespace mlir::syna::torq
