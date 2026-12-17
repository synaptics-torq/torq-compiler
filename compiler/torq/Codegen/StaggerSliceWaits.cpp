// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// staggerSliceWaits, one of the input orders PrefetchInputs prices: see PrefetchPassUtils.h.

#include "torq/Codegen/PrefetchPassUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "llvm/ADT/SmallPtrSet.h"

#define DEBUG_TYPE "torq-prefetch-inputs"

namespace mlir::syna::torq {

namespace {

bool isSliceInvocation(Value invocation) {
    auto type = dyn_cast<torq_hl::InvocationType>(invocation.getType());
    return type && type.getExecutor() == torq_hl::Executor::Slice;
}

// The slice that runs the program of `startOp`, if assigned.
std::optional<uint64_t> sliceOf(torq_hl::StartProgramOp startOp) {
    auto createOp = startOp.getInvocation().getDefiningOp<torq_hl::CreateInvocationOp>();
    if (!createOp || !createOp.getExecutorId())
        return std::nullopt;
    return createOp.getExecutorId()->getZExtValue();
}

// The ops that finish the program of `waitOp`, in order: the wait, the stores right after it
// and the views that only these ops use.
SmallVector<Operation *> collectWaitTail(torq_hl::WaitProgramOp waitOp) {
    SmallVector<Operation *> span;
    for (Operation *op = waitOp->getNextNode();
         op && (isa<torq_hl::StoreOp>(op) || isDerivedMemRefOperation(op)); op = op->getNextNode())
        span.push_back(op);
    llvm::SmallPtrSet<Operation *, 8> tail{waitOp};
    for (Operation *op : llvm::reverse(span)) {
        if (isa<torq_hl::StoreOp>(op) ||
            llvm::all_of(op->getUsers(), [&](Operation *user) { return tail.contains(user); }))
            tail.insert(op);
    }
    SmallVector<Operation *> ordered{waitOp};
    llvm::copy_if(span, std::back_inserter(ordered), [&](Operation *op) {
        return tail.contains(op);
    });
    return ordered;
}

// What the ops of a wait tail and the program it waits for read and write.
SmallVector<Access> tailAccesses(ArrayRef<Operation *> tail) {
    auto waitOp = cast<torq_hl::WaitProgramOp>(tail.front());
    SmallVector<Access> accesses;
    for (Operation *user : waitOp.getInvocation().getUsers())
        if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(user))
            llvm::append_range(accesses, programAccesses(startOp));
    for (Operation *op : tail)
        if (auto storeOp = dyn_cast<torq_hl::StoreOp>(op)) {
            accesses.push_back({extentOf(storeOp.getInput()), false});
            accesses.push_back({extentOf(storeOp.getOutput()), true});
        }
    return accesses;
}

bool conflict(ArrayRef<Access> a, ArrayRef<Access> b) {
    return llvm::any_of(a, [&](const Access &x) {
        return llvm::any_of(b, [&](const Access &y) {
            return (x.write || y.write) && overlaps(x.extent, y.extent);
        });
    });
}

// The buffers `op` uses: those of its memref operands and, for a wait, those of its program.
SmallVector<Operation *> usedAllocs(Operation *op) {
    SmallVector<Value> values(op->getOperands());
    if (auto waitOp = dyn_cast<torq_hl::WaitProgramOp>(op))
        for (Operation *user : waitOp.getInvocation().getUsers())
            if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(user))
                llvm::append_range(values, startOp->getOperands());
    SmallVector<Operation *> allocs;
    for (Value value : values)
        if (isa<MemRefType>(value.getType()))
            if (memref::AllocOp allocOp = getBaseAlloc(value))
                allocs.push_back(allocOp);
    return allocs;
}

// The LRAM bytes in use at each point of a block, passed in order: a buffer is in use from its
// allocation to its last use. Moving ops later only extends uses (see extendUses).
class LramUse {
  public:
    explicit LramUse(Block &block) {
        for (Operation &op : block)
            for (Operation *allocOp : usedAllocs(&op))
                lastUse_[allocOp] = &op;
        for (auto [allocOp, user] : lastUse_)
            freedAfter_[user].push_back(allocOp);
    }

    // Updates the bytes in use once `op` is passed.
    void pass(Operation *op) {
        if (auto allocOp = dyn_cast<memref::AllocOp>(op))
            bytes_ += lramAllocBytes(allocOp);
        for (Operation *allocOp : freedAfter_.lookup(op))
            bytes_ -= lramAllocBytes(cast<memref::AllocOp>(allocOp));
    }

    int64_t bytes() const { return bytes_; }

    // `ops` moved after other users of their buffers: they use them last now.
    void extendUses(ArrayRef<Operation *> ops) {
        for (Operation *op : ops)
            for (Operation *allocOp : usedAllocs(op)) {
                Operation *&user = lastUse_[allocOp];
                if (!user->isBeforeInBlock(op))
                    continue;
                llvm::erase(freedAfter_[user], allocOp);
                user = op;
                freedAfter_[op].push_back(allocOp);
            }
    }

  private:
    llvm::DenseMap<Operation *, Operation *> lastUse_;
    llvm::DenseMap<Operation *, SmallVector<Operation *>> freedAfter_;
    int64_t bytes_ = 0;
};

// The next slice start after `from`, if a wait tail with `accesses` can move after it: the ops
// up to it may only set it up (views, allocations, program and invocation ops, loads), and none
// of them may touch what the tail or its program writes, or write what they read. Adds the LRAM
// bytes these ops allocate to `allocBytes`.
torq_hl::StartProgramOp
findSinkTarget(Operation *from, ArrayRef<Access> accesses, int64_t &allocBytes) {
    for (Operation *op = from; op; op = op->getNextNode()) {
        SmallVector<Access> opAccesses;
        auto startOp = dyn_cast<torq_hl::StartProgramOp>(op);
        if (auto loadOp = dyn_cast<torq_hl::LoadOp>(op)) {
            opAccesses.push_back({extentOf(loadOp.getInput()), false});
            opAccesses.push_back({extentOf(loadOp.getOutput()), true});
        }
        else if (startOp) {
            if (!isSliceInvocation(startOp.getInvocation()))
                return nullptr;
            opAccesses = programAccesses(startOp);
        }
        else if (auto allocOp = dyn_cast<memref::AllocOp>(op)) {
            allocBytes += lramAllocBytes(allocOp);
        }
        else if (!isPureProducer(op) && !isa<arith::ConstantOp>(op)) {
            return nullptr;
        }
        if (conflict(opAccesses, accesses))
            return nullptr;
        if (startOp)
            return startOp;
    }
    return nullptr;
}

// Whether the slice of `startOp` is assigned and none of `running` uses it.
bool sliceIsFree(torq_hl::StartProgramOp startOp, ArrayRef<torq_hl::StartProgramOp> running) {
    std::optional<uint64_t> slice = sliceOf(startOp);
    return slice && llvm::none_of(running, [&](torq_hl::StartProgramOp other) {
               return sliceOf(other) == slice;
           });
}

// Moves the tail of `waitOp` past the next slice starts whose slice none of `running` (which
// includes the program of `waitOp`) uses, while the LRAM buffers the ops passed allocate fit in
// `freeBytes`. Returns the op that followed the wait before, or null if nothing moved.
Operation *sinkWaitTail(
    torq_hl::WaitProgramOp waitOp, SmallVector<torq_hl::StartProgramOp> running, int64_t freeBytes,
    LramUse &lramUse
) {
    SmallVector<Operation *> tail = collectWaitTail(waitOp);
    SmallVector<Access> accesses = tailAccesses(tail);
    llvm::SmallPtrSet<Operation *, 8> inTail(tail.begin(), tail.end());
    Operation *resume = waitOp->getNextNode();
    while (resume && inTail.contains(resume))
        resume = resume->getNextNode();
    bool moved = false;
    int64_t allocBytes = 0;
    while (true) {
        torq_hl::StartProgramOp target =
            findSinkTarget(tail.back()->getNextNode(), accesses, allocBytes);
        if (!target || !sliceIsFree(target, running) || allocBytes > freeBytes)
            break;
        Operation *after = target;
        for (Operation *tailOp : tail) {
            tailOp->moveAfter(after);
            after = tailOp;
        }
        running.push_back(target);
        moved = true;
    }
    if (!moved)
        return nullptr;
    lramUse.extendUses(tail);
    return resume;
}

} // namespace

bool staggerSliceWaits(Block &block, int64_t lramSize) {
    LramUse lramUse(block);
    llvm::SmallPtrSet<Operation *, 16> visitedWaits;
    // the slice programs started and not waited for yet
    SmallVector<torq_hl::StartProgramOp> running;
    bool changed = false;
    Operation *op = block.empty() ? nullptr : &block.front();
    while (op) {
        Operation *next = op->getNextNode();
        auto waitOp = dyn_cast<torq_hl::WaitProgramOp>(op);
        if (waitOp && isSliceInvocation(waitOp.getInvocation()) && visitedWaits.insert(op).second) {
            if (Operation *resume =
                    sinkWaitTail(waitOp, running, lramSize - lramUse.bytes(), lramUse)) {
                // visited again at its new place, where it ends its program
                changed = true;
                op = resume;
                continue;
            }
        }
        if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(op)) {
            if (isSliceInvocation(startOp.getInvocation()))
                running.push_back(startOp);
        }
        else if (waitOp && isSliceInvocation(waitOp.getInvocation())) {
            llvm::erase_if(running, [&](torq_hl::StartProgramOp startOp) {
                return startOp.getInvocation() == waitOp.getInvocation();
            });
        }
        lramUse.pass(op);
        op = next;
    }
    return changed;
}

} // namespace mlir::syna::torq
