// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#define DEBUG_TYPE "torq-sink-dispatch-load-stores"

using namespace mlir::iree_compiler;

namespace mlir::syna::torq {

namespace {

using IREE::TensorExt::DispatchTensorLoadOp;
using IREE::TensorExt::DispatchTensorStoreOp;

// True when `a` and `b` refer to the same binding (same SSA value, or two subspans of the same
// binding index).
static bool sameBinding(Value a, Value b) {
    if (a == b) {
        return true;
    }
    auto subA = a.getDefiningOp<IREE::HAL::InterfaceBindingSubspanOp>();
    auto subB = b.getDefiningOp<IREE::HAL::InterfaceBindingSubspanOp>();
    return subA && subB && subA.getBinding() == subB.getBinding();
}

// True when a store in the enclosing function writes the binding that `loadOp` reads.
static bool isBindingStored(DispatchTensorLoadOp loadOp) {
    auto funcOp = loadOp->getParentOfType<FunctionOpInterface>();
    WalkResult hit = funcOp->walk([&](DispatchTensorStoreOp storeOp) {
        return sameBinding(storeOp.getTarget(), loadOp.getSource()) ? WalkResult::interrupt()
                                                                    : WalkResult::advance();
    });
    return hit.wasInterrupted();
}

// True when `op` writes `binding`, or reads it when `writesOnly` is false.
static bool accessesBinding(Operation *op, Value binding, bool writesOnly) {
    if (auto storeOp = dyn_cast<DispatchTensorStoreOp>(op)) {
        return sameBinding(storeOp.getTarget(), binding);
    }
    if (!writesOnly) {
        if (auto loadOp = dyn_cast<DispatchTensorLoadOp>(op)) {
            return sameBinding(loadOp.getSource(), binding);
        }
    }
    return false;
}

// True when an operation strictly between `afterOp` and `beforeOp` in the same block accesses
// `binding`.
static bool
bindingAccessedBetween(Operation *afterOp, Operation *beforeOp, Value binding, bool writesOnly) {
    for (Operation *op = afterOp->getNextNode(); op && op != beforeOp; op = op->getNextNode()) {
        WalkResult hit = op->walk([&](Operation *nested) {
            return accessesBinding(nested, binding, writesOnly) ? WalkResult::interrupt()
                                                                : WalkResult::advance();
        });
        if (hit.wasInterrupted()) {
            return true;
        }
    }
    return false;
}

// True when any operation inside `region` reads or writes `binding`.
static bool bindingAccessedInRegion(Region &region, Value binding) {
    WalkResult hit = region.walk([&](Operation *nested) {
        return accessesBinding(nested, binding, /*writesOnly=*/false) ? WalkResult::interrupt()
                                                                      : WalkResult::advance();
    });
    return hit.wasInterrupted();
}

// A tensor.extract_slice in a loop body that reads a dispatch.tensor.load of a whole binding
// becomes a dispatch.tensor.load of the slice. Each iteration then loads only the tile it uses.
class SinkDispatchLoadPattern : public OpRewritePattern<tensor::ExtractSliceOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(tensor::ExtractSliceOp sliceOp, PatternRewriter &rewriter) const override {

        if (!isa<scf::ForOp>(sliceOp->getParentOp())) {
            return failure();
        }

        // the pattern does not compose the slice of the load with the slice of the extract
        auto loadOp = sliceOp.getSource().getDefiningOp<DispatchTensorLoadOp>();
        if (!loadOp || !loadOp.isLoadOfWholeSource()) {
            return failure();
        }

        // The new load reads the binding at sliceOp. It reads the same data only when no store
        // writes the binding between loadOp and sliceOp (or in an earlier iteration).
        bool mayChange =
            loadOp->getBlock() == sliceOp->getBlock()
                ? bindingAccessedBetween(loadOp, sliceOp, loadOp.getSource(), /*writesOnly=*/true)
                : isBindingStored(loadOp);
        if (mayChange) {
            return rewriter.notifyMatchFailure(sliceOp, "a store can change the loaded slice");
        }

        rewriter.replaceOpWithNewOp<DispatchTensorLoadOp>(
            sliceOp, sliceOp.getType(), loadOp.getSource(), loadOp.getSourceDims(),
            sliceOp.getMixedOffsets(), sliceOp.getMixedSizes(), sliceOp.getMixedStrides()
        );

        return success();
    }
};

// Store `value` to the target of `storeOp`, in the given slice of the target.
static void createStoreToSameTarget(
    PatternRewriter &rewriter, DispatchTensorStoreOp storeOp, Value value,
    ArrayRef<OpFoldResult> offsets, ArrayRef<OpFoldResult> sizes, ArrayRef<OpFoldResult> strides
) {
    DispatchTensorStoreOp::create(
        rewriter, storeOp.getLoc(), value, storeOp.getTarget(), storeOp.getTargetDims(), offsets,
        sizes, strides
    );
}

// True when `op` is a tensor.extract_slice whose only use is an unread init of a linalg op with a
// permutation output map.
static bool isUnreadLinalgInitExtract(Operation *op) {
    auto extractOp = dyn_cast<tensor::ExtractSliceOp>(op);
    if (!extractOp || !extractOp.getResult().hasOneUse()) {
        return false;
    }
    OpOperand &use = *extractOp.getResult().getUses().begin();
    auto linalgOp = dyn_cast<linalg::LinalgOp>(use.getOwner());
    return linalgOp && linalgOp.isDpsInit(&use) && !linalgOp.payloadUsesValueFromOperand(&use) &&
           linalgOp.getMatchingIndexingMap(&use).isPermutation();
}

// True when `iterArg` can be replaced with a fresh tensor.empty in each iteration without losing
// values written by earlier iterations.
static bool canReplaceEmptyIterArgWithEmpty(
    scf::ForOp forOp, unsigned resultIndex, tensor::InsertSliceOp sliceUpdate
) {
    BlockArgument iterArg = forOp.getRegionIterArgs()[resultIndex];
    if (!sliceUpdate) {
        return iterArg.hasOneUse();
    }
    for (OpOperand &use : iterArg.getUses()) {
        if (&use == &sliceUpdate.getDestMutable()) {
            continue;
        }
        if (!isUnreadLinalgInitExtract(use.getOwner())) {
            return false;
        }
    }
    return true;
}

// Give the body of `forOp` the content of the target of `storeOp` in place of the iteration
// argument at `resultIndex`. A tensor.empty init whose iteration argument is never read across
// iterations gets a new tensor.empty. Any other init loads from the target in the body (and a
// non-empty init is stored to the target before the loop, then its init operand becomes a
// tensor.empty so the loop stops using the original init).
static void replaceIterArgWithTargetContent(
    PatternRewriter &rewriter, scf::ForOp forOp, unsigned resultIndex,
    DispatchTensorStoreOp storeOp, tensor::InsertSliceOp sliceUpdate
) {
    BlockArgument iterArg = forOp.getRegionIterArgs()[resultIndex];
    Value init = forOp.getInitArgs()[resultIndex];
    auto iterType = cast<RankedTensorType>(iterArg.getType());
    bool isEmptyInit = static_cast<bool>(init.getDefiningOp<tensor::EmptyOp>());

    Value content;
    if (isEmptyInit && canReplaceEmptyIterArgWithEmpty(forOp, resultIndex, sliceUpdate)) {
        rewriter.setInsertionPointToStart(forOp.getBody());
        content = tensor::EmptyOp::create(rewriter, init.getLoc(), iterType, ValueRange{});
    }
    else {
        if (!isEmptyInit) {
            rewriter.setInsertionPoint(forOp);
            createStoreToSameTarget(
                rewriter, storeOp, init, storeOp.getMixedOffsets(), storeOp.getMixedSizes(),
                storeOp.getMixedStrides()
            );
            Value emptyInit =
                tensor::EmptyOp::create(rewriter, init.getLoc(), iterType, ValueRange{});
            rewriter.modifyOpInPlace(forOp, [&]() {
                forOp.getInitArgsMutable()[resultIndex].set(emptyInit);
            });
        }
        rewriter.setInsertionPointToStart(forOp.getBody());
        content = DispatchTensorLoadOp::create(
            rewriter, iterArg.getLoc(), iterType, storeOp.getTarget(), storeOp.getTargetDims(),
            storeOp.getMixedOffsets(), storeOp.getMixedSizes(), storeOp.getMixedStrides()
        );
    }

    rewriter.replaceAllUsesWith(iterArg, content);
}

// The tensor.insert_slice that `forOp` yields at `resultIndex`, when it updates one slice of the
// matching iteration argument and keeps the rank of the slice. A null op in all other cases.
static tensor::InsertSliceOp getYieldedSliceUpdate(scf::ForOp forOp, unsigned resultIndex) {
    auto yieldOp = cast<scf::YieldOp>(forOp.getBody()->getTerminator());
    auto insertOp = yieldOp.getOperand(resultIndex).getDefiningOp<tensor::InsertSliceOp>();
    if (!insertOp || insertOp.getDest() != forOp.getRegionIterArgs()[resultIndex] ||
        insertOp.getSourceType().getRank() != insertOp.getDestType().getRank()) {
        return {};
    }
    return insertOp;
}

// True when the result `resultIndex` of `forOp` updates its iteration argument only through
// rank-preserving tensor.insert_slice ops (directly or through nested/peeled scf.for loops), so
// sinking a whole-target store into `forOp` never leaves a whole-tensor store inside a loop.
static bool canSinkLoopStore(scf::ForOp forOp, unsigned resultIndex, Value target) {
    if (getYieldedSliceUpdate(forOp, resultIndex)) {
        return true;
    }

    Operation *afterOp = forOp.getBody()->getTerminator();
    Value current = afterOp->getOperand(resultIndex);
    BlockArgument iterArg = forOp.getRegionIterArgs()[resultIndex];
    if (current == iterArg) {
        return false;
    }

    while (current != iterArg) {
        auto innerResult = dyn_cast<OpResult>(current);
        if (!innerResult || !innerResult.hasOneUse()) {
            return false;
        }
        auto innerFor = dyn_cast<scf::ForOp>(innerResult.getOwner());
        if (!innerFor || innerFor->getBlock() != forOp.getBody()) {
            return false;
        }
        if (bindingAccessedBetween(innerFor, afterOp, target, /*writesOnly=*/false)) {
            return false;
        }
        unsigned innerIndex = innerResult.getResultNumber();
        if (!canSinkLoopStore(innerFor, innerIndex, target)) {
            return false;
        }
        afterOp = innerFor;
        current = innerFor.getInitArgs()[innerIndex];
    }

    return true;
}

// Make `forOp` yield its iteration argument at `resultIndex`: the loop does not carry the value
// any more, because the target of the sunk store holds it. Then the value that the loop yielded
// (for example the result of an inner tile loop) has no use in the yield, and its own store can
// sink.
static void forwardIterArg(PatternRewriter &rewriter, scf::ForOp forOp, unsigned resultIndex) {
    Operation *yieldOp = forOp.getBody()->getTerminator();
    rewriter.modifyOpInPlace(yieldOp, [&]() {
        yieldOp->setOperand(resultIndex, forOp.getRegionIterArgs()[resultIndex]);
    });
}

struct SinkableLoopStore {
    scf::ForOp forOp;
    unsigned resultIndex;
    tensor::InsertSliceOp sliceUpdate;
};

// True when every operand of `storeOp` other than the stored value dominates `forOp`. Because
// `storeOp` follows `forOp` in the same block, an operand fails to dominate `forOp` only if its
// defining op is in that block at or after `forOp`.
static bool storeOperandsDominate(DispatchTensorStoreOp storeOp, scf::ForOp forOp) {
    Block *block = forOp->getBlock();
    for (OpOperand &operand : storeOp->getOpOperands()) {
        if (&operand == &storeOp.getValueMutable()) {
            continue;
        }
        Operation *defOp = operand.get().getDefiningOp();
        if (defOp && defOp->getBlock() == block && !defOp->isBeforeInBlock(forOp)) {
            return false;
        }
    }
    return true;
}

// Match a whole-target store of a single-use scf.for result that can safely sink into the loop.
static std::optional<SinkableLoopStore> matchSinkableLoopStore(DispatchTensorStoreOp storeOp) {
    // the pattern does not compose the slice of the store with the slices of the loop
    if (!storeOp.isStoreToWholeTarget()) {
        return std::nullopt;
    }

    auto result = dyn_cast<OpResult>(storeOp.getValue());
    if (!result || !result.hasOneUse()) {
        return std::nullopt;
    }

    auto forOp = dyn_cast<scf::ForOp>(result.getOwner());
    if (!forOp || forOp->getBlock() != storeOp->getBlock() ||
        !storeOperandsDominate(storeOp, forOp)) {
        return std::nullopt;
    }

    auto iterType = dyn_cast<RankedTensorType>(result.getType());
    if (!iterType || !iterType.hasStaticShape()) {
        return std::nullopt;
    }

    Value target = storeOp.getTarget();
    if (bindingAccessedBetween(forOp, storeOp, target, /*writesOnly=*/false) ||
        bindingAccessedInRegion(forOp.getRegion(), target)) {
        return std::nullopt;
    }

    unsigned resultIndex = result.getResultNumber();
    tensor::InsertSliceOp sliceUpdate = getYieldedSliceUpdate(forOp, resultIndex);
    if (!sliceUpdate && !canSinkLoopStore(forOp, resultIndex, target)) {
        return std::nullopt;
    }

    return SinkableLoopStore{forOp, resultIndex, sliceUpdate};
}

// A dispatch.tensor.store of a result of a loop becomes a store in the loop body. An iteration
// that updates one slice of the iteration argument stores only that slice.
class SinkDispatchStorePattern : public OpRewritePattern<DispatchTensorStoreOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(DispatchTensorStoreOp storeOp, PatternRewriter &rewriter) const override {
        std::optional<SinkableLoopStore> match = matchSinkableLoopStore(storeOp);
        if (!match) {
            return failure();
        }

        scf::ForOp forOp = match->forOp;
        unsigned resultIndex = match->resultIndex;
        tensor::InsertSliceOp sliceUpdate = match->sliceUpdate;
        Value yielded = forOp.getBody()->getTerminator()->getOperand(resultIndex);

        replaceIterArgWithTargetContent(rewriter, forOp, resultIndex, storeOp, sliceUpdate);

        rewriter.setInsertionPoint(forOp.getBody()->getTerminator());
        if (sliceUpdate) {
            createStoreToSameTarget(
                rewriter, storeOp, sliceUpdate.getSource(), sliceUpdate.getMixedOffsets(),
                sliceUpdate.getMixedSizes(), sliceUpdate.getMixedStrides()
            );
        }
        else {
            createStoreToSameTarget(
                rewriter, storeOp, yielded, storeOp.getMixedOffsets(), storeOp.getMixedSizes(),
                storeOp.getMixedStrides()
            );
        }

        forwardIterArg(rewriter, forOp, resultIndex);
        rewriter.eraseOp(storeOp);

        return success();
    }
};

// A slice of a tensor.empty is a tensor.empty: there is no content to read.
class SimplifyExtractFromEmptyPattern : public OpRewritePattern<tensor::ExtractSliceOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(tensor::ExtractSliceOp sliceOp, PatternRewriter &rewriter) const override {

        if (!sliceOp.getSource().getDefiningOp<tensor::EmptyOp>() ||
            !sliceOp.getType().hasStaticShape()) {
            return failure();
        }

        rewriter.replaceOpWithNewOp<tensor::EmptyOp>(sliceOp, sliceOp.getType(), ValueRange{});

        return success();
    }
};

// A linalg op whose body does not read an init operand and whose output map overwrites every
// element of that init needs no data from a dispatch load: replace that init with a tensor.empty.
// This avoids an extra CDMA read in a peeled loop whose init came from the main loop.
class ReplaceUnreadInitLoadPattern : public OpInterfaceRewritePattern<linalg::LinalgOp> {
  public:
    using OpInterfaceRewritePattern::OpInterfaceRewritePattern;

    LogicalResult
    matchAndRewrite(linalg::LinalgOp linalgOp, PatternRewriter &rewriter) const override {
        for (OpOperand &init : linalgOp.getDpsInitsMutable()) {
            auto loadOp = init.get().getDefiningOp<DispatchTensorLoadOp>();
            if (!loadOp || linalgOp.payloadUsesValueFromOperand(&init) ||
                !linalgOp.getMatchingIndexingMap(&init).isPermutation()) {
                continue;
            }
            auto type = cast<RankedTensorType>(init.get().getType());
            if (!type.hasStaticShape()) {
                continue;
            }
            Value empty =
                tensor::EmptyOp::create(rewriter, init.get().getLoc(), type, ValueRange{});
            rewriter.modifyOpInPlace(linalgOp, [&]() { init.set(empty); });
            return success();
        }
        return failure();
    }
};

// True when `storeOp` writes a tensor back to the place it was loaded from, and no store changed
// the binding between the load and the store. `unchangedLoads` has the loads of the binding that
// no store followed. The same-block condition keeps a loop back edge out of the load-store path.
static bool
isStoreOfUnchangedLoad(DispatchTensorStoreOp storeOp, const DenseSet<Operation *> &unchangedLoads) {
    auto loadOp = storeOp.getValue().getDefiningOp<DispatchTensorLoadOp>();
    return loadOp && unchangedLoads.contains(loadOp) && loadOp->getBlock() == storeOp->getBlock() &&
           loadOp.getSourceDims() == storeOp.getTargetDims() &&
           loadOp.getMixedOffsets() == storeOp.getMixedOffsets() &&
           loadOp.getMixedSizes() == storeOp.getMixedSizes() &&
           loadOp.getMixedStrides() == storeOp.getMixedStrides();
}

// One step of the scan of removeRedundantStores: record a load, or classify a store.
static void trackLoadOrStore(
    Operation *op, DenseMap<Value, DenseSet<Operation *>> &unchangedLoads,
    SmallVectorImpl<Operation *> &redundantStores
) {
    if (auto loadOp = dyn_cast<DispatchTensorLoadOp>(op)) {
        unchangedLoads[loadOp.getSource()].insert(op);
        return;
    }

    auto storeOp = dyn_cast<DispatchTensorStoreOp>(op);
    if (!storeOp) {
        return;
    }

    DenseSet<Operation *> &loads = unchangedLoads[storeOp.getTarget()];
    if (isStoreOfUnchangedLoad(storeOp, loads)) {
        redundantStores.push_back(op);
    }
    else {
        for (auto &[loadedBinding, cachedLoads] : unchangedLoads) {
            if (sameBinding(loadedBinding, storeOp.getTarget())) {
                cachedLoads.clear();
            }
        }
    }
}

// Erase the stores that write back a tensor that was loaded from the same place and that no store
// changed since. SinkDispatchStorePattern makes such a store when the init of a loop is the
// initial content of the target. Loads and stores have effects on the binding, thus the scan
// follows the program order of the whole function.
static void removeRedundantStores(FunctionOpInterface funcOp) {
    DenseMap<Value, DenseSet<Operation *>> unchangedLoads;
    SmallVector<Operation *> redundantStores;

    funcOp->walk([&](Operation *op) { trackLoadOrStore(op, unchangedLoads, redundantStores); });

    for (auto op : redundantStores) {
        op->erase();
    }
}

class SinkDispatchLoadStoresPass
    : public impl::SinkDispatchLoadStoresBase<SinkDispatchLoadStoresPass> {
  public:
    using SinkDispatchLoadStoresBase<SinkDispatchLoadStoresPass>::SinkDispatchLoadStoresBase;

    void runOnOperation() override {
        auto funcOp = getOperation();

        RewritePatternSet patterns(funcOp.getContext());
        patterns.add<
            SinkDispatchLoadPattern, SinkDispatchStorePattern, SimplifyExtractFromEmptyPattern,
            ReplaceUnreadInitLoadPattern>(funcOp.getContext());

        if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
            return signalPassFailure();
        }

        removeRedundantStores(funcOp);
    }
};

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>> createSinkDispatchLoadStoresPass() {
    return std::make_unique<SinkDispatchLoadStoresPass>();
}

} // namespace mlir::syna::torq
