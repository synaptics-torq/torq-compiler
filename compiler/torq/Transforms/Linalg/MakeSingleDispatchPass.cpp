// Copyright 2023 The IREE Authors
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Torq's whole-graph dispatch formation. Derived from IREE's
// MakeSingleDispatchForFunction pass, with Torq's own rules for which ops join
// the dispatch and support for dynamic dims.

#include "PassesDetail.h"
#include "iree/compiler/Dialect/Flow/IR/FlowOps.h"
#include "iree/compiler/Dialect/LinalgExt/IR/LinalgExtDialect.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Analysis/TopologicalSortUtils.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/Transforms/Transforms.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/RegionUtils.h"
#include "llvm/ADT/SetVector.h"

namespace mlir::syna::torq {

using namespace mlir::iree_compiler;

namespace {

class MakeSingleDispatchPass : public impl::MakeSingleDispatchBase<MakeSingleDispatchPass> {
  public:
    using MakeSingleDispatchBase::MakeSingleDispatchBase;
    void runOnOperation() override;
};

/// An elementwise op on tensors (arith.truncf on a tensor, ...) has the shape
/// of its tensor operands, so a dim of its result is the dim of an operand.
/// Such ops do not reify their result shapes.
struct FoldDimOfElementwise : OpRewritePattern<tensor::DimOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(tensor::DimOp dimOp, PatternRewriter &rewriter) const override {
        Operation *def = dimOp.getSource().getDefiningOp();
        if (!def || !OpTrait::hasElementwiseMappableTraits(def)) {
            return failure();
        }
        auto operand = llvm::find_if(def->getOperands(), [](Value v) {
            return isa<RankedTensorType>(v.getType());
        });
        if (operand == def->getOperands().end()) {
            return failure();
        }
        rewriter.modifyOpInPlace(dimOp, [&] { dimOp.getSourceMutable().assign(*operand); });
        return success();
    }
};

/// Returns `v`, an add/sub/mul expression over index values cast to an
/// integer type and integer constants, rebuilt on index before `castOp`, or a
/// null value if `v` has another form. With a null `rewriter` only checks the
/// form. Sets `fromDim` if a leaf depends on a tensor.dim.
static Value rebuildOnIndex(PatternRewriter *rewriter, Operation *castOp, Value v, bool &fromDim) {
    if (auto leafCast = v.getDefiningOp<arith::IndexCastOp>()) {
        Value source = leafCast.getIn();
        if (!source.getType().isIndex()) {
            return {};
        }
        SetVector<Operation *> slice;
        BackwardSliceOptions options;
        options.inclusive = true;
        if (Operation *def = source.getDefiningOp()) {
            (void)getBackwardSlice(def, &slice, options);
        }
        fromDim |= llvm::any_of(slice, llvm::IsaPred<tensor::DimOp>);
        return source;
    }
    APInt constant;
    if (matchPattern(v, m_ConstantInt(&constant))) {
        return rewriter ? arith::ConstantIndexOp::create(
                              *rewriter, castOp->getLoc(), constant.getSExtValue()
                          )
                        : v;
    }
    Operation *def = v.getDefiningOp();
    if (!isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def)) {
        return {};
    }
    Value lhs = rebuildOnIndex(rewriter, castOp, def->getOperand(0), fromDim);
    Value rhs = lhs ? rebuildOnIndex(rewriter, castOp, def->getOperand(1), fromDim) : Value();
    if (!rhs || !rewriter) {
        return rhs;
    }
    OperationState state(
        castOp->getLoc(), def->getName(), ValueRange{lhs, rhs}, rewriter->getIndexType()
    );
    return rewriter->create(state)->getResult(0);
}

/// torch-mlir computes shapes in i32/i64 (`index_cast(index_cast(S + 2) - 2)`).
/// Such a size never folds back to S, so specialization per batch size
/// cannot tie the ops it sizes to the batched dim. Rewrite a cast to
/// index of an add/sub/mul expression over tensor dims and constants as index
/// arithmetic. This assumes the shape math does not overflow the integer type,
/// which holds for tensor sizes.
struct ShapeMathOnIndex : OpRewritePattern<arith::IndexCastOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(arith::IndexCastOp castOp, PatternRewriter &rewriter) const override {
        if (!castOp.getType().isIndex() ||
            !isa_and_nonnull<arith::AddIOp, arith::SubIOp, arith::MulIOp>(
                castOp.getIn().getDefiningOp()
            )) {
            return failure();
        }
        bool fromDim = false;
        if (!rebuildOnIndex(nullptr, castOp, castOp.getIn(), fromDim) || !fromDim) {
            return failure();
        }
        rewriter.setInsertionPoint(castOp);
        rewriter.replaceOp(castOp, rebuildOnIndex(&rewriter, castOp, castOp.getIn(), fromDim));
        return success();
    }
};
} // namespace

/// Recomputes `scalars`, values computed at or after `insertionPoint`, before
/// `insertionPoint`. tensor.dim ops in `dimOps` are first folded back through
/// their producers until they only depend on values from before
/// `insertionPoint`; the scalar ops the values still need are then cloned
/// there. Fails if a value depends on tensor contents. Ops of `slice` are
/// never erased.
static FailureOr<SmallVector<Value>> cloneScalarsBefore(
    RewriterBase &rewriter, ArrayRef<Value> scalars, ArrayRef<Operation *> dimOps,
    Operation *insertionPoint, const SetVector<Operation *> &slice
) {
    OpBuilder::InsertionGuard guard(rewriter);
    SmallVector<Value> dims(scalars);
    if (dims.empty()) {
        return dims;
    }

    // Keep the dims alive across rewrites that replace the tensor.dim ops.
    rewriter.setInsertionPoint(insertionPoint->getBlock()->getTerminator());
    auto holder =
        UnrealizedConversionCastOp::create(rewriter, insertionPoint->getLoc(), TypeRange{}, dims);

    MLIRContext *context = rewriter.getContext();
    RewritePatternSet patterns(context);
    memref::populateResolveRankedShapedTypeResultDimsPatterns(patterns);
    tensor::DimOp::getCanonicalizationPatterns(patterns, context);
    patterns.add<FoldDimOfElementwise>(context);
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    (void)applyOpPatternsGreedily(dimOps, std::move(patterns), config);
    dims = llvm::to_vector(holder->getOperands());
    rewriter.eraseOp(holder);

    // Collect the ops at or after the insertion point that the dims depend on.
    Block *block = insertionPoint->getBlock();
    BackwardSliceOptions options;
    options.inclusive = true;
    options.filter = [&](Operation *op) {
        return op->getBlock() == block && !op->isBeforeInBlock(insertionPoint);
    };
    SetVector<Operation *> chain;
    for (Value dim : dims) {
        if (Operation *def = dim.getDefiningOp()) {
            (void)getBackwardSlice(def, &chain, options);
        }
    }
    for (Operation *op : chain) {
        bool isScalar = llvm::none_of(op->getResultTypes(), llvm::IsaPred<ShapedType>);
        if (!isScalar || op->getNumRegions() != 0 || !isPure(op)) {
            return op->emitError("dispatch region result depends on a value that "
                                 "cannot be computed outside the region");
        }
    }

    mlir::topologicalSort(chain);
    rewriter.setInsertionPoint(insertionPoint);
    IRMapping mapping;
    SmallVector<Operation *> copies;
    for (Operation *op : chain) {
        copies.push_back(rewriter.clone(*op, mapping));
    }

    // The index math of the copy reads its leaf scalars (dims and scalars from
    // before the region) through barriers. The region is not isolated, so CSE
    // would otherwise replace the region's own index math with the copy, and
    // dispatch creation would capture every derived value (S + 2, ...) as its
    // own workload. With the barriers only the leaves are shared.
    DenseMap<Value, Value> barriers;
    for (Operation *copy : copies) {
        if (isa<tensor::DimOp>(copy)) {
            continue;
        }
        for (OpOperand &operand : copy->getOpOperands()) {
            Value leaf = operand.get();
            Operation *def = leaf.getDefiningOp();
            bool isCopy = def && llvm::is_contained(copies, def);
            if (isa<ShapedType>(leaf.getType()) || matchPattern(leaf, m_Constant()) ||
                (isCopy && !isa<tensor::DimOp>(def))) {
                continue;
            }
            Value &barrier = barriers[leaf];
            if (!barrier) {
                rewriter.setInsertionPointAfterValue(leaf);
                barrier = IREE::Util::OptimizationBarrierOp::create(rewriter, leaf.getLoc(), leaf)
                              .getResult(0);
            }
            rewriter.modifyOpInPlace(copy, [&] { operand.set(barrier); });
        }
    }
    SmallVector<Value> result =
        llvm::map_to_vector(dims, [&](Value dim) { return mapping.lookupOrDefault(dim); });
    // Erase the originals that only computed the values; the slice moves into
    // the region and keeps its own.
    for (Operation *op : llvm::reverse(chain)) {
        if (!slice.contains(op) && op->use_empty()) {
            rewriter.eraseOp(op);
        }
    }
    return result;
}

/// Ops that join the whole-graph dispatch.
static bool isComputeOp(Operation *op) {
    Dialect *dialect = op->getDialect();
    if (isa<IREE::LinalgExt::IREELinalgExtDialect, linalg::LinalgDialect, tensor::TensorDialect,
            affine::AffineDialect>(dialect)) {
        return true;
    }
    if (dialect->getNamespace() == "torq_hl") {
        return true;
    }
    if (isa<arith::ArithDialect>(dialect)) {
        return !isa<arith::ConstantOp>(op);
    }
    return false;
}

/// A static reshape of a value from outside the region whose users are all
/// outside the region only changes how the buffer is seen. Kept inside, it
/// becomes a dispatch that copies the whole tensor, so leave it outside like
/// the ABI ops; dispatch creation turns it into a flow.tensor.reshape.
static bool isEdgeReshape(Operation *op) {
    if (!isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp>(op)) {
        return false;
    }
    auto isStatic = [](Value v) { return cast<RankedTensorType>(v.getType()).hasStaticShape(); };
    Value source = op->getOperand(0);
    if (!isStatic(source) || !isStatic(op->getResult(0))) {
        return false;
    }
    Operation *def = source.getDefiningOp();
    if (def && isComputeOp(def)) {
        return false;
    }
    return llvm::none_of(op->getUsers(), isComputeOp);
}

static bool isDispatchOp(Operation *op) { return isComputeOp(op) && !isEdgeReshape(op); }

/// Returns the ops of `block` to move into the dispatch, in topological order:
/// everything between the ABI ops at the arguments and at the return.
static SetVector<Operation *> getDispatchSlice(Block &block) {
    // 1. The first slice removes any ABI related operations at the return.
    BackwardSliceOptions firstSliceOptions;
    firstSliceOptions.omitUsesFromAbove = false;
    firstSliceOptions.inclusive = true;
    // Filter returns true for any dialect not allowed.
    firstSliceOptions.filter = [](Operation *op) { return !isDispatchOp(op); };
    SetVector<Operation *> firstSlice;
    [[maybe_unused]] LogicalResult ret =
        getBackwardSlice(block.getTerminator(), &firstSlice, firstSliceOptions);
    assert(ret.succeeded());

    // 2. The second slice, starting from the first one, removes any ABI related
    // operations on the arguments.
    BackwardSliceOptions secondSliceOptions;
    secondSliceOptions.omitUsesFromAbove = false;
    secondSliceOptions.inclusive = true;
    secondSliceOptions.filter = isDispatchOp;
    SetVector<Operation *> secondSlice;
    for (Operation *op : firstSlice) {
        for (Value operand : op->getOperands()) {
            ret = getBackwardSlice(operand, &secondSlice, secondSliceOptions);
            assert(ret.succeeded());
        }
    }
    mlir::topologicalSort(secondSlice);
    return secondSlice;
}

/// Returns the values defined in `slice` and used outside of it.
static SetVector<Value> getEscapingValues(Operation *funcOp, const SetVector<Operation *> &slice) {
    SetVector<Value> results;
    for (Operation *op : slice) {
        for (OpOperand &use : op->getUses()) {
            // Walk over all ancestors to see if the use is inside the slice.
            Operation *user = use.getOwner();
            while (user != funcOp && !slice.contains(user)) {
                user = user->getParentOp();
            }
            if (user == funcOp) {
                results.insert(use.get());
            }
        }
    }
    return results;
}

/// Returns the op-defined values that `slice` uses from outside of it.
static SetVector<Value> getCapturedValues(const SetVector<Operation *> &slice) {
    SetVector<Value> captured;
    for (Operation *op : slice) {
        for (Value operand : op->getOperands()) {
            Operation *def = operand.getDefiningOp();
            if (def && !slice.contains(def)) {
                captured.insert(operand);
            }
        }
    }
    return captured;
}

/// A dispatch region only returns tensors, so the scalars it would return
/// (typically dims needed by ops outside) and the dynamic dims of its tensor
/// results are recomputed before `insertionPoint`. Removes the scalars from
/// `results`, redirects their uses outside `slice` to the recomputed values
/// and returns the dynamic dims of the remaining tensor results. The scalar
/// ops are copied first so that dim resolution never rewrites an op of the
/// slice.
static FailureOr<SmallVector<Value>> hoistResultDims(
    RewriterBase &rewriter, SetVector<Value> &results, const SetVector<Operation *> &slice,
    Operation *insertionPoint
) {
    SmallVector<Value> scalarResults(results.begin(), results.end());
    llvm::erase_if(scalarResults, [](Value v) { return isa<RankedTensorType>(v.getType()); });
    results.remove_if([](Value v) { return !isa<RankedTensorType>(v.getType()); });

    BackwardSliceOptions scalarOptions;
    scalarOptions.inclusive = true;
    scalarOptions.filter = [&](Operation *op) {
        return slice.contains(op) && llvm::none_of(op->getResultTypes(), llvm::IsaPred<ShapedType>);
    };
    SetVector<Operation *> scalarChain;
    for (Value v : scalarResults) {
        (void)getBackwardSlice(v.getDefiningOp(), &scalarChain, scalarOptions);
    }
    mlir::topologicalSort(scalarChain);
    IRMapping copies;
    SmallVector<Operation *> dimOps;
    for (Operation *op : scalarChain) {
        rewriter.setInsertionPointAfter(op);
        Operation *copy = rewriter.clone(*op, copies);
        if (isa<tensor::DimOp>(copy)) {
            dimOps.push_back(copy);
        }
    }
    SmallVector<Value> scalars =
        llvm::map_to_vector(scalarResults, [&](Value v) { return copies.lookupOrDefault(v); });
    for (Value result : results) {
        auto type = cast<RankedTensorType>(result.getType());
        rewriter.setInsertionPointAfterValue(result);
        for (int64_t i = 0; i < type.getRank(); ++i) {
            if (type.isDynamicDim(i)) {
                dimOps.push_back(tensor::DimOp::create(rewriter, result.getLoc(), result, i));
                scalars.push_back(dimOps.back()->getResult(0));
            }
        }
    }

    FailureOr<SmallVector<Value>> cloned =
        cloneScalarsBefore(rewriter, scalars, dimOps, insertionPoint, slice);
    if (failed(cloned)) {
        return failure();
    }
    ArrayRef<Value> clonedScalars(*cloned);
    rewriter.replaceUsesWithIf(
        scalarResults, clonedScalars.take_front(scalarResults.size()),
        [&](OpOperand &use) { return !slice.contains(use.getOwner()); }
    );
    return llvm::to_vector(clonedScalars.drop_front(scalarResults.size()));
}

/// Moves `slice` into a `flow.dispatch.region` created before `insertionPoint`
/// that returns `results`, with `resultDims` as their dynamic dims.
static void createDispatchRegion(
    RewriterBase &rewriter, Location loc, const SetVector<Operation *> &slice,
    const SetVector<Value> &results, ValueRange resultDims, Operation *insertionPoint
) {
    rewriter.setInsertionPoint(insertionPoint);
    auto resultTypes = llvm::map_to_vector(results, [](Value v) -> Type { return v.getType(); });
    auto dispatchRegionOp = IREE::Flow::DispatchRegionOp::create(
        rewriter, loc, resultTypes, resultDims, /*workload=*/ValueRange{}
    );
    Region &regionOpBody = dispatchRegionOp.getBody();
    Block *newBlock = rewriter.createBlock(&regionOpBody, regionOpBody.begin());
    for (Operation *op : slice) {
        rewriter.moveOpBefore(op, newBlock, newBlock->end());
    }
    rewriter.setInsertionPointToEnd(newBlock);
    IREE::Flow::ReturnOp::create(rewriter, loc, results.getArrayRef());
    rewriter.replaceUsesWithIf(
        results.getArrayRef(), dispatchRegionOp->getResults(),
        [&](OpOperand &use) {
            return use.getOwner()->getParentOfType<IREE::Flow::DispatchRegionOp>() !=
                   dispatchRegionOp;
        }
    );
}

void MakeSingleDispatchPass::runOnOperation() {
    auto funcOp = getOperation();
    Region &body = funcOp.getFunctionBody();
    if (!llvm::hasSingleElement(body)) {
        return;
    }

    // Shape math on index first, so the sizes the dispatch derives from the
    // batched dim fold back to it.
    RewritePatternSet patterns(&getContext());
    patterns.add<ShapeMathOnIndex>(&getContext());
    arith::AddIOp::getCanonicalizationPatterns(patterns, &getContext());
    arith::SubIOp::getCanonicalizationPatterns(patterns, &getContext());
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    SmallVector<Operation *> casts;
    funcOp.walk([&](arith::IndexCastOp op) { casts.push_back(op); });
    (void)applyOpPatternsGreedily(casts, std::move(patterns), config);
    // Drop the integer math the rewrite left unused.
    funcOp.walk<WalkOrder::PostOrder, ReverseIterator>([](Operation *op) {
        if (isOpTriviallyDead(op)) {
            op->erase();
        }
    });

    SetVector<Operation *> slice = getDispatchSlice(body.front());
    if (slice.empty()) {
        return;
    }

    IRRewriter rewriter(&getContext());
    Operation *insertionPoint = slice.front();
    SetVector<Value> results = getEscapingValues(funcOp, slice);
    if (failed(
            moveValueDefinitions(rewriter, getCapturedValues(slice).getArrayRef(), insertionPoint)
        )) {
        funcOp.emitOpError("failed to move definitions of captured values before region op");
        return signalPassFailure();
    }

    FailureOr<SmallVector<Value>> resultDims =
        hoistResultDims(rewriter, results, slice, insertionPoint);
    if (failed(resultDims)) {
        return signalPassFailure();
    }
    createDispatchRegion(rewriter, funcOp.getLoc(), slice, results, *resultDims, insertionPoint);
}

std::unique_ptr<InterfacePass<FunctionOpInterface>> createMakeSingleDispatchPass() {
    return std::make_unique<MakeSingleDispatchPass>();
}

} // namespace mlir::syna::torq
