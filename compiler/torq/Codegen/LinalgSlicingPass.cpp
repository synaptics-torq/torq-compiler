// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "MatmulTilingHeuristics.h"
#include "PassesDetail.h"
#include "TilingUtils.h"

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/ExecutorAssignment.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/SlicingThresholds.h"
#include "torq/Utils/TorqHw.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/SCF/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"

#include <optional>
#include <type_traits>

#define DEBUG_TYPE "torq-linalg-slicing"

namespace mlir::syna::torq {

namespace {

// Keep in sync with slicedTileCost in TileAndFusePass.cpp and convAluPassCount in
// ConversionUtils.cpp, which model the remainder below to pick tile sizes and ALU modes.
// Return tile size for peeling.
int64_t getPeelingTileSize(int64_t domainSize, int64_t grouping, int64_t sliceCount) {
    assert(domainSize > grouping);
    assert(sliceCount > 0);

    // We want to split the domain into two or three tiles, the first tile
    // should be divisible by grouping so it can utilize multiple slices at the
    // same time, and the second tile is whatever is left.
    int64_t remainder;
    if (domainSize >= sliceCount * grouping) {
        // If we have enough rows, the first tile will utilize all the
        // slices, and we might need to sub-tile the second tile, later.
        remainder = domainSize % (sliceCount * grouping);
    }
    else {
        // If there are not enough rows to utilize all the slices, the
        // first tile will utilize as many slices as possible, and the
        // second tile will be the remainder.
        remainder = domainSize % grouping;
    }

    return domainSize - remainder;
}

// Return tile size for slicing.
int64_t getSlicingTileSize(int64_t domainSize, int64_t grouping, int64_t sliceCount) {
    assert(domainSize % grouping == 0);
    assert(domainSize >= grouping);
    assert(sliceCount > 0);

    // We need to tile the rows evenly between the slices. We assume the peeling
    // was done to guarantee that now the rows can be properly distributed
    // between the slices without a remainder.

    if (domainSize < sliceCount * grouping) {
        // Not enough rows to utilize all slices, so only some of them will
        // get a tile of size grouping.
        return grouping;
    }

    // We have enough rows to utilize all slices.

    assert(domainSize % (sliceCount * grouping) == 0);

    // This tile size will be a multiple of grouping.
    return domainSize / sliceCount;
}

scf::SCFTileAndFuseOptions::ControlFnTy getControlFn(IntegerAttr fuseGroup, size_t slicingIter) {
    return [fuseGroup, slicingIter](
               mlir::tensor::ExtractSliceOp sliceOp, OpResult producerOpResult,
               bool isDestinationOperand
           ) -> std::optional<scf::SCFTileAndFuseOptions::ControlFnResult> {
        // A producer every slice of a weight-heavy conv reads whole (its input
        // transpose when the slices split output channels) would run in full on
        // each slice. Leave it before the forall: it runs once, and FoldConvert
        // shares the input load across the slices, which is what TileAndFuse's
        // fit probe assumes for these convs. Elsewhere, outside the forall each
        // slice would load its own copy of the whole input.
        if (readsWholeSourceEveryTile(sliceOp) &&
            llvm::any_of(sliceOp->getUsers(), [](Operation *user) {
                return isWeightHeavyConv(user, TorqHw::get().getSliceCount());
            }))
            return std::nullopt;

        auto producerGroups =
            producerOpResult.getOwner()->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
        if (producerGroups && llvm::is_contained(producerGroups, fuseGroup)) {
            return scf::SCFTileAndFuseOptions::ControlFnResult{false};
        }

        if (auto padOp = dyn_cast<tensor::PadOp>(producerOpResult.getOwner())) {
            auto staticOffsets = sliceOp.getStaticOffsets();
            if (slicingIter < staticOffsets.size() &&
                ShapedType::isDynamic(staticOffsets[slicingIter])) {
                auto lowPads = padOp.getStaticLow();
                auto highPads = padOp.getStaticHigh();
                if (slicingIter < lowPads.size() && slicingIter < highPads.size() &&
                    lowPads[slicingIter] == 0 && highPads[slicingIter] == 0) {
                    return scf::SCFTileAndFuseOptions::ControlFnResult{false};
                }
            }
        }

        if (!fuseGroup)
            return std::nullopt;

        return std::nullopt;
    };
}

FailureOr<scf::SCFTileAndFuseResult> tileAndFuse(
    PatternRewriter &rewriter, Operation *op, int64_t tileSize, size_t slicingIter,
    scf::SCFTilingOptions::LoopType loopType
) {
    LLVM_DEBUG(
        llvm::dbgs() << "tiling size: " << tileSize << ", "
                     << (loopType == scf::SCFTilingOptions::LoopType::ForOp ? "ForOp" : "ForallOp")
                     << "\n"
    );

    IntegerAttr fuseGroup = isFuseGroupPrincipalOp(op);

    // Tiling will start from the output of the pattern fuse group.
    Operation *rootOp = fuseGroup ? getFuseGroupOutputOp(op, fuseGroup) : op;

    // We can only slice TilingInterface ops
    TilingInterface rootTi = dyn_cast<TilingInterface>(rootOp);
    assert(rootTi && "pattern fuse group ops are expected to be TilingInterface");

    size_t iterDomCount = rootTi.getIterationDomain(rewriter).size();

    SmallVector<OpFoldResult> tileSizes(iterDomCount, rewriter.getIndexAttr(0));
    tileSizes[slicingIter] = rewriter.getIndexAttr(tileSize);

    scf::SCFTileAndFuseOptions options;
    options.tilingOptions.setTileSizes(tileSizes);
    options.tilingOptions.setLoopType(loopType);
    options.setFusionControlFn(getControlFn(fuseGroup, slicingIter));

    FailureOr<scf::SCFTileAndFuseResult> tiledResults =
        scf::tileConsumerAndFuseProducersUsingSCF(rewriter, rootTi, options);
    if (failed(tiledResults)) {
        LLVM_DEBUG(assert(false));
        rootTi->emitError("failed to do slicing");
        return failure();
    }
    applyTiledResults(rewriter, rootOp, *tiledResults);

    assert(rootOp->use_empty() && "expected rootOp to have no users after tiling");
    eraseBackward(rewriter, rootOp);

    return tiledResults;
}

void sliceToSize(
    PatternRewriter &rewriter, Operation *op, int64_t domainSize, size_t iterDomCount,
    size_t slicingIter, int64_t grouping, int64_t sliceCount
) {
    int64_t tileSize = getSlicingTileSize(domainSize, grouping, sliceCount);
    if (tileSize == domainSize)
        return;

    if (failed(tileAndFuse(
            rewriter, op, tileSize, slicingIter, scf::SCFTilingOptions::LoopType::ForallOp
        ))) {
        op->emitError("failed to slice op to size");
        return;
    }
}

void peelAndSliceToSize(
    PatternRewriter &rewriter, Operation *op, int64_t domainSize, size_t iterDomCount,
    size_t slicingIter, int64_t grouping, int64_t sliceCount
) {
    if (domainSize < 2 * grouping)
        return;

    int64_t tileSize = getPeelingTileSize(domainSize, grouping, sliceCount);

    if (tileSize == domainSize) {
        sliceToSize(rewriter, op, domainSize, iterDomCount, slicingIter, grouping, sliceCount);
        return;
    }

    auto tiledResults =
        tileAndFuse(rewriter, op, tileSize, slicingIter, scf::SCFTilingOptions::LoopType::ForOp);
    if (failed(tiledResults)) {
        op->emitError("failed to peel op");
        return;
    }
    assert(tiledResults->loops.size() == 1);

    if (failed(loopUnrollByFactor(cast<scf::ForOp>(tiledResults->loops[0]), 2))) {
        LLVM_DEBUG(assert(false));
        op->emitError("failed to peel");
        return;
    }
}

// True when `value` is constant-like (see isConstantLikeProducer), also when it
// is a slice of the result of a tile loop that computes a constant-like tensor.
// A bias broadcast that several fuse groups share stays out of them, and
// TileAndFuse can tile it in a loop of its own: the groups then read slices of
// that loop's result.
static bool isConstantLikeInput(Value value) {
    if (isConstantLikeProducer(value))
        return true;
    while (auto slice = value.getDefiningOp<tensor::ExtractSliceOp>())
        value = slice.getSource();
    auto result = dyn_cast<OpResult>(value);
    if (!result)
        return false;
    unsigned i = result.getResultNumber();
    // Each iteration writes a constant-like tile into the loop's tensor
    if (auto forOp = dyn_cast<scf::ForOp>(result.getOwner())) {
        auto insert = forOp.getYieldedValues()[i].getDefiningOp<tensor::InsertSliceOp>();
        return insert && insert.getDest() == forOp.getRegionIterArgs()[i] &&
               isConstantLikeInput(insert.getSource());
    }
    if (auto forallOp = dyn_cast<scf::ForallOp>(result.getOwner())) {
        SmallVector<Operation *> combining =
            forallOp.getCombiningOps(forallOp.getRegionIterArgs()[i]);
        return !combining.empty() && llvm::all_of(combining, [](Operation *op) {
            auto insert = dyn_cast<tensor::ParallelInsertSliceOp>(op);
            return insert && isConstantLikeInput(insert.getSource());
        });
    }
    return false;
}

// Follows `value` back through slices and elementwise ops with a single live
// input and returns the value the chain starts from.
static Value elementwiseChainSource(Value value) {
    while (Operation *def = value.getDefiningOp()) {
        if (auto sliceOp = dyn_cast<tensor::ExtractSliceOp>(def)) {
            value = sliceOp.getSource();
            continue;
        }
        auto linalgOp = dyn_cast<linalg::LinalgOp>(def);
        if (!linalgOp || !linalg::isElementwise(linalgOp))
            break;
        SmallVector<Value> liveInputs;
        for (Value input : linalgOp.getDpsInputs()) {
            if (!isConstantLikeInput(input))
                liveInputs.push_back(input);
        }
        if (liveInputs.size() != 1)
            break;
        value = liveInputs.front();
    }
    return value;
}

// True when the fuse group of `op` contains a residual add: an elementwise op
// with two live activations from different branches. Bias adds (one live input
// plus a constant-like broadcast, possibly tiled on its own) are safe to slice
// once constant pipelines are kept out of the group, and so are gates like
// SiLU's x * sigmoid(x), whose live inputs are elementwise functions of one
// value. Residual groups still break dominance if pulled into scf.forall
// (ConvTranspose skip-connects).
static bool groupHasResidualAdd(Operation *op, IntegerAttr fuseGroup) {
    bool hasResidualAdd = false;
    op->getParentOp()->walk([&](Operation *candidate) {
        auto groups = candidate->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
        if (!groups || !llvm::is_contained(groups, fuseGroup))
            return WalkResult::advance();
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(candidate)) {
            if (linalg::isElementwise(linalgOp) && linalgOp.getNumDpsInputs() > 1) {
                SmallVector<Value> sources;
                for (Value input : linalgOp.getDpsInputs()) {
                    if (!isConstantLikeInput(input))
                        sources.push_back(elementwiseChainSource(input));
                }
                if (sources.size() > 1 && !llvm::all_equal(sources)) {
                    hasResidualAdd = true;
                    return WalkResult::interrupt();
                }
            }
        }
        return WalkResult::advance();
    });
    return hasResidualAdd;
}

// True when `op` still goes to the NPU slices. An op without an executor attribute does.
// One that already has another executor (from --torq-executor-map, a forced op such as a
// raised softmax, or Host set by an earlier pass) must not be sliced.
static bool runsOnSlices(Operation *op) {
    return getTargetExecutor(op) == torq_hl::Executor::Slice;
}

LogicalResult peelAndSlice(
    PatternRewriter &rewriter, Operation *op, size_t slicingIter, int64_t grouping,
    int64_t sliceCount
) {
    if (!runsOnSlices(op))
        return rewriter.notifyMatchFailure(op, "not executed on the slices");

    // Do nothing if the containing operation is a forall (already sliced)
    if (op->getParentOfType<scf::ForallOp>())
        return rewriter.notifyMatchFailure(op, "already sliced");

    // If fuseGroup is not nullptr, fuse all the members of the pattern fuse group
    // (op is assumed to be the principal op of the group); otherwise, tile op only.
    IntegerAttr fuseGroup = isFuseGroupPrincipalOp(op);

    // Skip slicing fuse groups that contain a residual add (see
    // groupHasResidualAdd).
    if (fuseGroup && groupHasResidualAdd(op, fuseGroup))
        return rewriter.notifyMatchFailure(
            op, "skip slicing fuse group that includes a residual add"
        );

    // If op is a principal op of a pattern fuse group, it is not a member of any
    // other group.
    assert(!fuseGroup || op->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP).size() == 1);

    // If op is not a principal op of a pattern fuse group, we assume it's not
    // marked at all (otherwise we need to tile the whole group).
    assert(fuseGroup || !isMarkedFuseGroup(op));

    // Tiling will start from the output of the pattern fuse group.
    Operation *rootOp = fuseGroup ? getFuseGroupOutputOp(op, fuseGroup) : op;

    // We can only slice TilingInterface ops
    TilingInterface rootTi = dyn_cast<TilingInterface>(rootOp);
    assert(rootTi && "pattern fuse group ops are expected to be TilingInterface");

    if (!cast<ShapedType>(rootOp->getResult(0).getType()).hasStaticShape())
        return rewriter.notifyMatchFailure(op, "output shape is not static");

    // Skip ops where all operands are too small to benefit from slicing.
    bool anyLargeOperand = llvm::any_of(op->getOperandTypes(), [](Type t) {
        auto shaped = dyn_cast<ShapedType>(t);
        return shaped && shaped.hasStaticShape() &&
               shaped.getNumElements() >= kMinElementsForSlicing;
    });
    if (!anyLargeOperand)
        return rewriter.notifyMatchFailure(op, "tensor too small to benefit from slicing");

    // The untiled domain sizes
    auto [iterDomainOffsets, iterDomainSizes, iterDomainStrides] =
        getOffsetsSizesAndStrides(rootTi.getIterationDomain(rewriter));

    std::optional<SmallVector<int64_t>> iterDomainConstSizes =
        getConstantIntValues(iterDomainSizes);
    assert(iterDomainConstSizes && "iteration domain sizes are not constants");
    // Can't return failure() here as we already used the rewriter,
    // which will cause the driver to spin.

    assert(slicingIter < iterDomainConstSizes->size());

    int64_t domainSize = (*iterDomainConstSizes)[slicingIter];
    if (domainSize < 2 * grouping) {
        // There are not enough rows to utilize even two slices at the same time.
        return rewriter.notifyMatchFailure(op, "dimension is too small to slice");
    }

    peelAndSliceToSize(
        rewriter, op, domainSize, iterDomainConstSizes->size(), slicingIter, grouping, sliceCount
    );

    return success();
}

// True when this NCHW conv stays on one slice: either TileAndFuse marked it with
// kSingleSliceAttr, or its ALU-mode channel grouping (> kGrouping) leaves fewer than
// two groupings of output channels. ConvPattern skips slicing such a conv;
// ElementwisePattern mirrors it so a rescale that is the conv's sole consumer stays
// full, preserving the conv's single-use i32 output that lets it fuse to an i8
// torq_hl.conv2d.
static bool convKeptSingleSlice(Operation *op, int64_t sliceCount) {
    if (!isNchwFchwConv(op))
        return false;
    if (op->hasAttr(kSingleSliceAttr))
        return true;
    auto outTy = dyn_cast<RankedTensorType>(op->getResult(0).getType());
    if (!outTy || !outTy.hasStaticShape() || outTy.getRank() != 4)
        return false;
    int64_t grouping = getConvChannelGrouping(op, sliceCount);
    return grouping > kGrouping && outTy.getDimSize(1) < 2 * grouping;
}

// True when `value` is computed in `block` by a conv, through pads, slices and
// elementwise ops with one live input. A conv that is already sliced is found
// through its scf.forall and the insert_slice of its peeled remainder.
static bool computedByConv(Value value, Block *block, int depth = 0) {
    if (depth > 8)
        return false;
    value = elementwiseChainSource(value);
    while (auto pad = value.getDefiningOp<tensor::PadOp>())
        value = elementwiseChainSource(pad.getSource());
    Operation *def = value.getDefiningOp();
    if (!def || def->getBlock() != block)
        return false;
    if (isNchwFchwConv(def) || isa<linalg::Conv2DNhwcHwcfOp>(def))
        return true;
    if (auto forall = dyn_cast<scf::ForallOp>(def)) {
        BlockArgument out = forall.getRegionIterArgs()[cast<OpResult>(value).getResultNumber()];
        return llvm::any_of(forall.getCombiningOps(out), [&](Operation *combining) {
            auto insert = dyn_cast<tensor::ParallelInsertSliceOp>(combining);
            return insert && computedByConv(
                                 insert.getSource(), insert.getSource().getParentBlock(), depth + 1
                             );
        });
    }
    // The remainder is inserted into the main part, and the main part into an
    // empty tensor. Every part must come from a conv.
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(def))
        return computedByConv(insert.getSource(), block, depth + 1) &&
               (insert.getDest().getDefiningOp<tensor::EmptyOp>() ||
                computedByConv(insert.getDest(), block, depth + 1));
    return false;
}

// True when a conv in the same block computes the input of `op`. The same
// block means TileAndFuse put the conv and `op` in the same tile loop, or
// tiled neither of them. Slicing a depthwise conv on channels there costs more
// than the second slice saves on MobileNet V1, V2 and V3. A depthwise conv
// whose input comes from outside its block is still sliced.
static bool inputFromConvInBlock(Operation *op) {
    return computedByConv(op->getOperand(0), op->getBlock());
}

template <class ConvOp> struct ConvPattern : public OpRewritePattern<ConvOp> {
    size_t slicingIter_;
    int64_t sliceCount_;

    ConvPattern(MLIRContext *context, size_t slicingIter, int64_t sliceCount)
        : OpRewritePattern<ConvOp>(context), slicingIter_(slicingIter), sliceCount_(sliceCount) {}

    LogicalResult matchAndRewrite(ConvOp conv2DOp, PatternRewriter &rewriter) const override {
        // TODO: not all conv2ds are part of a pattern fuse group.
        if (!isFuseGroupPrincipalOp(conv2DOp)) {
            return rewriter.notifyMatchFailure(conv2DOp, "not the principal operation");
        }

        if (convKeptSingleSlice(conv2DOp, sliceCount_))
            return rewriter.notifyMatchFailure(conv2DOp, "kept on one slice");

        if constexpr (std::is_same_v<ConvOp, linalg::DepthwiseConv2DNchwChwOp> ||
                      std::is_same_v<ConvOp, linalg::DepthwiseConv2DNhwcHwcOp>) {
            if (inputFromConvInBlock(conv2DOp))
                return rewriter.notifyMatchFailure(
                    conv2DOp, "depthwise input comes from a conv in its block, kept on one slice"
                );
        }

        int64_t grouping = getConvChannelGrouping(conv2DOp, sliceCount_);
        return peelAndSlice(rewriter, conv2DOp, slicingIter_, grouping, sliceCount_);
    }
}; // class Conv2DPattern

// The op whose result the fuse group of `op` produces (`op` itself outside a group).
static Operation *getGroupOutputOp(Operation *op) {
    IntegerAttr fuseGroup = isFuseGroupPrincipalOp(op);
    return fuseGroup ? getFuseGroupOutputOp(op, fuseGroup) : op;
}

// Whether an op of the dispatch computes with the result of `op` (of its fuse group when `op` is
// its principal), looking through reshapes and slices: a consumer that LinalgSlicing sliced
// first reads it through the tensor.extract_slice ops of its scf.forall.
static bool resultFeedsComputeOp(Operation *op) {
    SmallVector<Value> values(getGroupOutputOp(op)->getResults());
    while (!values.empty()) {
        for (Operation *user : values.pop_back_val().getUsers()) {
            if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp, tensor::ExtractSliceOp>(user))
                values.push_back(user->getResult(0));
            else if (isa<TilingInterface>(user))
                return true;
        }
    }
    return false;
}

// Whether the output dims of `op` are its first loops, in order: output shape indices are then
// iteration-domain indices.
static bool outputDimsInLoopOrder(linalg::LinalgOp op) {
    AffineMap outputMap = op.getMatchingIndexingMap(op.getDpsInitOperand(0));
    for (auto [i, expr] : llvm::enumerate(outputMap.getResults())) {
        auto dimExpr = dyn_cast<AffineDimExpr>(expr);
        if (!dimExpr || dimExpr.getPosition() != i)
            return false;
    }
    return true;
}

// Whether the output of the fuse group of `matmulOp` has the matmul's output layout. peelAndSlice
// slices the iteration domain of the group output: N is its last dimension only then, not after
// a reshape or a transpose.
static bool groupOutputHasMatmulLayout(linalg::LinalgOp matmulOp) {
    auto outputOp = dyn_cast<linalg::LinalgOp>(getGroupOutputOp(matmulOp));
    if (!outputOp || outputOp->getNumResults() != 1 || outputOp.getNumDpsInits() != 1)
        return false;
    return cast<ShapedType>(outputOp->getResult(0).getType()).getShape() ==
               cast<ShapedType>(matmulOp->getResult(0).getType()).getShape() &&
           outputDimsInLoopOrder(outputOp);
}

// Whether to slice `matmulOp` along N. Each slice then writes a column block of the output,
// which the slices cannot share in LRAM (see FoldConvert): an op that reads the result would read
// it back from XRAM. N is the vectorized axis, so a peeled remainder of a few columns would run
// nearly empty, and a small matmul does not pay for the second slice program.
static bool preferNSlicing(linalg::LinalgOp matmulOp) {
    SmallVector<int64_t> ranges = matmulOp.getStaticLoopRanges();
    if (ShapedType::isDynamicShape(ranges))
        return false;
    int64_t n = cast<ShapedType>(matmulOp->getResult(0).getType()).getShape().back();
    int64_t macs = 1;
    for (int64_t range : ranges)
        macs *= range;
    int64_t sliceCount = TorqHw::get().getSliceCount();
    return n % (sliceCount * kGrouping) == 0 && macs >= kMinMacsForMatmulNSlicing &&
           groupOutputHasMatmulLayout(matmulOp) && !resultFeedsComputeOp(matmulOp);
}

// The root iteration domain MatmulSlicePattern slices `op` on, and the grouping of the slices.
struct MatmulSlicing {
    int64_t rootDomain;
    int64_t grouping;
};

// How MatmulSlicePattern slices `op` over `sliceCount` slices, or nullopt (with the reason). The
// first of batch (whole matrices per slice) and, for a batch_matmul, M (whole output rows) that
// splits evenly wins, ungrouped; otherwise N (preferNSlicing), or a batch_matmul's first output
// dimension of at least 2 * kGrouping, grouped by kGrouping.
static std::optional<MatmulSlicing>
getMatmulSlicingDim(Operation *op, int64_t sliceCount, StringRef *reason) {
    auto skip = [&](StringRef why) -> std::optional<MatmulSlicing> {
        if (reason)
            *reason = why;
        return std::nullopt;
    };
    if (!isa<linalg::MatmulOp, linalg::BatchMatmulOp>(op))
        return skip("not a linalg.matmul or linalg.batch_matmul");
    auto matmulOp = cast<linalg::LinalgOp>(op);

    // A raised MatMulInteger (per-channel depthwise GEMV) is the principal of a fuse
    // group carrying its i32 correction epilogue: it must not be sliced away from that
    // epilogue or the chain's intermediates would round-trip through DRAM at the collapse
    // edge.
    if (op->hasAttr(TORQ_RAISED_MATMUL_INTEGER))
        return skip("raised MatMulInteger stays whole with its correction epilogue");

    if (isMarkedFuseGroup(op) && !isFuseGroupPrincipalOp(op))
        return skip("not the principal operation");

    // The output shape must be fully static: getIterationDomain mutates the IR and would
    // cause the rewrite driver to spin on a dynamic-shaped op.
    auto outputType = cast<ShapedType>(op->getResult(0).getType());
    if (!outputType.hasStaticShape())
        return skip("output shape is not static");

    bool isBatch = isa<linalg::BatchMatmulOp>(op);
    Operation *root = getGroupOutputOp(op);
    auto rootOp = dyn_cast<linalg::LinalgOp>(root);
    std::optional<MatmulRootDomains> roles = getMatmulRootDomains(op, root);
    if (rootOp && roles && rootOp.hasPureTensorSemantics()) {
        SmallVector<int64_t> ranges = rootOp.getStaticLoopRanges();
        auto splitsEvenly = [&](int64_t domain) {
            return !ShapedType::isDynamic(ranges[domain]) && ranges[domain] % sliceCount == 0;
        };
        for (int64_t domain : roles->batch)
            if (splitsEvenly(domain))
                return MatmulSlicing{domain, 1};
        if (isBatch && splitsEvenly(roles->m))
            return MatmulSlicing{roles->m, 1};
    }

    ArrayRef<int64_t> outputShape = outputType.getShape();
    if (!outputDimsInLoopOrder(matmulOp))
        return skip("output dims are not in loop order");
    if (preferNSlicing(matmulOp))
        return MatmulSlicing{int64_t(outputShape.size()) - 1, kGrouping};
    if (isBatch) {
        for (auto [i, size] : llvm::enumerate(outputShape))
            if (size >= 2 * kGrouping)
                return MatmulSlicing{int64_t(i), kGrouping};
    }
    return skip("no suitable output dimension to slice");
}

// Matmul pattern, for linalg.batch_matmul and linalg.matmul:
//   C[(batch,) M, N] = A[(batch,) M, K] x B[(batch,) K, N]
// sliced as getMatmulSlicingDim chooses; a linalg.matmul that N does not suit stays on one slice.
template <typename MatmulOpTy> struct MatmulSlicePattern : public OpRewritePattern<MatmulOpTy> {
    int64_t sliceCount_;

    MatmulSlicePattern(MLIRContext *context, int64_t sliceCount)
        : OpRewritePattern<MatmulOpTy>(context), sliceCount_(sliceCount) {}

    LogicalResult matchAndRewrite(MatmulOpTy matmulOp, PatternRewriter &rewriter) const override {
        StringRef reason;
        std::optional<MatmulSlicing> slicing = getMatmulSlicingDim(matmulOp, sliceCount_, &reason);
        if (!slicing)
            return rewriter.notifyMatchFailure(matmulOp, reason);
        return peelAndSlice(
            rewriter, matmulOp, slicing->rootDomain, slicing->grouping, sliceCount_
        );
    }
}; // class MatmulSlicePattern

// Minimum contiguous elements that must remain inside one transpose slice chunk.
constexpr int64_t kMinTransposeSliceRun = 64;

// A transpose dimension that does not split evenly over the slices is sliced only if it is at
// least this many chunks (sliceCount * kGrouping) long, so the peeled remainder is small.
constexpr int64_t kMinUnevenTransposeSliceDim = 4;

// Transpose pattern. Slices a standalone linalg.transpose on the outermost
// dimension that is large enough and leaves a long contiguous run in each chunk.
// A transpose adopted by FuseTransposeIntoGroupPass reaches this pattern as a
// group member, not a principal, and is skipped.
struct TransposePattern : public OpRewritePattern<linalg::TransposeOp> {
    int64_t sliceCount_;

    TransposePattern(MLIRContext *context, int64_t sliceCount)
        : OpRewritePattern<linalg::TransposeOp>(context), sliceCount_(sliceCount) {}

    LogicalResult
    matchAndRewrite(linalg::TransposeOp transposeOp, PatternRewriter &rewriter) const override {
        if (isMarkedFuseGroup(transposeOp) && !isFuseGroupPrincipalOp(transposeOp))
            return rewriter.notifyMatchFailure(transposeOp, "not the principal operation");

        auto shaped = dyn_cast<ShapedType>(transposeOp->getResult(0).getType());
        if (!shaped || !shaped.hasStaticShape())
            return rewriter.notifyMatchFailure(transposeOp, "output shape is not static");

        // Take the outermost dimension that splits evenly and still leaves a long contiguous
        // run inside each chunk. Only if there is none, take a dimension that does not split
        // evenly, if the transpose keeps the innermost dimension in place (each slice then
        // copies whole rows) and the dimension is large enough that the remainder
        // peelAndSlice peels off is small. Layout transposes that move the innermost
        // dimension get slower with an uneven split.
        const int64_t chunk = sliceCount_ * kGrouping;
        ArrayRef<int64_t> shape = shaped.getShape();
        ArrayRef<int64_t> perm = transposeOp.getPermutation();
        bool keepsInnerDim = !perm.empty() && perm.back() == static_cast<int64_t>(perm.size()) - 1;
        auto findSlicingDim = [&](bool allowUneven) -> std::optional<size_t> {
            for (size_t dim = 0; dim < shape.size(); ++dim) {
                bool uneven = shape[dim] % chunk != 0;
                if (shape[dim] < 2 * kGrouping ||
                    (uneven && (!allowUneven || shape[dim] < kMinUnevenTransposeSliceDim * chunk)))
                    continue;
                int64_t run = 1;
                for (size_t inner = dim + 1; inner < shape.size(); ++inner)
                    run *= shape[inner];
                if (run >= kMinTransposeSliceRun)
                    return dim;
            }
            return std::nullopt;
        };
        std::optional<size_t> slicingIter = findSlicingDim(/*allowUneven=*/false);
        if (!slicingIter && keepsInnerDim)
            slicingIter = findSlicingDim(/*allowUneven=*/true);
        if (!slicingIter)
            return rewriter.notifyMatchFailure(transposeOp, "no dimension splits into long runs");

        return peelAndSlice(rewriter, transposeOp, *slicingIter, kGrouping, sliceCount_);
    }
}; // struct TransposePattern

// Collect the ops of `fuseGroup` inside the parent of `op`, or `{op}` outside a group.
static SmallVector<Operation *, 8> collectGroupOps(Operation *op, IntegerAttr fuseGroup) {
    SmallVector<Operation *, 8> groupOps;
    if (fuseGroup) {
        // Walk the whole parent: group members are not always adjacent. The marking
        // (markFuseGroupBackward) goes through ops it does not mark, such as a skipped
        // pad or a compute op with a side-branch input.
        op->getParentOp()->walk([&](Operation *candidate) {
            auto groups = candidate->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
            if (groups && llvm::is_contained(groups, fuseGroup))
                groupOps.push_back(candidate);
            return WalkResult::advance();
        });
    }
    else {
        groupOps.push_back(op);
    }
    return groupOps;
}

// Find an NCHW conv in `block` that computes `value`, looking through the
// tensor.insert_slice and scf.forall ops that ConvPattern produces when it
// peels or slices the conv before ElementwisePattern runs.
static Operation *findNchwConvProducer(Value value, Block *block, int depth = 0) {
    if (depth > 8)
        return nullptr;
    Operation *def = value.getDefiningOp();
    if (!def || def->getBlock() != block)
        return nullptr;
    if (isNchwFchwConv(def))
        return def;
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(def)) {
        if (Operation *conv = findNchwConvProducer(insert.getSource(), block, depth + 1))
            return conv;
        return findNchwConvProducer(insert.getDest(), block, depth + 1);
    }
    if (auto forall = dyn_cast<scf::ForallOp>(def)) {
        BlockArgument out = forall.getRegionIterArgs()[cast<OpResult>(value).getResultNumber()];
        for (Operation *combining : forall.getCombiningOps(out)) {
            auto insert = dyn_cast<tensor::ParallelInsertSliceOp>(combining);
            if (!insert)
                continue;
            if (Operation *conv = findNchwConvProducer(
                    insert.getSource(), insert.getSource().getParentBlock(), depth + 1
                ))
                return conv;
        }
    }
    return nullptr;
}

// The producer conv of this rescale group, when it is an NCHW conv kept
// full by convKeptSingleSlice and read by the group as its single live
// entry. Slicing the group would turn that single-use conv output into a
// per-slice extract_slice fan-out, which stops Conv2dConvert from fusing the
// epilogue into an i8 torq_hl.conv2d and forces the full i32 conv activation to
// be pinned in LRAM. A conv that IS dual-sliced is not returned here, so its
// rescale is sliced with it; the decision depends only on the conv, so it is
// consistent with ConvPattern regardless of pattern firing order.
//
// ElementwisePattern already skips a rescale that is a non-principal member of
// the conv's own group, which is how conv marking places it. This covers the
// other case: a rescale that is the principal of its own group, or in no group.
static Operation *
findBlockedConvProducer(Operation *op, IntegerAttr fuseGroup, int64_t sliceCount) {
    SmallVector<Operation *, 8> groupOps = collectGroupOps(op, fuseGroup);
    for (Operation *member : groupOps) {
        for (Value operand : member->getOperands()) {
            Operation *def = operand.getDefiningOp();
            if (!def || llvm::is_contained(groupOps, def))
                continue;
            if (!operand.hasOneUse())
                continue;
            if (convKeptSingleSlice(def, sliceCount))
                return def;
        }
    }
    return nullptr;
}

// Channel slicing granularity for an elementwise generic group. Matches a
// single-use NCHW conv producer's ALU-mode grouping when slicing on C_out so
// peeled and sliced boundaries stay aligned with the conv.
static int64_t getElementwiseChannelGrouping(
    linalg::GenericOp genericOp, int64_t slicingIter, int64_t sliceCount
) {
    if (slicingIter != SlicingIterationDomainIndex::Conv2DNchwFchwOp)
        return kGrouping;
    auto outTy = dyn_cast<RankedTensorType>(genericOp->getResult(0).getType());
    if (!outTy || !outTy.hasStaticShape() || outTy.getRank() != 4)
        return kGrouping;

    SmallVector<Operation *, 8> groupOps =
        collectGroupOps(genericOp, isFuseGroupPrincipalOp(genericOp));
    for (Operation *member : groupOps) {
        for (Value operand : member->getOperands()) {
            Operation *def = operand.getDefiningOp();
            if (!def || llvm::is_contained(groupOps, def) || !operand.hasOneUse())
                continue;
            Operation *conv = findNchwConvProducer(operand, member->getBlock());
            if (!conv)
                continue;
            auto convOp = cast<linalg::LinalgOp>(conv);
            auto convInTy = dyn_cast<RankedTensorType>(convOp.getDpsInputs()[0].getType());
            auto convWgtTy = dyn_cast<RankedTensorType>(convOp.getDpsInputs()[1].getType());
            auto convOutTy = dyn_cast<RankedTensorType>(convOp.getDpsInits()[0].getType());
            if (!convInTy || !convWgtTy || !convOutTy || !convOutTy.hasStaticShape() ||
                convOutTy.getRank() != 4)
                continue;
            if (convOutTy.getDimSize(2) != outTy.getDimSize(2) ||
                convOutTy.getDimSize(3) != outTy.getDimSize(3))
                continue;
            int64_t outFrameSize = outTy.getDimSize(2) * outTy.getDimSize(3);
            int64_t outChannels = outTy.getDimSize(1);
            auto mode = selectConv2DVectorizationMode(
                outFrameSize, outChannels, convInTy.getElementType(), convWgtTy.getElementType(),
                sliceCount
            );
            return static_cast<int64_t>(mode);
        }
    }
    return kGrouping;
}

} // namespace

// Keep in sync with ConvPattern::matchAndRewrite. Before tiling, inputFromConvInBlock() looks at
// the untiled block, so a depthwise conv that reads a conv's output is taken as kept on one slice
// even if tiling later puts the two in different loops: its tiles are then not aligned, as before.
std::optional<int64_t> getConvSlicingDim(Operation *op, int64_t sliceCount) {
    std::optional<size_t> dim = getSlicingIterationDomainIndex(op);
    if (!dim || !runsOnSlices(op) || !isFuseGroupPrincipalOp(op) ||
        convKeptSingleSlice(op, sliceCount))
        return std::nullopt;
    if (isa<linalg::DepthwiseConv2DNchwChwOp, linalg::DepthwiseConv2DNhwcHwcOp>(op) &&
        inputFromConvInBlock(op))
        return std::nullopt;
    return *dim;
}

std::optional<int64_t>
getElementwiseSlicingDim(Operation *op, int64_t sliceCount, StringRef *reason) {
    auto skip = [&](StringRef why) -> std::optional<int64_t> {
        if (reason)
            *reason = why;
        return std::nullopt;
    };

    auto elementwiseOp = dyn_cast<linalg::ElementwiseOp>(op);
    if (!isa<linalg::GenericOp>(op) &&
        !(elementwiseOp && elementwiseOp.getKind() == linalg::ElementwiseKind::reciprocal))
        return skip("not an elementwise generic or a reciprocal");

    // peelAndSlice skips these ops too (for elementwise ops, Host ones are compile-time
    // helper/rescale paths). Checked here so that TileAndFusePass gets the same answer.
    if (!runsOnSlices(op))
        return skip("not executed on the slices");

    // If this op is part of a fuse group but is NOT the principal op, skip
    // it — the principal op drives tiling for the whole group.
    // Standalone elementwise ops (no fuse-group attr) are allowed through.
    if (isMarkedFuseGroup(op) && !isFuseGroupPrincipalOp(op))
        return skip("not the principal operation");

    if (auto genericOp = dyn_cast<linalg::GenericOp>(op)) {
        // Only operate on elementwise (all-parallel) generic ops.
        if (!linalg::isElementwise(genericOp))
            return skip("Not an elementwise operation");

        // Downstream NSS lowering for standalone elementwise linalg.generic ops
        // only recognizes unary, binary, ternary/select, and a few named
        // special cases. Wider n-ary epilogues, such as quantized matmul
        // zero-point correction, stay on CSS/host and should not be sliced.
        if (genericOp.getNumDpsInputs() > 3)
            return skip("n-ary elementwise generic has no NSS lowering, skipping slicing");

        // Skip gather / table-lookup ops: their body reads a tensor via
        // tensor.extract, which is a hidden data-dependent operand that is NOT
        // sliced when the output tile is sliced. linalg::isElementwise is true
        // for them (projected-permutation maps, all-parallel iterators), but
        // tiling here would read the whole extracted tensor per tile. Leave them
        // un-tiled so LinalgToTorqHL lowers them to torq_hl.gather/torq_hl.table,
        // which the downstream NSS lowering tiles to the LRAM/DTCM budget.
        // A lookup in a constant table (torq_hl.table) is sliced: its table is a static ACT
        // LUT in the slice configuration, not a tensor that each tile loads. It goes through the
        // checks below like any elementwise op; only its slicing dimension differs (see the
        // end of this function).
        if (!isConstantTableLookup(genericOp)) {
            bool hasExtract =
                genericOp.getBody()->walk([](tensor::ExtractOp) { return WalkResult::interrupt(); }
                ).wasInterrupted();
            if (hasExtract)
                return skip("gather/table extract is not sliceable as elementwise, skipping slicing"
                );
        }

        // Skip linalg.generic ops that contain a narrowing integer/float
        // truncation (arith.trunci / arith.truncf) and are not part of any
        // fuse group (no "torq-fuse-group" array attr).  These are standalone
        // rescale/quantize ops (e.g. pooling: apply_scale -> clamp -> trunci,
        // i32->i16) that must not be independently sliced.  If the op does
        // carry "torq-fuse-group" it belongs to a pattern fuse group and the
        // principal op drives tiling for the whole group — allow it through.
        bool hasNarrowingTrunc = genericOp.getBody()
                                     ->walk([](Operation *op) -> WalkResult {
                                         if (isa<arith::TruncIOp, arith::TruncFOp>(op))
                                             return WalkResult::interrupt();
                                         return WalkResult::advance();
                                     })
                                     .wasInterrupted();
        // A bf16 op that computes in f32 inside its body (since IREE 3.14, torch-mlir computes a
        // bf16 GELU in f32 and truncates the result) is not a rescale: slice it like its bf16 form.
        auto isBF16 = [](Value value) { return getElementTypeOrSelf(value.getType()).isBF16(); };
        bool isBF16ComputedInF32 = llvm::all_of(genericOp.getDpsInputs(), isBF16) &&
                                   llvm::all_of(genericOp.getDpsInits(), isBF16);
        if (hasNarrowingTrunc && !isBF16ComputedInF32 && !isMarkedFuseGroup(genericOp))
            return skip("standalone op with trunci/truncf not in any fuse group, skipping slicing");

        // A conv kept on one slice must not have its single-use i32 rescale
        // epilogue sliced, or the conv can no longer fuse to an i8
        // torq_hl.conv2d and the full i32 activation is pinned.
        if (findBlockedConvProducer(genericOp, isFuseGroupPrincipalOp(genericOp), sliceCount))
            return skip("rescale of a single-slice conv, keep full so the conv fuses to i8");
    }

    // peelAndSlice skips these groups too. Checked here so that callers that only
    // ask for the dimension (TileAndFusePass) get the same answer.
    if (IntegerAttr fuseGroup = isFuseGroupPrincipalOp(op))
        if (groupHasResidualAdd(op, fuseGroup))
            return skip("skip slicing fuse group that includes a residual add");

    // Resolve the slicing dimension: leftmost non-unit. A table lookup costs one program and
    // one LUT load per piece, and a dimension that the slices do not divide evenly is peeled
    // into more pieces than the second slice saves, so a lookup takes the leftmost dimension
    // that divides evenly.
    auto genericOp = dyn_cast<linalg::GenericOp>(op);
    bool isLookup = genericOp && isConstantTableLookup(genericOp);
    ArrayRef<int64_t> shape = cast<ShapedType>(op->getResultTypes()[0]).getShape();
    for (auto [i, size] : llvm::enumerate(shape))
        if (size > 1 && (!isLookup || size % (sliceCount * kGrouping) == 0))
            return i;
    if (isLookup)
        return skip("table lookup with no evenly divisible dimension, skipping slicing");
    return skip("no dimension to slice");
}

namespace {

// Elementwise pattern for linalg.generic ops. Picks the leftmost non-unit
// dimension to slice on, keeping inner dimensions contiguous in memory.
struct ElementwisePattern : public OpRewritePattern<linalg::GenericOp> {
    int64_t sliceCount_;

    ElementwisePattern(MLIRContext *context, int64_t sliceCount)
        : OpRewritePattern<linalg::GenericOp>(context), sliceCount_(sliceCount) {}

    LogicalResult
    matchAndRewrite(linalg::GenericOp genericOp, PatternRewriter &rewriter) const override {
        StringRef reason;
        std::optional<int64_t> slicingIter =
            getElementwiseSlicingDim(genericOp, sliceCount_, &reason);
        if (!slicingIter)
            return rewriter.notifyMatchFailure(genericOp, reason);
        int64_t grouping = getElementwiseChannelGrouping(genericOp, *slicingIter, sliceCount_);
        return peelAndSlice(rewriter, genericOp, *slicingIter, grouping, sliceCount_);
    }
}; // class ElementwisePattern

// Reciprocal pattern. LinalgToTorqHL lowers the reciprocal linalg.elementwise directly to
// a table lookup, so it reaches slicing as a named op that ElementwisePattern (which only sees
// linalg.generic) would leave on one slice. Slice it the same way: on the leftmost
// non-unit dimension.
struct ReciprocalPattern : public OpRewritePattern<linalg::ElementwiseOp> {
    int64_t sliceCount_;

    ReciprocalPattern(MLIRContext *context, int64_t sliceCount)
        : OpRewritePattern<linalg::ElementwiseOp>(context), sliceCount_(sliceCount) {}

    LogicalResult
    matchAndRewrite(linalg::ElementwiseOp reciprocalOp, PatternRewriter &rewriter) const override {
        if (reciprocalOp.getKind() != linalg::ElementwiseKind::reciprocal)
            return rewriter.notifyMatchFailure(reciprocalOp, "not a reciprocal");
        StringRef reason;
        std::optional<int64_t> slicingIter =
            getElementwiseSlicingDim(reciprocalOp, sliceCount_, &reason);
        if (!slicingIter)
            return rewriter.notifyMatchFailure(reciprocalOp, reason);
        return peelAndSlice(rewriter, reciprocalOp, *slicingIter, kGrouping, sliceCount_);
    }
}; // struct ReciprocalPattern

// Softmax pattern. Slices linalg.softmax on the leftmost dimension that is large enough
// and is not the softmax dimension, so each slice reduces whole rows. Only bf16 softmax,
// the one LinalgToTorqHL lowers to the slices, and only a standalone one: in a fuse group,
// peelAndSlice would tile the group's output op on that dimension index.
struct SoftmaxPattern : public OpRewritePattern<linalg::SoftmaxOp> {
    int64_t sliceCount_;

    SoftmaxPattern(MLIRContext *context, int64_t sliceCount)
        : OpRewritePattern<linalg::SoftmaxOp>(context), sliceCount_(sliceCount) {}

    LogicalResult
    matchAndRewrite(linalg::SoftmaxOp softmaxOp, PatternRewriter &rewriter) const override {
        if (isMarkedFuseGroup(softmaxOp))
            return rewriter.notifyMatchFailure(softmaxOp, "softmax in a fuse group");

        auto shaped = cast<ShapedType>(softmaxOp->getResult(0).getType());
        if (!shaped.getElementType().isBF16())
            return rewriter.notifyMatchFailure(softmaxOp, "not a bf16 softmax");

        for (auto [i, size] : llvm::enumerate(shaped.getShape())) {
            if (i != softmaxOp.getDimension() && size >= 2 * kGrouping)
                return peelAndSlice(rewriter, softmaxOp, i, kGrouping, sliceCount_);
        }
        return rewriter.notifyMatchFailure(softmaxOp, "no dimension to slice");
    }
}; // struct SoftmaxPattern

struct LinalgSlicingPass : public impl::LinalgSlicingBase<LinalgSlicingPass> {
    mlir::OpPassManager canonicalizer_;

    LinalgSlicingPass() { canonicalizer_.addPass(createFuseGroupPreservingCanonicalizerPass()); }

    explicit LinalgSlicingPass(const LinalgSlicingOptions &options) {
        this->sliceCount = options.sliceCount;
        canonicalizer_.addPass(createFuseGroupPreservingCanonicalizerPass());
    }

    LinalgSlicingPass(const LinalgSlicingPass &pass)
        : impl::LinalgSlicingBase<LinalgSlicingPass>(pass) {
        this->sliceCount = pass.sliceCount;
        canonicalizer_.addPass(createFuseGroupPreservingCanonicalizerPass());
    }

    void runOnOperation() override {
        if (this->sliceCount < 2)
            return;

        LLVM_DEBUG(llvm::dbgs() << "Linalg Slicing - START\n");

        auto funcOp = getOperation();
        MLIRContext *context = funcOp.getContext();

        RewritePatternSet patterns(context);

        patterns.add<ConvPattern<linalg::Conv2DNhwcHwcfOp>>(
            context, SlicingIterationDomainIndex::Conv2DNhwcHwcfOp, this->sliceCount
        );
        patterns.add<ConvPattern<linalg::Conv2DNchwFchwOp>>(
            context, SlicingIterationDomainIndex::Conv2DNchwFchwOp, this->sliceCount
        );
        // The quantized form (zero points as scalar operands) has the same iteration
        // domain, so it slices on output channels the same way.
        patterns.add<ConvPattern<linalg::Conv2DNchwFchwQOp>>(
            context, SlicingIterationDomainIndex::Conv2DNchwFchwOp, this->sliceCount
        );

        patterns.add<ConvPattern<linalg::DepthwiseConv2DNhwcHwcOp>>(
            context, SlicingIterationDomainIndex::DepthwiseConv2DNhwcHwcOp, this->sliceCount
        );
        patterns.add<ConvPattern<linalg::DepthwiseConv2DNchwChwOp>>(
            context, SlicingIterationDomainIndex::DepthwiseConv2DNchwChwOp, this->sliceCount
        );

        patterns.add<ConvPattern<linalg::PoolingNhwcMaxOp>>(
            context, SlicingIterationDomainIndex::PoolingNhwcMaxOp, this->sliceCount
        );
        patterns.add<ConvPattern<linalg::PoolingNchwMaxOp>>(
            context, SlicingIterationDomainIndex::PoolingNchwMaxOp, this->sliceCount
        );
        patterns.add<ConvPattern<linalg::PoolingNcwMaxOp>>(
            context, SlicingIterationDomainIndex::PoolingNcwMaxOp, this->sliceCount
        );

        // Matmuls: see MatmulSlicePattern
        patterns.add<MatmulSlicePattern<linalg::BatchMatmulOp>>(context, this->sliceCount);
        patterns.add<MatmulSlicePattern<linalg::MatmulOp>>(context, this->sliceCount);

        // Elementwise generic ops: dynamically slice on leftmost non-unit dim
        patterns.add<TransposePattern>(context, this->sliceCount);
        patterns.add<ElementwisePattern>(context, this->sliceCount);
        patterns.add<ReciprocalPattern>(context, this->sliceCount);
        patterns.add<SoftmaxPattern>(context, this->sliceCount);

        FrozenRewritePatternSet frozenPatterns(std::move(patterns));

        GreedyRewriteConfig config;
        config.setStrictness(GreedyRewriteStrictness::ExistingOps);

        while (true) {
            bool changed = false;
            if (failed(applyPatternsGreedily(getOperation(), frozenPatterns, config, &changed))) {
                LLVM_DEBUG(assert(false && "failed"));
                return signalPassFailure();
            }
            if (!changed)
                break;

            if (failed(runPipeline(canonicalizer_, funcOp))) {
                LLVM_DEBUG(assert(false && "failed"));
                return signalPassFailure();
            }

            IRRewriter rewriter(context);
            funcOp->walk([&](mlir::scf::ForallOp forallOp) {
                rewriteAffineOpInLoop(rewriter, forallOp);
            });
        }

        LLVM_DEBUG(llvm::dbgs() << "Linalg Slicing - DONE\n");
    }
}; // class LinalgSlicingPass

} // namespace

// For S available slices, and grouping of G channels, we might need to split
// the work into at most 3 different chunks: the first chunk will be sliced evenly
// between all S slices; the second chunk will split evenly between some of the
// S slices (strictly less than S); and the last chunk will be smaller than G.
// For example, on HW with 4 slices, and grouping of 8, doing a conv2d with 92
// channels: first chunk will be 64 channels that will be sliced into 4 slices of
// 16 channels (64 = 4*8*2 = S*G*2), second chunk will be 24 channels that will
// be sliced into 3 slices of 8 channels (24 = 3*8 = k*G, where 0 < k < S), and
// the last chunk will be 4 channels (4 = 92-64-24).
std::unique_ptr<InterfacePass<FunctionOpInterface>> createLinalgSlicingPass(int64_t sliceCount) {
    return std::make_unique<LinalgSlicingPass>(LinalgSlicingOptions{sliceCount});
}

} // namespace mlir::syna::torq
