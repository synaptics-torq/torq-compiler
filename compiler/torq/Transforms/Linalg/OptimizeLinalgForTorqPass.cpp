// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"
#include "Patterns.h"

#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/ShapeUtils.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Math/Transforms/Passes.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-optimize-linalg-for-torq"

namespace mlir::syna::torq {

namespace {

// Rewrite a keepdims reduction, whose output maps index unit axes with constant
// zero (e.g. (d0,d1,d2,d3) -> (d0,d1,d2,0)), into one with projected-permutation
// output maps plus a tensor.expand_shape back to the keepdims shape. Only those
// output axes are dropped: the loops, the inputs and the other unit dims (such as
// a batch of 1) are left as they are.
void dropKeepdimsOutputAxes(IRRewriter &rewriter, linalg::GenericOp op) {
    int64_t numInputs = op.getNumDpsInputs();
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    SmallVector<std::optional<SmallVector<ReassociationIndices>>> reassocs;
    SmallVector<Type> resultTypes;
    for (auto [i, init] : llvm::enumerate(op.getOutputs())) {
        AffineMap &map = maps[numInputs + i];
        auto outType = cast<RankedTensorType>(init.getType());
        if (map.isProjectedPermutation()) {
            reassocs.push_back(std::nullopt);
            resultTypes.push_back(outType);
            continue;
        }
        SmallVector<int64_t> keptPos;
        SmallVector<AffineExpr> keptExprs;
        if (failed(splitKeepdimsOutputMap(map, outType, keptPos, keptExprs)))
            return;
        SmallVector<int64_t> reducedShape;
        for (int64_t p : keptPos)
            reducedShape.push_back(outType.getDimSize(p));
        map = AffineMap::get(map.getNumDims(), 0, keptExprs, op.getContext());
        reassocs.push_back(keepdimsReassociation(keptPos, outType.getRank()));
        resultTypes.push_back(RankedTensorType::get(reducedShape, outType.getElementType()));
    }

    Location loc = op.getLoc();
    rewriter.setInsertionPoint(op);
    SmallVector<Value> inits;
    for (auto [i, init] : llvm::enumerate(op.getOutputs())) {
        Value newInit = init;
        if (reassocs[i])
            newInit = tensor::CollapseShapeOp::create(
                rewriter, loc, cast<RankedTensorType>(resultTypes[i]), init, *reassocs[i]
            );
        inits.push_back(newInit);
    }
    auto newOp = linalg::GenericOp::create(
        rewriter, loc, resultTypes, op.getInputs(), inits, maps, op.getIteratorTypesArray()
    );
    newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(), newOp.getRegion().end());

    SmallVector<Value> results;
    for (auto [i, result] : llvm::enumerate(newOp.getResults())) {
        Value newResult = result;
        if (reassocs[i])
            newResult = tensor::ExpandShapeOp::create(
                rewriter, loc, op.getResult(i).getType(), result, *reassocs[i]
            );
        results.push_back(newResult);
    }
    rewriter.replaceOp(op, results);
}

// The only non-constant body op of `genericOp` if its type is one of OpTys.
template <typename... OpTys> Operation *getSoleBodyOp(linalg::GenericOp genericOp) {
    Operation *soleOp = nullptr;
    for (Operation &bodyOp : genericOp.getBody()->without_terminator()) {
        if (isa<OpTys...>(bodyOp)) {
            if (soleOp)
                return nullptr;
            soleOp = &bodyOp;
        }
        else if (!bodyOp.hasTrait<OpTrait::ConstantLike>()) {
            return nullptr;
        }
    }
    return soleOp;
}

// A generic the pow round rewrites. Its only computation is a pow with a constant exponent.
struct PowRoot {
    linalg::GenericOp genericOp;
    Operation *powOp;
    double exponent;
};

// x^2, x^3: bf16 only; the slice multiplies bf16, other types would stay on the host as two
// generics.
// x^-1, fpowi x^-n: excluded; the strength reduction gives 1.0 / ..., the decomposition
// appends the peeled 1.0 to the divide's inputs, and BfloatDivfPattern reads the inputs by
// position. x^-1 then computes x.
bool isRewrittenExponent(double exponent, Type elementType) {
    if (exponent == 0.5 || exponent == -0.5)
        return isa<FloatType>(elementType);
    return elementType.isBF16() && (exponent == 2.0 || exponent == 3.0);
}

// The constant exponent of `powOp`. It is a body constant, or a block argument fed by a splat
// input of `genericOp`.
std::optional<double> getConstantExponent(linalg::GenericOp genericOp, Operation *powOp) {
    Value exponent = powOp->getOperand(1);
    if (isa<math::PowFOp>(powOp)) {
        auto value = traceToConstFloat(genericOp, exponent, SplatPolicy::Any);
        if (!value)
            return std::nullopt;
        return value->convertToDouble();
    }
    return traceToConstInt(genericOp, exponent, SplatPolicy::Any);
}

SmallVector<PowRoot> collectPowRoots(FunctionOpInterface funcOp) {
    SmallVector<PowRoot> roots;
    funcOp.walk([&](linalg::GenericOp genericOp) {
        Operation *powOp = getSoleBodyOp<math::PowFOp, math::FPowIOp>(genericOp);
        // DecomposeLinalgOp does not copy discardable attributes to the generics it builds.
        // A generic that carries any is left alone.
        if (!powOp || !genericOp->getDiscardableAttrs().empty())
            return;
        std::optional<double> exponent = getConstantExponent(genericOp, powOp);
        if (exponent && isRewrittenExponent(*exponent, powOp->getResult(0).getType()))
            roots.push_back({genericOp, powOp, *exponent});
    });
    return roots;
}

// MLIR's FoldScalarOrSplatConstant, simplified to the pow exponent. PowFStrengthReduction and
// PowIStrengthReduction match only a constant exponent. The dead-operand patterns of
// populateDecomposeLinalgOpsPattern remove the input left unused.
void foldSplatExponent(PowRoot root) {
    auto blockArg = dyn_cast<BlockArgument>(root.powOp->getOperand(1));
    if (!blockArg)
        return;
    OpBuilder builder(root.genericOp);
    Type type = blockArg.getType();
    TypedAttr value;
    if (auto floatType = dyn_cast<FloatType>(type)) {
        value = builder.getFloatAttr(floatType, root.exponent);
    }
    else {
        value = builder.getIntegerAttr(type, static_cast<int64_t>(root.exponent));
    }
    Value constant = arith::ConstantOp::create(builder, root.genericOp.getLoc(), value);
    blockArg.replaceAllUsesWith(constant);
}

// MLIR's DecomposeLinalgOp peels the first body op without checking what it is. The pow op
// must be the only body op left.
void hoistBodyConstants(linalg::GenericOp genericOp) {
    Block *body = genericOp.getBody();
    for (Operation &bodyOp : llvm::make_early_inc_range(body->without_terminator())) {
        if (bodyOp.hasTrait<OpTrait::ConstantLike>())
            bodyOp.moveBefore(genericOp);
    }
}

// Folds each root's splat exponent and hoists its body constants. Returns the ops the pow
// round's patterns apply to: each root's generic and its pow op. The strength reduction
// patterns are rooted at the pow op.
SmallVector<Operation *> preparePowRoots(ArrayRef<PowRoot> roots) {
    SmallVector<Operation *> ops;
    for (PowRoot root : roots) {
        foldSplatExponent(root);
        hoistBodyConstants(root.genericOp);
        ops.push_back(root.genericOp);
        ops.push_back(root.powOp);
    }
    return ops;
}

// The value of `v` at the loop indices `idx`, at the width of its type, if `v` is an integer
// constant or is computed in `body` from linalg.index, integer constants, casts and add/sub/mul.
std::optional<APInt> evalIndexExpr(Value v, Block *body, ArrayRef<int64_t> idx) {
    APInt cst;
    if (matchPattern(v, m_ConstantInt(&cst)))
        return cst;
    Operation *def = v.getDefiningOp();
    if (!def || def->getBlock() != body)
        return std::nullopt;
    unsigned width = v.getType().isIndex() ? IndexType::kInternalStorageBitWidth
                                           : v.getType().getIntOrFloatBitWidth();
    if (auto index = dyn_cast<linalg::IndexOp>(def))
        return APInt(width, idx[index.getDim()]);
    if (isa<arith::IndexCastOp, arith::ExtSIOp, arith::TruncIOp>(def)) {
        std::optional<APInt> a = evalIndexExpr(def->getOperand(0), body, idx);
        return a ? std::optional<APInt>(a->sextOrTrunc(width)) : std::nullopt;
    }
    // torch-mlir casts the index of an i32 Range with index_castui
    if (isa<arith::IndexCastUIOp, arith::ExtUIOp>(def)) {
        std::optional<APInt> a = evalIndexExpr(def->getOperand(0), body, idx);
        return a ? std::optional<APInt>(a->zextOrTrunc(width)) : std::nullopt;
    }
    if (!isa<arith::AddIOp, arith::SubIOp, arith::MulIOp>(def))
        return std::nullopt;
    std::optional<APInt> a = evalIndexExpr(def->getOperand(0), body, idx);
    std::optional<APInt> b = evalIndexExpr(def->getOperand(1), body, idx);
    if (!a || !b)
        return std::nullopt;
    if (isa<arith::AddIOp>(def))
        return *a + *b;
    if (isa<arith::SubIOp>(def))
        return *a - *b;
    return *a * *b;
}

// A generic with no inputs whose body computes each element from its indices and integer constants
// only, e.g. the iota of an ONNX Range over a chunk length that --torq-batch-sizes made static:
// fold it into a constant, as the slices have no index kernel (it would run on CSS or host).
struct FoldIndexOnlyGeneric : public OpRewritePattern<linalg::GenericOp> {
    using OpRewritePattern::OpRewritePattern;

    // The constant is stored in XRAM: at most 64K i32 elements.
    static constexpr int64_t kMaxBytes = 256 * 1024;

    LogicalResult matchAndRewrite(linalg::GenericOp op, PatternRewriter &rewriter) const override {
        if (op.getNumDpsInputs() != 0 || op.getNumResults() != 1 || op.getNumReductionLoops())
            return failure();
        auto type = dyn_cast<RankedTensorType>(op.getResult(0).getType());
        if (!type || !type.hasStaticShape() || !type.getElementType().isIntOrIndex() ||
            !op.getMatchingIndexingMap(op.getDpsInitOperand(0)).isIdentity())
            return failure();
        unsigned elementBits = type.getElementType().isIndex() ? IndexType::kInternalStorageBitWidth
                                                               : type.getElementTypeBitWidth();
        if (type.getNumElements() * llvm::divideCeil(elementBits, 8) > kMaxBytes)
            return failure();
        Block *body = op.getBody();
        if (!body->getArgument(0).use_empty() || body->getOps<linalg::IndexOp>().empty())
            return failure();
        int64_t rank = type.getRank();
        SmallVector<int64_t> shape(type.getShape());
        SmallVector<int64_t> idx(rank, 0);
        SmallVector<APInt> values;
        values.reserve(type.getNumElements());
        Value yielded = cast<linalg::YieldOp>(body->getTerminator()).getOperand(0);
        for (int64_t n = 0; n < type.getNumElements(); ++n) {
            std::optional<APInt> v = evalIndexExpr(yielded, body, idx);
            if (!v)
                return failure();
            values.push_back(*v);
            for (int64_t d = rank - 1; d >= 0; --d) {
                if (++idx[d] < shape[d])
                    break;
                idx[d] = 0;
            }
        }
        rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, DenseElementsAttr::get(type, values));
        return success();
    }
};

class OptimizeLinalgForTorqPass
    : public impl::OptimizeLinalgForTorqBase<OptimizeLinalgForTorqPass> {
  public:
    void runOnOperation() override {

        auto funcOp = getOperation();
        auto *ctx = funcOp.getContext();

        IRRewriter rewriter(ctx);

        {
            SmallVector<Operation *> batchMatmuls;
            funcOp.walk([&](linalg::BatchMatmulOp op) { batchMatmuls.push_back(op); });
            RewritePatternSet patterns(ctx);
            populateCollapseBroadcastWeightBatchMatmulPatterns(ctx, patterns);
            GreedyRewriteConfig config;
            config.setStrictness(GreedyRewriteStrictness::ExistingOps);
            if (failed(applyOpPatternsGreedily(batchMatmuls, std::move(patterns), config))) {
                return signalPassFailure();
            }
        }

        // Expand pow(x, n) with a constant n by MLIR's patterns:
        // - PowFStrengthReduction and PowIStrengthReduction rewrite the pow into
        //   multiplications, a sqrt or an rsqrt.
        // - DecomposeLinalgOp splits the x * x * x body into one generic per
        //   multiplication. The slice lowering matches one op per generic. Its populate also
        //   registers the dead-operand patterns. They drop the input a folded exponent was
        //   read from.
        // The round runs only on generics whose only computation is the pow op. On other
        // generics the decomposition would split fused bodies that the lowering matches, such
        // as GELU and softmax.
        SmallVector<Operation *> powOps = preparePowRoots(collectPowRoots(funcOp));
        RewritePatternSet powPatterns(ctx);
        populateMathAlgebraicSimplificationPatterns(powPatterns);
        linalg::populateDecomposeLinalgOpsPattern(powPatterns);
        // The patterns apply to the roots and to the ops they create, not to the rest of the
        // function.
        GreedyRewriteConfig powConfig;
        powConfig.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
        if (failed(applyOpPatternsGreedily(
                powOps,
                FrozenRewritePatternSet(std::move(powPatterns), disabledPatterns, enabledPatterns),
                powConfig
            ))) {
            return signalPassFailure();
        }

        auto buildPatterns = [&]() {
            RewritePatternSet patterns(ctx);

            // Convert linalg ops to more specific linalg ops that are easier to match for
            // torq patterns.
            populateCommonStandardizationPatterns(ctx, patterns);

            populateOptimizeConv1DPatterns(ctx, patterns);

            populateSplitQuantizedConvPatterns(ctx, patterns);

            populateReversedCopyPatterns(ctx, patterns);

            populateOptimizeMatmuOpPatterns(ctx, patterns);

            // Fold k=1/n=1 matmuls (a single-term contraction) into the elementwise
            // product of their operands, so a row-scale multiplication is not run as
            // a matmul kernel.
            populateFoldScalarMatmulPatterns(ctx, patterns);

            populateMoveMatmulScaleToSmallerOperandPatterns(ctx, patterns);

            populateOptimizeElementwiseBinaryOpPatterns(ctx, patterns);

            populateFuseDecomposedGeluPatterns(ctx, patterns);

            populateRaiseSoftmaxOpPatterns(ctx, patterns);

            populateRaiseDynamicQuantizeOpPatterns(ctx, patterns);

            populateRaiseIntMeanToPoolingPatterns(ctx, patterns);

            populateDecomposeLinalgOpsPatterns(ctx, patterns);

            populateSpecializeTransposeOpPatterns(ctx, patterns);

            // Fold data-preserving transposes into free reshapes.
            populateEliminateTransposePatterns(ctx, patterns);

            linalg::TransposeOp::getCanonicalizationPatterns(patterns, ctx);

            // Erase no-op copy generics, including those whose indexing maps are equal but not
            // identity, which SpecializeTransposeOpPattern does not match.
            linalg::GenericOp::getCanonicalizationPatterns(patterns, ctx);

            // A pad that appends a scalar constant along one axis is a concat
            // of its source and a constant-filled tensor.
            populatePadToConcatPatterns(ctx, patterns);

            populateOptimizeArithElementwiseBinaryOpPatterns(ctx, patterns);
            // The fused fp32-clamp + truncf->bf16 generic is lowered to a single
            // torq_hl.act (clamp in f32, emit bf16) by ClampOpConversion::matchFusedClampTruncf.
            populateFuseReluClampWithTruncfPatterns(ctx, patterns);
            populateAbsorbDecomposedWzpCorrectionPatterns(ctx, patterns);
            populateSinkSliceBelowConvTailPatterns(ctx, patterns);
            populatePushQuantizeThroughConcatPatterns(ctx, patterns);
            populateFuseMinIntoExpPatterns(ctx, patterns);
            patterns.add<FoldIndexOnlyGeneric>(ctx);

            // Configure disabled/enabled patterns based on pass options.
            return FrozenRewritePatternSet(std::move(patterns), disabledPatterns, enabledPatterns);
        };

        // RaiseMatMulInteger consumes the zero point the DynamicQuantizeLinear raise
        // emits, and both are linalg.generic patterns the greedy driver orders by
        // worklist position rather than by dependency: in one set the MatMulInteger
        // raise can be tried before the DQL raise fires and never retried, so it runs
        // in its own round, after this set is at fixpoint.
        if (failed(applyPatternsGreedily(getOperation(), buildPatterns()))) {
            return signalPassFailure();
        }

        // Raise compound operations such as softmax before reshaping their reductions.
        // Keep-dims reductions index unit output axes with constant zero.
        // Normalize those axes before tiling and reduction matching, both of
        // which require projected-permutation output maps.
        funcOp.walk([&](linalg::GenericOp op) {
            if (!op.hasPureTensorSemantics() || !op.getNumReductionLoops())
                return;
            auto maps = op.getIndexingMapsArray();
            auto outputMaps = llvm::drop_begin(maps, op.getNumDpsInputs());
            if (llvm::all_of(outputMaps, [](AffineMap map) {
                    return map.isProjectedPermutation();
                }))
                return;
            dropKeepdimsOutputAxes(rewriter, op);
        });

        // The raise cannot match without an i32 matmul, so models without one skip the
        // round entirely. When it runs, it contains only the raise: the other groups
        // are already at fixpoint, and re-running them could rewrite the freshly
        // raised correction chain, whose exact shape the LinalgToTorqHL mark and
        // materialize sides expect verbatim.
        bool hasI32Matmul = false;
        funcOp.walk([&](Operation *op) {
            if (hasI32Matmul)
                return WalkResult::skip();
            ShapedType resultTy;
            if (auto matmul = dyn_cast<linalg::MatmulOp>(op))
                resultTy = dyn_cast<ShapedType>(matmul.getResult(0).getType());
            else if (auto batchMatmul = dyn_cast<linalg::BatchMatmulOp>(op))
                resultTy = dyn_cast<ShapedType>(batchMatmul.getResult(0).getType());
            if (resultTy && resultTy.getElementType().isInteger(32))
                hasI32Matmul = true;
            return WalkResult::advance();
        });
        if (hasI32Matmul) {
            RewritePatternSet raisePatterns(ctx);
            populateRaiseMatMulIntegerOpPatterns(ctx, raisePatterns);
            auto frozenRaisePatterns = FrozenRewritePatternSet(
                std::move(raisePatterns), disabledPatterns, enabledPatterns
            );
            if (failed(applyPatternsGreedily(getOperation(), frozenRaisePatterns))) {
                return signalPassFailure();
            }

            // After the raise, which takes the constant-weight corrections: the ones left
            // correct a matmul of two activations, and run on the slices once split. The
            // elementwise patterns give the split's adds the broadcast inputs their kernel needs.
            RewritePatternSet zeroPointPatterns(ctx);
            populateSplitMatmulZeroPointCorrectionPatterns(ctx, zeroPointPatterns);
            populateOptimizeElementwiseBinaryOpPatterns(ctx, zeroPointPatterns);
            if (failed(applyPatternsGreedily(getOperation(), std::move(zeroPointPatterns)))) {
                return signalPassFailure();
            }
        }

        populateCastI32MulPatterns(funcOp, rewriter);

        // NOTE: Swish pattern optimization should happen in a separate pass
        // after the above castI32MulPatterns have been applied.
        RewritePatternSet SwishPatterns(ctx);
        populatePreCalcI8TablePatterns(ctx, SwishPatterns);
        populateSwishActivationPatterns(ctx, SwishPatterns);
        auto frozenSwishPatterns =
            FrozenRewritePatternSet(std::move(SwishPatterns), disabledPatterns, enabledPatterns);
        if (failed(applyPatternsGreedily(getOperation(), frozenSwishPatterns))) {
            return signalPassFailure();
        }

        // Quantized maxpools must be in int8 before sharing their stages: a maxpool computed from
        // another one no longer reads the dequantize
        RewritePatternSet maxPoolPatterns(ctx);
        populateFoldMaxPoolQuantizationPatterns(ctx, maxPoolPatterns);
        auto frozenMaxPoolPatterns =
            FrozenRewritePatternSet(std::move(maxPoolPatterns), disabledPatterns, enabledPatterns);
        if (failed(applyPatternsGreedily(getOperation(), frozenMaxPoolPatterns))) {
            return signalPassFailure();
        }

        shareMaxPoolStages(funcOp, rewriter);

        // After the quantization folding (a split quantized maxpool would no longer match it) and
        // the stage sharing (a stride-4 maxpool can read a stride-1 one)
        RewritePatternSet splitMaxPoolPatterns(ctx);
        populateSplitStride4MaxPoolPatterns(ctx, splitMaxPoolPatterns);
        // Other strides, e.g. 3 or different along H and W
        populateSplitStridedMaxPoolPatterns(ctx, splitMaxPoolPatterns);
        // Horizontal 1D maxpools, including the 1D stages of the strided split, before the NHWC to
        // NCHW conversion so that the transposes compose with the layout ones
        populateSwapHorizontalMaxPoolPatterns(ctx, splitMaxPoolPatterns);
        // Then kernels larger than the HW limits (including the stride-2 stage of a stride-4
        // maxpool), after the stage sharing which may already reduce them
        populateDecomposeLargeMaxPoolPatterns(ctx, splitMaxPoolPatterns);
        auto frozenSplitMaxPoolPatterns = FrozenRewritePatternSet(
            std::move(splitMaxPoolPatterns), disabledPatterns, enabledPatterns
        );
        if (failed(applyPatternsGreedily(getOperation(), frozenSplitMaxPoolPatterns))) {
            return signalPassFailure();
        }
    }
};

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>> createOptimizeLinalgForTorqPass() {
    return std::make_unique<OptimizeLinalgForTorqPass>();
}

} // namespace mlir::syna::torq
