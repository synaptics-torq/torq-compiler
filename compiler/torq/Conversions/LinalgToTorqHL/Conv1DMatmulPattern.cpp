// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Conversions/LinalgToTorqHL/Patterns.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/ExecutorAssignment.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/PatternMatch.h"

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "linalg-torq-conv1d-matmul-pattern"
namespace mlir::syna::torq {

namespace {

bool hasStaticShape(RankedTensorType type, ArrayRef<int64_t> expected) {
    if (!type || !type.hasStaticShape() || type.getRank() != static_cast<int64_t>(expected.size()))
        return false;

    return type.getShape() == expected;
}

// True if `op` is an elementwise linalg.generic producing exactly `shape`, or `shape`
// under a batch dimension.
bool isElementwiseOverShape(Operation *op, ArrayRef<int64_t> shape) {
    auto genericOp = dyn_cast_or_null<linalg::GenericOp>(op);
    if (!genericOp || genericOp.getNumDpsInits() != 1 || !linalg::isElementwise(genericOp))
        return false;
    auto type = dyn_cast<RankedTensorType>(genericOp.getResult(0).getType());
    if (!type)
        return false;
    ArrayRef<int64_t> resultShape = type.getShape();
    while (resultShape.size() > shape.size() && resultShape.front() == 1)
        resultShape = resultShape.drop_front();
    return resultShape == shape;
}

// A raised MatMulInteger is followed by its dequant block: a chain of
// elementwise ops over the matmul's own [M,N] shape. Left unmarked,
// LinalgSlicing slices each of those ops into its own scf.forall.
// Collecting the whole block into the matmul's fuse group makes the matmul
// its principal, and since LinalgSlicing leaves a raised MatMulInteger whole
// (TORQ_RAISED_MATMUL_INTEGER) the group stays unsliced and every intermediate
// stays in LRAM.
void collectRaisedMatmulEpilogue(
    linalg::MatmulOp matmulOp, SmallVectorImpl<Operation *> &groupOps, SmallVector<Value> &boundary
) {
    auto shape = cast<RankedTensorType>(matmulOp.getResult(0).getType()).getShape();
    groupOps.push_back(matmulOp);
    DenseSet<Operation *> inGroup{matmulOp.getOperation()};

    // Forward through the runtime scale, then include a compatible model bias and float clamp.
    // Do not absorb later consumers: gated MLP projections reconverge after dequant, and marking
    // that shared consumer from both matmuls creates two principals for one fuse-group output.
    Value tail = matmulOp.getResult(0);
    while (tail.hasOneUse()) {
        Operation *user = *tail.getUsers().begin();
        if (!isElementwiseOverShape(user, shape))
            break;
        groupOps.push_back(user);
        inGroup.insert(user);
        tail = user->getResult(0);
        auto genericOp = cast<linalg::GenericOp>(user);
        auto yieldOp = cast<linalg::YieldOp>(genericOp.getBody()->getTerminator());
        if (!yieldOp.getOperand(0).getDefiningOp<arith::MulFOp>())
            continue;

        // A trailing per-channel add is folded by MulPerChannelBiasPattern. The float clamp
        // matcher supplies the final ACT bounds; collect every op it advances over.
        if (tail.hasOneUse()) {
            Value scaled = tail;
            auto addOp = dyn_cast<linalg::GenericOp>(*tail.getUsers().begin());
            if (isElementwiseOverShape(addOp, shape) && addOp.getNumDpsInputs() == 2) {
                Operation *addFOp = getElementwiseBinaryOp(addOp, /*allowConstants=*/false);
                if (addFOp && isa<arith::AddFOp>(addFOp) &&
                    (addOp.getInputs()[0] == scaled || addOp.getInputs()[1] == scaled)) {
                    Value bias = addOp.getInputs()[0] == scaled ? addOp.getInputs()[1]
                                                                : addOp.getInputs()[0];
                    if (matchPerChannelFloatBias(bias, shape)) {
                        groupOps.push_back(addOp);
                        inGroup.insert(addOp);
                        tail = addOp.getResult(0);
                    }
                }
            }
        }
        Value foldedTail = tail;
        (void)foldForwardScaleClamp(foldedTail, 1, 12, 12);
        while (tail != foldedTail && tail.hasOneUse()) {
            Operation *foldedOp = *tail.getUsers().begin();
            if (!isElementwiseOverShape(foldedOp, shape))
                break;
            groupOps.push_back(foldedOp);
            inGroup.insert(foldedOp);
            tail = foldedOp->getResult(0);
        }
        if (tail == foldedTail)
            break;
    }
    Operation *outputOp = groupOps.back();

    // Iterate back over the full-shape broadcasts a standardization pass
    // materialized for the chain's runtime scalar and per-N operands. They are
    // elementwise over the same shape, so leaving them out would have them
    // sliced on their own and materialize a full [M,N] copy each.
    for (size_t i = 0; i < groupOps.size(); ++i)
        for (Value operand : groupOps[i]->getOperands()) {
            Operation *def = operand.getDefiningOp();
            if (!def || inGroup.contains(def) || !operand.hasOneUse())
                continue;
            if (!isElementwiseOverShape(def, shape))
                continue;
            groupOps.push_back(def);
            inGroup.insert(def);
        }

    // The asymmetric path's [M,2] rowsum reaches the row correction through an extract_slice.
    // Shape ops do not implement TilingInterface, so the backward marker cannot cross that edge;
    // retain the narrow matmul explicitly as an auxiliary member of the primary matmul's group.
    for (size_t i = 0; i < groupOps.size(); ++i)
        for (Value operand : groupOps[i]->getOperands()) {
            Value source = operand;
            if (auto sliceOp = source.getDefiningOp<tensor::ExtractSliceOp>())
                source = sliceOp.getSource();
            auto auxiliary = source.getDefiningOp<linalg::MatmulOp>();
            if (!auxiliary || auxiliary == matmulOp ||
                !auxiliary->hasAttr(TORQ_RAISED_MATMUL_INTEGER) || inGroup.contains(auxiliary))
                continue;
            groupOps.push_back(auxiliary);
            inGroup.insert(auxiliary);
        }

    for (Operation *op : groupOps)
        for (Value operand : op->getOperands()) {
            Operation *def = operand.getDefiningOp();
            if (!def || !inGroup.contains(def))
                boundary.push_back(operand);
        }

    // markFuseGroupBackward walks back from the group's output, so it has to be
    // last even though the broadcast sweep appended past it.
    std::swap(groupOps.back(), *llvm::find(groupOps, outputOp));
}

// True if `matmulOp` is the optional [M,2] rowsum matmul of a raised
// MatMulInteger: its result reaches the row correction through exactly one
// rank-reducing extract_slice that drops the unit second column. The primary
// matmul's result always reaches its correction directly, never through a
// slice, so this identifies the auxiliary unambiguously.
bool isRaisedMatmulRowsumAuxiliary(linalg::MatmulOp matmulOp) {
    Value result = matmulOp.getResult(0);
    if (!result.hasOneUse())
        return false;
    auto slice = dyn_cast<tensor::ExtractSliceOp>(*result.getUsers().begin());
    if (!slice)
        return false;
    auto srcTy = dyn_cast<RankedTensorType>(slice.getSource().getType());
    auto resTy = dyn_cast<RankedTensorType>(slice.getResult().getType());
    return srcTy && resTy && srcTy.getRank() == 2 && resTy.getRank() == 1 &&
           resTy.getShape()[0] == srcTy.getShape()[0];
}

// Lower a rank-2 `linalg.matmul` to torq_hl.fully_connected when its output feeds a
// pointwise epilogue chain (per-channel bias and any truncf/clamp or
// requantize/clamp, with optional transpose/expand_shape layout steps), folding that
// chain into the fully_connected op. This eliminates dangling elementwise
// linalg.generic ops that have no NSS/slice lowering.
//
// Pattern is element-type agnostic: it handles both the bf16 path and the
// integer (i8/i32) requantize path produced by quantized ONNX models. The
// post-matmul layout chain (transpose -> optional expand_shape) is shared
// between the two; only the bias/scale folding differs.
//
// Layout assumed (historically this chain was produced by a Conv1D-as-matmul
// lowering; the pattern matches any rank-2 matmul with the same shape):
//   %input       : [Ow, K]       (matmul LHS)
//   %filter_T    : [K, F]        (matmul RHS)
//   %matmul      : [Ow, F]       (element type matches the fully_connected output)
//   %trans       = linalg.transpose %matmul -> [F, Ow]
//   %expand      = tensor.expand_shape %trans -> [1, F, Ow]   (optional)
//
// followed by either:
//   bf16 path:
//     %add   = linalg.generic addf(%expand, %bias_f32) -> [1, F, Ow] f32
//     %trunc = linalg.generic truncf(%add)             -> [1, F, Ow] bf16
//   integer path:
//     %add   = linalg.generic addi(%expand, %bias_i32) -> [1, F, Ow] i32
//     %req   = linalg.generic apply_scale + clamp + trunci -> [1, F, Ow] i8
//
// We emit:
//   %fc          = torq_hl.fully_connected(%input, %weights[F,K], %bias)
//                                                                 -> [Ow, F]
//   %trans2      = linalg.transpose %fc                            -> [F, Ow]
//   %expand2     = tensor.expand_shape %trans2                     -> [1, F, Ow]
//
// where %bias is `[F]` for the bf16 path and an interleaved `[2*F]`
// bias/scale buffer for the integer path. The bottom-most folded op (truncf
// or requantize) is replaced with %expand2; the matmul, post-matmul
// transpose and expand_shape become dead and are DCE'd.
//
// The bias add can also come before the expand_shape or the transpose (e.g. a matmul tile
// [Ow, F] + bias, then expand_shape to [1, Ow, F]), so the channel dim of the plan is mapped
// back to the FC output by channelDimInFcOutput().

// The dim of the [Ow, F] FC output that the plan's channel dim stands for. That dim belongs to
// the result of plan.channelDimOp (the fused output if unset): map it back through the
// expand_shape and transpose ops of the chain from the anchor that come before the chain op
// reading that result.
static int64_t channelDimInFcOutput(const FusionPlan &plan) {
    int64_t dim = *plan.channelDim;
    Operation *dimOp = plan.channelDimOp;
    Value fusedOutput = plan.getFusedOutput();
    SmallVector<Operation *> reshapes;
    // Walk the chain the way createFusionPlan() does.
    for (Operation *op = plan.anchor; op->getResult(0) != fusedOutput;) {
        op = *op->getUsers().begin();
        if (dimOp && (op == dimOp || llvm::is_contained(op->getOperands(), dimOp->getResult(0))))
            break;
        if (isa<tensor::ExpandShapeOp, linalg::TransposeOp>(op))
            reshapes.push_back(op);
    }
    for (Operation *op : llvm::reverse(reshapes)) {
        if (auto expandOp = dyn_cast<tensor::ExpandShapeOp>(op)) {
            for (auto [srcDim, group] : llvm::enumerate(expandOp.getReassociationIndices())) {
                if (llvm::is_contained(group, dim)) {
                    dim = srcDim;
                    break;
                }
            }
        }
        else {
            // Result dim i of a linalg.transpose is dim permutation[i] of its input.
            dim = cast<linalg::TransposeOp>(op).getPermutation()[dim];
        }
    }
    LLVM_DEBUG(
        llvm::dbgs() << "[" DEBUG_TYPE "] Channel dim " << *plan.channelDim << " -> FC output dim "
                     << dim << "\n"
    );
    return dim;
}

struct Conv1DMatmulToTorqHlFCPattern : public OpRewritePattern<linalg::MatmulOp> {
  private:
    const int _shift8b;
    const int _shift16b;
    const bool _markFuseGroups;

  public:
    Conv1DMatmulToTorqHlFCPattern(
        MLIRContext *context, int shift8b, int shift16b, bool markFuseGroups
    )
        // Higher benefit than Conv2DMatmulOpConversion's default (1) so this
        // pattern wins for rank-2 matmuls carrying the fusible FC epilogue.
        : OpRewritePattern(context, /*benefit=*/2), _shift8b(shift8b), _shift16b(shift16b),
          _markFuseGroups(markFuseGroups) {}

    LogicalResult replaceWithTorqMatmul(linalg::MatmulOp srcOp, PatternRewriter &rewriter) const {
        // Fallback rewrite when no fusible conv/fc chain is present:
        // emit plain torq_hl.matmul with neutral bias/scale parameters.
        LLVM_DEBUG(
            llvm::dbgs() << "[" DEBUG_TYPE "] Falling back to torq_hl.matmul for: " << srcOp << "\n"
        );
        auto outTy = mlir::cast<RankedTensorType>(srcOp.getResult(0).getType());
        auto [outMin, outMax] = getDTypeRange(outTy.getElementType());

        const std::vector<int32_t> bias = {0};
        const std::vector<int32_t> scale = {1};
        Value biasScale = createI32Const(rewriter, srcOp, interleave(bias, scale));

        auto matMulOp = torq_hl::MatMulOp::create(
            rewriter, srcOp->getLoc(), outTy, createInitTensor(srcOp, rewriter, outTy), 0, outMin,
            outMax, 0, biasScale, srcOp.getOperand(0), srcOp.getOperand(1),
            srcOp->hasAttr(TORQ_MATMUL_LHS_UNSIGNED)
        );

        // linalg::MatmulOp is accumulating, but torq_hl::MatmulOp is not, so we do the addition
        // explicitly. The exception is MatMulInteger: it always inits with a zero splat, so there
        // is nothing to add back.
        if (srcOp->hasAttr(TORQ_RAISED_MATMUL_INTEGER)) {
            rewriter.replaceOp(srcOp, matMulOp.getResult(0));
            return success();
        }

        FailureOr<Value> resultVal =
            addInitToResult(srcOp.getOutputs().front(), matMulOp.getResult(0), rewriter);
        if (failed(resultVal)) {
            rewriter.eraseOp(matMulOp);
            return rewriter.notifyMatchFailure(srcOp, "failed to add init value");
        }

        rewriter.replaceOp(srcOp, *resultVal);
        return success();
    }

    LogicalResult
    matchAndRewrite(linalg::MatmulOp matmulOp, PatternRewriter &rewriter) const override {
        LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "] Attempting match on: " << matmulOp << "\n");

        if (_markFuseGroups && isMarkedFuseGroup(matmulOp)) {
            LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "] Skipping already-marked fuse group\n");
            return rewriter.notifyMatchFailure(matmulOp, "Already marked");
        }

        // The epilogue of a MatMulInteger raised by RaiseMatMulInteger is a
        // runtime-scale dequant to float, not a QDQ requantize, so
        // QMatmulToFCConvert does not own it -- but isQuantizedMatmulChain
        // below still claims it (a bare sitofp reads as a scale-one dequant),
        // which would strand the matmul on the host/CSS fallback. Emit the
        // bare torq_hl.matmul and let the dequant lower through its own
        // elementwise patterns.
        if (matmulOp->hasAttr(TORQ_RAISED_MATMUL_INTEGER)) {
            LLVM_DEBUG(
                llvm::dbgs() << "[" DEBUG_TYPE "] Raised MatMulInteger: emitting bare matmul\n"
            );
            if (_markFuseGroups) {
                // The rowsum auxiliary joins the primary matmul's fuse group when the
                // primary is marked. If it were visited first and marked standalone,
                // the primary's collector would add a second group id to the same op;
                // refusing here keeps the group assignment independent of the order
                // the driver visits the two matmuls.
                if (isRaisedMatmulRowsumAuxiliary(matmulOp)) {
                    return rewriter.notifyMatchFailure(
                        matmulOp, "rowsum auxiliary is marked with its primary matmul"
                    );
                }
                SmallVector<Operation *> groupOps;
                SmallVector<Value> boundary;
                collectRaisedMatmulEpilogue(matmulOp, groupOps, boundary);
                if (!markFuseGroupBackward(
                        groupOps.back()->getResult(0), boundary, rewriter,
                        matmulOp->getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID)
                    ))
                    return failure();
                for (Operation *groupOp : groupOps)
                    if (isa<linalg::MatmulOp>(groupOp) && groupOp != matmulOp)
                        markOpFuseGroup(
                            groupOp, rewriter,
                            matmulOp->getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID)
                        );
                return success();
            }
            return replaceWithTorqMatmul(matmulOp, rewriter);
        }

        // QDQ quantized chains are owned by QMatmulToFCConvert. This pattern has
        // higher benefit and is tried first on every linalg.matmul, so without
        // this check it can spuriously match a quantized FC matmul and
        // permanently steal it from QMatmulToFCConvert.
        if (isQuantizedMatmulChain(matmulOp)) {
            return rewriter.notifyMatchFailure(
                matmulOp, "quantized matmul handled by QMatmulToFCConvert"
            );
        }

        // f16/f32/f64 matmuls are not supported on the NPU (only bf16 and
        // integer). Return early so the op stays as linalg.matmul and
        // MarkHostExecutorPass routes it to the host. This mirrors
        // Conv2DMatmulOpConversion and is needed because this pattern has
        // higher benefit and is tried first on every linalg.matmul.
        auto isUnsupportedFloat = [](Type elemTy) {
            return elemTy.isF16() || elemTy.isF32() || elemTy.isF64();
        };
        auto lhsType = dyn_cast<RankedTensorType>(matmulOp.getInputs()[0].getType());
        auto rhsType = dyn_cast<RankedTensorType>(matmulOp.getInputs()[1].getType());
        if ((lhsType && isUnsupportedFloat(lhsType.getElementType())) ||
            (rhsType && isUnsupportedFloat(rhsType.getElementType()))) {
            return rewriter.notifyMatchFailure(
                matmulOp, "Matmul with unsupported float input (f16/f32/f64) on NPU"
            );
        }

        auto loc = matmulOp.getLoc();

        Value input = matmulOp.getInputs()[0];
        Value weights = matmulOp.getInputs()[1];
        Value matmulResult = matmulOp.getResult(0);

        auto matmulType = dyn_cast<RankedTensorType>(matmulResult.getType());
        if (!matmulType || !matmulType.hasStaticShape() || matmulType.getRank() != 2) {
            return rewriter.notifyMatchFailure(matmulOp, "Expected static 2D matmul output");
        }
        int64_t Ow = matmulType.getShape()[0];
        int64_t F = matmulType.getShape()[1];
        LLVM_DEBUG(
            llvm::dbgs() << "[" DEBUG_TYPE "] Matmul output shape: [" << Ow << ", " << F << "]\n"
        );

        auto inputType = dyn_cast<RankedTensorType>(input.getType());
        auto weightsType = dyn_cast<RankedTensorType>(weights.getType());
        if (!inputType || !weightsType || !inputType.hasStaticShape() ||
            !weightsType.hasStaticShape() || inputType.getRank() != 2 ||
            weightsType.getRank() != 2) {
            return rewriter.notifyMatchFailure(matmulOp, "Expected static 2D matmul inputs");
        }
        int64_t K = inputType.getShape()[1];

        // Recover [K, F] weights. Canonicalization folds the filter transpose into the
        // constant, so the matmul RHS lands directly as [K, F].

        if (!hasStaticShape(weightsType, {K, F})) {
            return rewriter.notifyMatchFailure(matmulOp, "Unexpected weights layout");
        }
        LLVM_DEBUG(
            llvm::dbgs() << "[" DEBUG_TYPE "] Weights shape: [" << K << ", " << F
                         << "], input shape: [" << Ow << ", " << K << "]\n"
        );

        bool preserveInit = false;
        Value matmulInit = matmulOp.getDpsInits()[0];
        if (!isAllZerosTensor(matmulInit)) {
            auto initType = dyn_cast<RankedTensorType>(matmulInit.getType());
            if (initType && initType.getElementType().isBF16()) {
                preserveInit = true;
            }
            else if (!_markFuseGroups && initType && !initType.getElementType().isFloat()) {
                // Integer non-zero init: fall back to torq_hl.matmul + add.
                return replaceWithTorqMatmul(matmulOp, rewriter);
            }
            // Non-bf16 float init (typically f32 accumulate): try the fusion
            // plan so a trailing truncf can still become torq_hl.fully_connected.
        }

        // Build fusion plan and compute bias/scale using PatternUtils helpers
        auto output = matmulOp.getResult(0);
        LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "] Building fusion plan\n");
        FailureOr<FusionPlan> fusionPlanOr = buildFusionPlanAndRebindOutput(output);
        if (failed(fusionPlanOr) || !fusionPlanOr->isFusable()) {
            LLVM_DEBUG(
                llvm::dbgs() << "[" DEBUG_TYPE "] Fusion plan not fusable"
                             << (failed(fusionPlanOr) ? " (failed to build)" : "") << "\n"
            );
            if (_markFuseGroups) {
                // Discovery-only mode: mark the chain and defer material rewrite.
                LLVM_DEBUG(
                    llvm::dbgs() << "[" DEBUG_TYPE "] Marking fuse group (non-fusable path)\n"
                );
                if (!markFuseGroupBackward(
                        output, {input, weights}, rewriter,
                        matmulOp->getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID)
                    ))
                    return failure();
                return success();
            }
            return replaceWithTorqMatmul(matmulOp, rewriter);
        }
        LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "] Fusion plan built successfully\n");

        if (_markFuseGroups) {
            // Discovery-only mode: mark before any bias/scale IR materialization.
            LLVM_DEBUG(llvm::dbgs() << "[" DEBUG_TYPE "] Marking fuse group (fusable path)\n");
            if (!markFuseGroupBackward(
                    output, {input, weights}, rewriter,
                    matmulOp->getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID)
                ))
                return failure();
            return success();
        }

        RankedTensorType finalType = cast<RankedTensorType>(output.getType());
        // Compute per-channel bias value and scale/clamp info from fused chain
        std::optional<Value> optionalWeightZpV;
        ScaleClampInfo scInfo = getDefaultScaleClampInfo(finalType, output.getDefiningOp());

        // No per-channel evidence in the chain (e.g. a per-tensor requantization): the
        // bias, which still carries the per-channel zero-point correction, is per
        // output channel F.
        if (fusionPlanOr->channelDim.value() < 0) {
            fusionPlanOr->channelDim = 1;
            fusionPlanOr->channelDimOp = nullptr;
        }

        FailureOr<Value> biasV = computeBiasAndRescaleInfo(
            *fusionPlanOr, fusionPlanOr->channelDim.value(), optionalWeightZpV, scInfo
        );
        if (failed(biasV)) {
            LLVM_DEBUG({ llvm::dbgs() << "computeBias: no bias found, setting zero bias\n"; });
            // Default to the channel dim for zero bias, matching getDefaultBiasScale's sizing.
            biasV = getDefaultBiasScale(matmulOp, finalType, rewriter, 1);
            fusionPlanOr->channelDim = 1;
            fusionPlanOr->channelDimOp = nullptr;
        }

        LLVM_DEBUG(
            llvm::dbgs() << "[" DEBUG_TYPE "] Scale/clamp info: zp=" << scInfo.zp
                         << " min=" << scInfo.min << " max=" << scInfo.max
                         << " shift=" << scInfo.scaleShift << "\n"
        );

        Type fcElemType = finalType.getElementType();

        for (auto &op : llvm::reverse(fusionPlanOr->opsToFuse)) {
            if (op->use_empty()) {
                // Remove now-dead ops from fused tail after bias/scale extraction.
                rewriter.eraseOp(op);
            }
        }
        // Mark filter constants as compile-time const so they can be packed
        // into the static section.
        if (auto wDef = weights.getDefiningOp()) {
            weights = createCompileTimeConstOp(wDef, rewriter).value_or(weights);
        }

        {
            rewriter.setInsertionPoint(output.getDefiningOp());
            // Build the torq_hl.fully_connected:
            //   $input   (input_slot) : matmul LHS [Ow, K]   → N=Ow, IC=K
            //   $weights (weight_slot): filterT [K, F]   → IC=K, OC=F
            //   $bias                 : [F] for float, interleaved bias/scale [2*F] for integer
            //   output                : [Ow, F] in fcElemType
            // is_batch_scaled=false so bias applies per-OC=F (per-output-channel).
            LLVM_DEBUG(
                llvm::dbgs() << "[" DEBUG_TYPE "] Emitting torq_hl.fully_connected: [" << Ow << ", "
                             << F << "] elem=" << fcElemType << " expand_shape="
                             << (fusionPlanOr->includedExpandShape ? "yes" : "no") << "\n"
            );
            auto fcOutType = RankedTensorType::get({Ow, F}, fcElemType);
            Value fcInit = createInitTensor(matmulOp, rewriter, fcOutType);

            // The bias is per row of the [Ow, F] output when its channel dim is dim 0 there.
            bool isBatchBias = channelDimInFcOutput(*fusionPlanOr) == 0;

            // scInfo carries the default output attributes plus any folded
            // truncf/clamp data, so the FC op can consume it unconditionally.
            auto fcOp = torq_hl::FullyConnectedOp::create(
                rewriter, loc, fcOutType, fcInit, /*inputZp=*/0, /*weightZp=*/0, scInfo.zp,
                scInfo.min, scInfo.max, scInfo.scaleShift, torq_hl::VectorizationModeEnum::None,
                weights, *biasV, input, isBatchBias
            );
            Value finalResult = fcOp.getResult(0); // [Ow, F]

            if (preserveInit) {
                FailureOr<Value> accumulated = addInitToResult(matmulInit, finalResult, rewriter);
                assert(succeeded(accumulated) && "failed to add bf16 init");
                finalResult = *accumulated;
            }

            // Rebuild the original output layout.
            if (fusionPlanOr->includedTranspose) {
                auto transposeOp = cast<linalg::TransposeOp>(*fusionPlanOr->includedTranspose);
                auto perm = Permutation(transposeOp.getPermutation());
                finalResult = transposeValue(finalResult, perm, loc, rewriter);
            }

            if (fusionPlanOr->includedExpandShape) {
                auto expandOp = cast<tensor::ExpandShapeOp>(*fusionPlanOr->includedExpandShape);
                auto reassoc = expandOp.getReassociationIndices();
                auto expandType = cast<RankedTensorType>(expandOp.getType());

                finalResult =
                    tensor::ExpandShapeOp::create(
                        rewriter, loc, RankedTensorType::get(expandType.getShape(), fcElemType),
                        finalResult, reassoc
                    )
                        .getResult();
            }

            // Replace the bottom-most fused op (truncf or bias add) with the new
            // FC + transpose + expand chain. The matmul, the post-matmul transpose
            // and the expand_shape become dead and are DCE'd by the canonicalizer
            // that runs at the end of the pre-conversion pass.
            LLVM_DEBUG(
                llvm::dbgs() << "[" DEBUG_TYPE "] Successfully replaced Conv1D matmul [" << F
                             << ", " << Ow << "] (K=" << K << ") with torq_hl.fully_connected\n"
            );
            rewriter.replaceOp(output.getDefiningOp(), finalResult);

            return success();
        }
    }
};

} // namespace

void populateLinalgToTorqHLConv1DMatmulPatterns(
    MLIRContext *context, RewritePatternSet &patterns, bool markFuseGroups
) {
    patterns.insert<Conv1DMatmulToTorqHlFCPattern>(context, 28, 12, markFuseGroups);
}

} // namespace mlir::syna::torq
