// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/ComputeConstants.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/ExecutorAssignment.h"

#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Codegen/LLVMCPU/Passes.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/hal/local/executable_library.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/ExecutionEngine/ExecutionEngine.h"
#include "mlir/ExecutionEngine/OptUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Matchers.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Pass/PassManager.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/TargetSelect.h"

#include <algorithm>
#include <cmath>
#include <deque>
#include <numeric>
#include <optional>

#define DEBUG_TYPE "torq-pattern-utils"

using namespace mlir::syna::torq_hl;
using namespace mlir::linalg;

namespace mlir::syna::torq {

const std::string TORQ_FUSE_GROUP_ID = "torq-fuse-group-id";

const std::string TORQ_FUSE_GROUP = "torq-fuse-group";
const std::string TORQ_BROADCAST_MATMUL = "torq-broadcast-matmul";
const std::string TORQ_RAISED_MATMUL_INTEGER = "torq-raised-matmul-integer";
const std::string TORQ_MATMUL_LHS_UNSIGNED = "torq-matmul-lhs-unsigned";

std::optional<int64_t> getConstIntValue(Value val) {
    auto constOp = val.getDefiningOp<arith::ConstantOp>();

    if (!constOp)
        return std::nullopt;

    return getConstantIntValue(constOp.getValue());
}

static std::optional<float> getFloatValue(Value val) {
    // Handle truncf/extf operations that convert from constant float
    if (auto truncOp = val.getDefiningOp<arith::TruncFOp>()) {
        return getFloatValue(truncOp.getIn());
    }
    if (auto extOp = val.getDefiningOp<arith::ExtFOp>()) {
        return getFloatValue(extOp.getIn());
    }

    auto constOp = val.getDefiningOp<arith::ConstantOp>();

    if (!constOp)
        return std::nullopt;

    FloatAttr fillValueAttr = dyn_cast<FloatAttr>(constOp.getValue());
    if (!fillValueAttr)
        return std::nullopt;

    APFloat fillValueAPFloat = fillValueAttr.getValue();

    return fillValueAPFloat.convertToFloat();
}

static bool isExcludedFromFuseGroup(Operation *op) {
    return isa<arith::ConstantOp, tensor::EmptyOp,
               mlir::iree_compiler::IREE::TensorExt::DispatchTensorLoadOp,
               mlir::iree_compiler::IREE::HAL::InterfaceBindingSubspanOp>(op) ||
           getTargetExecutor(op) == torq_hl::Executor::Host;
}

// Returns the TORQ_FUSE_GROUP array with `fuseGroupAttr` appended, or nullopt
// if the op already has that id.
static std::optional<ArrayAttr> nextFuseGroupAttr(Operation *op, IntegerAttr fuseGroupAttr) {
    SmallVector<Attribute> newAttr;
    if (ArrayAttr oldAttr = op->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP)) {
        if (llvm::is_contained(oldAttr, fuseGroupAttr))
            return std::nullopt;
        llvm::append_range(newAttr, oldAttr);
    }
    newAttr.push_back(fuseGroupAttr);
    return ArrayAttr::get(op->getContext(), newAttr);
}

// Shared core of the two mark entry points: exclusion and TilingInterface
// checks, id dedup, and applying the resulting attr. `apply` installs the
// attribute, either through the rewriter or directly (silent).
static bool markFuseGroupChecked(
    Operation *op, IntegerAttr fuseGroupAttr, llvm::function_ref<void(ArrayAttr)> apply
) {
    if (!op || isExcludedFromFuseGroup(op) || !isa<TilingInterface>(op))
        return false;
    std::optional<ArrayAttr> newAttr = nextFuseGroupAttr(op, fuseGroupAttr);
    if (!newAttr)
        return false;
    apply(*newAttr);
    return true;
}

bool markOpFuseGroup(
    Operation *op, PatternRewriter &rewriter, const std::optional<IntegerAttr> &maybeFuseGroupAttr
) {
    if (!maybeFuseGroupAttr)
        return false;
    IntegerAttr fuseGroupAttr = *maybeFuseGroupAttr;
    return markFuseGroupChecked(op, fuseGroupAttr, [&](ArrayAttr attr) {
        rewriter.modifyOpInPlace(op, [&]() { op->setAttr(TORQ_FUSE_GROUP, attr); });
    });
}

// Sets the fuse-group attribute without going through the rewriter. Used by
// markFuseGroupBackward so shared producers do not requeue every consumer via
// modifyOpInPlace (that cascade breaks greedy convergence on large models).
static bool markOpFuseGroupSilent(Operation *op, IntegerAttr fuseGroupAttr) {
    return markFuseGroupChecked(op, fuseGroupAttr, [&](ArrayAttr attr) {
        op->setAttr(TORQ_FUSE_GROUP, attr);
    });
}

// True if the reshape only inserts or drops unit dims, as when a 1D conv or
// pool is lifted to 2D: every reassociation group has at most one non-unit dim
// on its expanded side. Space-to-depth splits a dim and does not qualify.
template <typename ReshapeOp> static bool isUnitDimReshape(ReshapeOp op) {
    RankedTensorType expandedTy;
    if constexpr (std::is_same_v<ReshapeOp, tensor::ExpandShapeOp>)
        expandedTy = op.getResultType();
    else
        expandedTy = op.getSrcType();
    return llvm::all_of(op.getReassociationIndices(), [&](const ReassociationIndices &group) {
        return llvm::count_if(group, [&](int64_t d) { return expandedTy.getDimSize(d) != 1; }) <= 1;
    });
}

// True if the collapse only merges dims into its innermost result dim
static bool isInnermostDimsCollapse(tensor::CollapseShapeOp op) {
    SmallVector<ReassociationIndices> reassoc = op.getReassociationIndices();
    return llvm::all_of(ArrayRef(reassoc).drop_back(), [](const ReassociationIndices &group) {
        return group.size() == 1;
    });
}

// True for a copy linalg.generic whose input map is a permutation and output map the identity
static bool isPermutationCopyGeneric(linalg::GenericOp op) {
    if (!op.isAllParallelLoops() || !op.isSingleInputOutput() || !op.isSingleYieldOp())
        return false;
    SmallVector<AffineMap> maps = op.getIndexingMapsArray();
    if (!maps[0].isPermutation() || !maps[1].isIdentity())
        return false;
    auto yieldOp = cast<linalg::YieldOp>(op.getBody()->getTerminator());
    return yieldOp.getOperand(0) == op.getBody()->getArgument(0);
}

Value peelPadAndReshapeSource(Value value) {
    while (value) {
        if (auto padOp = value.getDefiningOp<tensor::PadOp>()) {
            value = padOp.getSource();
            continue;
        }
        // ConvertNhwc inserts NHWC→NCHW transpose in front of conv. Stopping at
        // the NCHW result leaves that transpose unmarked, so a 1x1 that fits
        // alone is not tiled and the full NCHW dest plus conv overflow LRAM.
        // Do not peel a space-to-depth expand/collapse: walking it pulls the
        // full pre-s2d frame into a 1x1 tile that then fits unchanged and
        // overflows LRAM.
        if (auto transposeOp = value.getDefiningOp<linalg::TransposeOp>()) {
            value = transposeOp.getDpsInputs()[0];
            continue;
        }
        // SplitSmallChannelTranspose leaves a collapse of the innermost dims after the transpose
        // and emits its first transpose as a copy generic. The collapse keeps the outer dims, so
        // the tiles of the consumer are tiles of the transposes.
        if (auto collapseOp = value.getDefiningOp<tensor::CollapseShapeOp>();
            collapseOp && collapseOp.getSrc().getDefiningOp<linalg::TransposeOp>() &&
            isInnermostDimsCollapse(collapseOp)) {
            value = collapseOp.getSrc();
            continue;
        }
        if (auto genericOp = value.getDefiningOp<linalg::GenericOp>();
            genericOp && isPermutationCopyGeneric(genericOp)) {
            value = genericOp.getDpsInputs()[0];
            continue;
        }
        // A 1D conv/pool lifted to 2D puts a unit-dim expand between its pad and
        // the op. Walk it so the pad joins the group. Other reshapes (such as a
        // single-channel input's layout change) stay group boundaries.
        if (auto expandOp = value.getDefiningOp<tensor::ExpandShapeOp>();
            expandOp && isUnitDimReshape(expandOp) &&
            expandOp.getSrc().getDefiningOp<tensor::PadOp>()) {
            value = expandOp.getSrc();
            continue;
        }
        break;
    }
    return value;
}

bool isHwLegalConvPad(
    llvm::ArrayRef<int64_t> lrtbPad, int64_t kH, int64_t kW, int64_t strideH, int64_t strideW
) {
    if (lrtbPad.size() != 4 || kH < 1 || kW < 1)
        return false;
    if (llvm::all_of(lrtbPad, [](int64_t p) { return p == 0; }))
        return true;
    int64_t leftB = (kW - 1) / 2;
    int64_t rightB = kW - leftB - 1;
    int64_t topB = (kH - 1) / 2;
    int64_t bottomB = kH - topB - 1;
    int64_t stride = std::max(strideH, strideW);
    // Stride > 2 is only [SH, 1] here, which ConvPoolKernelLayoutPass turns into
    // stride 1 with the pad as attributes. Leaving tensor.pad in front
    // overflows LRAM.
    if (stride > 2)
        return true;
    // 1D-as-2D stride-2 (exactly one kernel dim is 1): integer DW s2 forces
    // left=right=1, so SAME [0,1] on the long axis must fold, not stay as
    // tensor.pad (that double-pads).
    if (stride >= 2 && ((kH == 1) != (kW == 1))) {
        auto axis01 = [](int64_t a, int64_t b) { return a >= 0 && a <= 1 && b >= 0 && b <= 1; };
        if (kH == 1)
            return lrtbPad[2] == 0 && lrtbPad[3] == 0 && axis01(lrtbPad[0], lrtbPad[1]);
        return lrtbPad[0] == 0 && lrtbPad[1] == 0 && axis01(lrtbPad[2], lrtbPad[3]);
    }
    // 2D k>1 stride-2: the stride-2 lowering derives the border from the
    // kernel and only the alignment phase from the pad, and it computes
    // in/2 outputs. A pad left as tensor.pad turns the conv into VALID on an
    // even frame with (in-k)/2+1 outputs, which that lowering cannot
    // execute, so the pad must fold regardless of how it compares to the
    // stride-1 border.
    if (stride == 2 && kH > 1 && kW > 1)
        return true;
    // The HW forges at most nss_max_kernel_width / 2 border columns on each
    // side (knl_l / knl_r are 2 bits), and kernels taller than
    // nss_max_kernel_height (the validated 7x7 limit) are only lowered as
    // valid convs: such a kernel keeps its pad on that axis explicit.
    if (std::max(leftB, rightB) > HwInfo::nss_max_kernel_width / 2 &&
        (lrtbPad[0] != 0 || lrtbPad[1] != 0))
        return false;
    if (std::max(topB, bottomB) > HwInfo::nss_max_kernel_height / 2 &&
        (lrtbPad[2] != 0 || lrtbPad[3] != 0))
        return false;
    // A tile cut along W or H keeps only part of the border, so each side may
    // be smaller than the kernel border but never larger.
    return lrtbPad[0] <= leftB && lrtbPad[1] <= rightB && lrtbPad[2] <= topB &&
           lrtbPad[3] <= bottomB;
}

void eraseDeadFoldOps(PatternRewriter &rewriter, llvm::ArrayRef<Operation *> foldOps) {
    for (Operation *op : llvm::reverse(foldOps))
        if (op && op->use_empty())
            rewriter.eraseOp(op);
}

void selectFoldedOrExplicitConvPad(
    Value &input, Value origInput, PaddingInfo &padInfo, PatternRewriter &rewriter,
    llvm::ArrayRef<Operation *> foldOps, int64_t kH, int64_t kW, int64_t strideH, int64_t strideW
) {
    if (!input.getDefiningOp<tensor::PadOp>() &&
        isHwLegalConvPad(padInfo.lrtbPad, kH, kW, strideH, strideW))
        return;
    input = origInput;
    padInfo = PaddingInfo{};
    eraseDeadFoldOps(rewriter, foldOps);
}

// True if `value` is a constant or a pure reshape/broadcast/transpose/
// elementwise/reduction pipeline over constants (typical weight/bias
// preprocessing). Shared producers of this kind stay out of NPU fuse groups
// (tiling them breaks dominance). Unique ones are marked so they fuse into
// the consumer tile. Reductions over constants (weight zero-point) are
// included so residual-vs-bias slicing can treat them as constant-like.
// Memoized so a producer shared by many consumers is classified once; without
// it the walk is exponential on large reconverging graphs (NNNR3 GRU chains).
static bool isConstantLikeProducer(Value value, llvm::DenseMap<Value, bool> &memo) {
    if (auto it = memo.find(value); it != memo.end())
        return it->second;
    auto recurse = [&](Value v) { return isConstantLikeProducer(v, memo); };
    bool result = [&] {
        Operation *op = value.getDefiningOp();
        if (!op)
            return false;
        // ConstantLike covers arith.constant and similar leaves. tensor.empty is
        // not ConstantLike but is a typical DPS init. isMemoryEffectFree is too
        // broad: elementwise over activations is effect-free but must stay in the
        // NPU fuse group.
        if (op->hasTrait<OpTrait::ConstantLike>() || isa<tensor::EmptyOp>(op))
            return true;
        // Dest is not payload (often extract_slice of empty with a tile loop IV).
        if (auto fillOp = dyn_cast<linalg::FillOp>(op))
            return llvm::all_of(fillOp.getDpsInputs(), recurse);
        // Offsets/sizes/strides are indices. A slice of a constant (scale, zp,
        // empty) stays constant-like when those indices are tile loop IVs.
        if (auto extractOp = dyn_cast<tensor::ExtractSliceOp>(op))
            return recurse(extractOp.getSource());
        if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, linalg::TransposeOp,
                linalg::BroadcastOp>(op)) {
            return llvm::all_of(op->getOperands(), recurse);
        }
        // An init the payload reads (accumulate into a live tensor) is payload
        // too, not just a destination.
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
            return llvm::all_of(linalgOp.getDpsInputs(), recurse) &&
                   llvm::all_of(linalgOp.getDpsInitsMutable(), [&](OpOperand &init) {
                       return !linalgOp.payloadUsesValueFromOperand(&init) || recurse(init.get());
                   });
        }
        return false;
    }();
    memo[value] = result;
    return result;
}

bool isConstantLikeProducer(Value value) {
    llvm::DenseMap<Value, bool> memo;
    return isConstantLikeProducer(value, memo);
}

// Unique blocked dequant of binding-loaded weights: one non-constant DPS
// input (the i8 tensor), constant scale/zp, and a sitofp+mulf body. Integer
// input-zp subtract and rescale have the same input counts but stay i8/i32
// and must not join the group (they pin full spatial dests on depthwise).
static bool isUniqueWeightDequant(Operation *op) {
    auto genericOp = dyn_cast<linalg::GenericOp>(op);
    if (!genericOp || genericOp.getNumDpsInputs() < 2)
        return false;
    int nonConst = 0;
    int constIns = 0;
    for (Value in : genericOp.getDpsInputs()) {
        if (isConstantLikeProducer(in))
            ++constIns;
        else
            ++nonConst;
    }
    if (nonConst != 1 || constIns < 1)
        return false;
    bool hasSiToFp = false;
    bool hasMulF = false;
    genericOp.getBody()->walk([&](Operation *inner) {
        hasSiToFp = hasSiToFp || isa<arith::SIToFPOp>(inner);
        hasMulF = hasMulF || isa<arith::MulFOp>(inner);
    });
    return hasSiToFp && hasMulF;
}

// True if `value` can reach any of `stops` through defining ops (DAG search).
static bool canReachStop(
    Value value, const llvm::SmallVector<Value> &stops, llvm::SmallDenseSet<Value> &visited
) {
    if (!visited.insert(value).second)
        return false;
    if (llvm::is_contained(stops, value))
        return true;
    if (isConstantLikeProducer(value))
        return false;
    Operation *op = value.getDefiningOp();
    if (!op)
        return false;
    // Follow compute inputs only; shared empty/fill inits would falsely connect
    // residual branches to the main fuse path.
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
        for (Value operand : linalgOp.getDpsInputs()) {
            if (canReachStop(operand, stops, visited))
                return true;
        }
        return false;
    }
    for (Value operand : op->getOperands()) {
        if (canReachStop(operand, stops, visited))
            return true;
    }
    return false;
}

static bool isVolumePreservingExtractSlice(tensor::ExtractSliceOp extractOp) {
    auto srcTy = dyn_cast<ShapedType>(extractOp.getSource().getType());
    auto resTy = dyn_cast<ShapedType>(extractOp.getResult().getType());
    return srcTy && resTy && srcTy.hasStaticShape() && resTy.hasStaticShape() &&
           srcTy.getNumElements() == resTy.getNumElements();
}

// Unique transpose-then-compute user of `value`, if any.
static Operation *uniqueComputeUser(Value value) {
    llvm::SmallDenseSet<Value> seen;
    while (value.hasOneUse() && seen.insert(value).second) {
        Operation *user = *value.getUsers().begin();
        if (isa<linalg::TransposeOp>(user) && user->getNumResults() == 1) {
            value = user->getResult(0);
            continue;
        }
        return user;
    }
    return nullptr;
}

// Low/high pad amounts per dim. TOSA lowers them as arith.constant operands
// rather than static attributes, so resolve those; nullopt if any is not a
// compile-time constant.
static std::optional<std::pair<SmallVector<int64_t>, SmallVector<int64_t>>>
getConstantPadAmounts(tensor::PadOp padOp) {
    SmallVector<int64_t> low, high;
    for (auto [l, h] : llvm::zip_equal(padOp.getMixedLowPad(), padOp.getMixedHighPad())) {
        std::optional<int64_t> constLow = getConstantIntValue(l);
        std::optional<int64_t> constHigh = getConstantIntValue(h);
        if (!constLow || !constHigh)
            return std::nullopt;
        low.push_back(*constLow);
        high.push_back(*constHigh);
    }
    return std::make_pair(std::move(low), std::move(high));
}

// True when the unique conv/pool consumer can fold this pad as HW pad.
static bool isPadHwLegalForUniqueConsumer(tensor::PadOp padOp) {
    auto pads = getConstantPadAmounts(padOp);
    if (!pads)
        return false;
    auto &[low, high] = *pads;

    // A 1D conv/pool lifted to 2D has a unit-dim expand between the pad and the
    // consumer. Move each pad amount onto the expanded dim that carries it.
    Value padded = padOp.getResult();
    if (padded.hasOneUse()) {
        auto expandOp = dyn_cast<tensor::ExpandShapeOp>(*padded.getUsers().begin());
        if (expandOp && isUnitDimReshape(expandOp)) {
            RankedTensorType expandedTy = expandOp.getResultType();
            SmallVector<int64_t> expandedLow(expandedTy.getRank(), 0);
            SmallVector<int64_t> expandedHigh(expandedTy.getRank(), 0);
            for (auto [srcDim, group] : llvm::enumerate(expandOp.getReassociationIndices())) {
                int64_t dstDim = group.front();
                for (int64_t d : group) {
                    if (expandedTy.getDimSize(d) != 1)
                        dstDim = d;
                }
                expandedLow[dstDim] = low[srcDim];
                expandedHigh[dstDim] = high[srcDim];
            }
            low = std::move(expandedLow);
            high = std::move(expandedHigh);
            padded = expandOp.getResult();
        }
    }

    Operation *user = uniqueComputeUser(padded);
    auto linalgOp = user ? dyn_cast<linalg::LinalgOp>(user) : nullptr;
    if (!linalgOp || linalgOp.getNumDpsInputs() < 2 || low.size() != 4)
        return false;

    bool nchw =
        isa<linalg::Conv2DNchwFchwOp, linalg::DepthwiseConv2DNchwChwOp, linalg::Conv2DNchwFchwQOp,
            linalg::Conv2DNgchwGfchwQOp, linalg::PoolingNchwMaxOp, linalg::PoolingNchwSumOp>(user);
    bool nhwc =
        isa<linalg::Conv2DNhwcHwcfOp, linalg::DepthwiseConv2DNhwcHwcOp, linalg::PoolingNhwcMaxOp,
            linalg::PoolingNhwcSumOp>(user);
    if (!nchw && !nhwc)
        return false;

    int hDim = nchw ? 2 : 1;
    int wDim = nchw ? 3 : 2;
    SmallVector<int64_t, 4> lrtb = {low[wDim], high[wDim], low[hDim], high[hDim]};

    auto kernelTy = dyn_cast<ShapedType>(linalgOp.getDpsInputs()[1].getType());
    if (!kernelTy || !kernelTy.hasStaticShape() || kernelTy.getRank() < 2)
        return false;
    int64_t kH, kW;
    if (nchw || kernelTy.getRank() == 2) {
        kH = kernelTy.getShape()[kernelTy.getRank() - 2];
        kW = kernelTy.getShape()[kernelTy.getRank() - 1];
    }
    else {
        kH = kernelTy.getShape()[0];
        kW = kernelTy.getShape()[1];
    }

    int64_t strideH = 1, strideW = 1;
    if (auto strides = user->getAttrOfType<DenseIntElementsAttr>("strides")) {
        SmallVector<int64_t> st(
            strides.getValues<int64_t>().begin(), strides.getValues<int64_t>().end()
        );
        if (!st.empty()) {
            strideH = st[0];
            strideW = st.size() > 1 ? st[1] : st[0];
        }
    }
    return isHwLegalConvPad(lrtb, kH, kW, strideH, strideW);
}

// True when the unique conv/pool consumer of this pad produces a larger H or W
// than the unpadded input (k=2 with pad 1 on each side). foldBackwardPadding
// never folds such a pad, so inside a tiled group it would be rebuilt per tile.
static bool padGrowsConsumerOutput(tensor::PadOp padOp) {
    // A 1D conv/pool lifted to 2D has a unit-dim expand between the pad and the
    // consumer. Compare in the expanded shape, as isPadHwLegalForUniqueConsumer
    // does for the pad amounts.
    Value padded = padOp.getResult();
    SmallVector<int64_t> srcShape(padOp.getSourceType().getShape());
    if (padded.hasOneUse()) {
        auto expandOp = dyn_cast<tensor::ExpandShapeOp>(*padded.getUsers().begin());
        if (expandOp && isUnitDimReshape(expandOp)) {
            RankedTensorType expandedTy = expandOp.getResultType();
            SmallVector<int64_t> expandedSrc(expandedTy.getRank(), 1);
            for (auto [srcDim, group] : llvm::enumerate(expandOp.getReassociationIndices())) {
                for (int64_t d : group) {
                    if (expandedTy.getDimSize(d) != 1)
                        expandedSrc[d] = srcShape[srcDim];
                }
            }
            srcShape = std::move(expandedSrc);
            padded = expandOp.getResult();
        }
    }

    Operation *user = uniqueComputeUser(padded);
    auto linalgOp = dyn_cast_if_present<linalg::LinalgOp>(user);
    if (!linalgOp || linalgOp->getNumResults() != 1)
        return false;
    auto outTy = dyn_cast<RankedTensorType>(linalgOp->getResult(0).getType());
    if (!outTy || srcShape.size() != 4 || outTy.getRank() != 4)
        return false;
    bool nchw =
        isa<linalg::Conv2DNchwFchwOp, linalg::DepthwiseConv2DNchwChwOp, linalg::Conv2DNchwFchwQOp,
            linalg::Conv2DNgchwGfchwQOp, linalg::PoolingNchwMaxOp, linalg::PoolingNchwSumOp>(user);
    bool nhwc =
        isa<linalg::Conv2DNhwcHwcfOp, linalg::DepthwiseConv2DNhwcHwcOp, linalg::PoolingNhwcMaxOp,
            linalg::PoolingNhwcSumOp>(user);
    if (!nchw && !nhwc)
        return false;
    int hDim = nchw ? 2 : 1;
    int wDim = nchw ? 3 : 2;
    return outTy.getDimSize(hDim) > srcShape[hDim] || outTy.getDimSize(wDim) > srcShape[wDim];
}

// True when this pad must stay out of the fuse group: leftover SAME extra
// pad that HW cannot fold (1x1 [0,1]). Symmetric pad, including 7x7 SAME
// pad=3, stays in the group. Asymmetric pad that a unique conv/pool
// consumer can fold (3x3 top-left SAME) is also kept. Space-to-depth pad
// stays out because peelPadAndReshapeSource only walks unit-dim reshapes.
static bool shouldSkipPadMark(tensor::PadOp padOp) {
    auto pads = getConstantPadAmounts(padOp);
    if (!pads)
        return true;
    if (padGrowsConsumerOutput(padOp))
        return true;
    for (auto [l, h] : llvm::zip_equal(pads->first, pads->second)) {
        if (l != h)
            return !isPadHwLegalForUniqueConsumer(padOp);
    }
    return false;
}

// True if every user of `val` carries `fuseGroupAttr`. Called after the group
// walk, so a fill or bias broadcast shared by several ops of one group (conv
// init and bias-add init) counts as local to that group.
static bool usedOnlyInGroup(Value val, IntegerAttr fuseGroupAttr) {
    return llvm::all_of(val.getUsers(), [&](Operation *user) {
        ArrayAttr attr = user->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
        return attr && llvm::is_contained(attr, fuseGroupAttr);
    });
}

// True for a fill of a constant into an empty tensor. It has no operand that
// can break dominance, so every group that reads it can clone it per tile.
static bool isConstantFill(Value val) {
    auto fill = val.getDefiningOp<linalg::FillOp>();
    return fill && fill.getOutputs()[0].getDefiningOp<tensor::EmptyOp>() &&
           llvm::all_of(fill.getInputs(), [](Value in) { return matchPattern(in, m_Constant()); });
}

// Mark a constant-like producer (fill, bias broadcast, or weight dequant)
// used only inside this fuse group so tile-and-fuse clones it per tile.
// Producers shared with other groups stay unmarked to avoid dominance breaks.
// A constant fill is the exception: CSE shares one zero init between ops of
// the same shape, and left unmarked, each tile reads that init from memory.
static void markGroupLocalConstantOperands(
    Operation *op, IntegerAttr fuseGroupAttr, bool &anyChanged, Operation *&notifyOp
) {
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (!linalgOp)
        return;
    auto groupLocal = [&](Value val) {
        return val.hasOneUse() || usedOnlyInGroup(val, fuseGroupAttr) || isConstantFill(val);
    };
    auto markIfGroupLocal = [&](Value val) {
        // Binding-loaded DQL weights are expand/collapse of a dequant generic,
        // not constant-like. Peel that reshape prefix only when it leads to a
        // unique dequant; a reshape onto an activation is space-to-depth and
        // must stay unmarked.
        SmallVector<Operation *> reshapePrefix;
        while (val && groupLocal(val)) {
            Operation *prod = val.getDefiningOp();
            if (!prod || isConstantLikeProducer(val) || isUniqueWeightDequant(prod))
                break;
            if (!isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp, linalg::TransposeOp>(prod))
                break;
            reshapePrefix.push_back(prod);
            val = prod->getOperand(0);
        }
        bool markPrefix =
            isConstantLikeProducer(val) ||
            (val && val.getDefiningOp() && isUniqueWeightDequant(val.getDefiningOp()));
        if (markPrefix) {
            for (Operation *prod : reshapePrefix) {
                if (markOpFuseGroupSilent(prod, fuseGroupAttr)) {
                    anyChanged = true;
                    if (!notifyOp)
                        notifyOp = prod;
                }
            }
        }
        else {
            return;
        }

        // Walk a group-local reshape/dequant chain so the compute producer
        // (not only the last expand) joins the fuse group.
        while (val && groupLocal(val) &&
               (isConstantLikeProducer(val) ||
                (val.getDefiningOp() && isUniqueWeightDequant(val.getDefiningOp())))) {
            Operation *prod = val.getDefiningOp();
            if (!prod)
                break;
            if (markOpFuseGroupSilent(prod, fuseGroupAttr)) {
                anyChanged = true;
                if (!notifyOp)
                    notifyOp = prod;
            }
            if (auto linalgOp = dyn_cast<linalg::LinalgOp>(prod)) {
                if (linalgOp.getNumDpsInputs() == 0)
                    break;
                Value next;
                for (Value in : linalgOp.getDpsInputs()) {
                    if (!isConstantLikeProducer(in)) {
                        next = in;
                        break;
                    }
                }
                val = next ? next : linalgOp.getDpsInputs()[0];
            }
            else if (prod->getNumOperands()) {
                val = prod->getOperand(0);
            }
            else {
                break;
            }
        }
    };
    for (Value init : linalgOp.getDpsInits())
        markIfGroupLocal(init);
    for (Value input : linalgOp.getDpsInputs())
        markIfGroupLocal(input);
}

bool markFuseGroupBackward(
    const Value &output, const llvm::SmallVector<Value> &inputs, PatternRewriter &rewriter,
    const IntegerAttr &fuseGroupAttr
) {
    std::deque<Value> stack = {output};
    bool anyChanged = false;
    // The marks below are silent (see markOpFuseGroupSilent), so tell the
    // rewriter once, on the first op this walk marks; otherwise greedy would see
    // a successful pattern that changed nothing and loop. Only TilingInterface
    // ops are marked. That includes tensor.expand_shape and tensor.collapse_shape,
    // which get a TilingInterface model from the torq plugin
    // (TensorTilingInterfaceImpl.cpp).
    Operation *notifyOp = nullptr;
    // Ops marked by this walk. Their constant-like operands are marked once
    // the whole group is known so producers shared inside the group qualify.
    SmallVector<Operation *> markedOps;

    while (!stack.empty()) {
        Value value = stack.front();
        stack.pop_front();

        if (llvm::find(inputs, value) != inputs.end()) {
            continue;
        }

        // Constant-like pipelines are not walked; group-local ones are marked
        // from their consumers via markGroupLocalConstantOperands below.
        if (isConstantLikeProducer(value)) {
            continue;
        }

        Operation *defOp = value.getDefiningOp();
        if (!defOp) {
            continue;
        }

        // Size-changing extract_slice is a fusion boundary even though it
        // implements TilingInterface (same rule as shouldInclude). Volume-
        // preserving slices are walked through without marking.
        if (auto extractOp = dyn_cast<tensor::ExtractSliceOp>(defOp)) {
            if (isVolumePreservingExtractSlice(extractOp)) {
                for (Value operand : defOp->getOperands())
                    stack.push_back(operand);
            }
            continue;
        }

        // Skip leftover SAME extra pad that HW cannot fold (1x1 [0,1]). Still
        // walk the source so the NCHW transpose can join the conv group.
        // Symmetric pad (QDQ pool, 3x3/7x7 SAME) and HW-legal asymmetric
        // 3x3 SAME stay in the group so conversion folds them.
        if (auto padOp = dyn_cast<tensor::PadOp>(defOp)) {
            if (shouldSkipPadMark(padOp)) {
                stack.push_back(padOp.getSource());
                continue;
            }
        }

        // Shape / metadata ops are not fuse-group roots, but fusion plans often
        // rebind the mark origin to them. Keep walking producers so we still reach
        // the linalg compute ops that patterns check with isMarkedFuseGroup.
        if (!isa<TilingInterface>(defOp)) {
            if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(defOp)) {
                for (Value operand : defOp->getOperands())
                    stack.push_back(operand);
            }
            continue;
        }

        // Ops with a residual / side-branch DPS input (cannot reach the pattern
        // stop values) must not join the fuse group: tile-and-fuse would pull them
        // into the tiled loop while the side input stays outside, breaking dominance.
        // Still walk the main-path inputs so we reach the matched compute op.
        bool skipMark = false;
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(defOp)) {
            if (!inputs.empty()) {
                for (Value input : linalgOp.getDpsInputs()) {
                    if (isConstantLikeProducer(input))
                        continue;
                    llvm::SmallDenseSet<Value> visited;
                    if (!canReachStop(input, inputs, visited)) {
                        skipMark = true;
                        break;
                    }
                }
            }
        }

        if (!skipMark) {
            // Silent marks on the chain; one rewriter notify below.
            if (!markOpFuseGroupSilent(defOp, fuseGroupAttr)) {
                // Already has this fuse-group id: producers were walked on first visit.
                continue;
            }
            anyChanged = true;
            if (!notifyOp)
                notifyOp = defOp;
            markedOps.push_back(defOp);
        }

        // Follow compute inputs only. Constant-like producers are marked
        // after the walk and are not walked further.
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(defOp)) {
            for (Value input : linalgOp.getDpsInputs()) {
                if (llvm::is_contained(inputs, input))
                    continue;
                if (isConstantLikeProducer(input))
                    continue;
                if (!inputs.empty()) {
                    llvm::SmallDenseSet<Value> visited;
                    if (!canReachStop(input, inputs, visited))
                        continue;
                }
                stack.push_back(input);
            }
        }
        else {
            for (Value operand : defOp->getOperands())
                stack.push_back(operand);
        }
    }

    for (Operation *op : markedOps)
        markGroupLocalConstantOperands(op, fuseGroupAttr, anyChanged, notifyOp);

    // Single worklist notification so the rewrite counts as a real change without
    // cascading requeues from every marked producer.
    if (notifyOp)
        rewriter.modifyOpInPlace(notifyOp, []() {});
    return anyChanged;
}

void removeFuseGroupMarkingBackwards(Operation *outputOp, int64_t fuseGroup) {
    MLIRContext *context = outputOp->getContext();
    IntegerAttr fuseGroupAttr = IntegerAttr::get(IntegerType::get(context, 64), fuseGroup);

    std::deque<Operation *> stack = {outputOp};
    while (!stack.empty()) {
        Operation *op = stack.front();
        stack.pop_front();

        ArrayAttr oldAttr = op->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
        if (!oldAttr)
            continue;

        if (!llvm::is_contained(oldAttr, fuseGroupAttr))
            continue;

        SmallVector<Attribute> newAttr;
        for (Attribute attr : oldAttr) {
            if (attr != fuseGroupAttr)
                newAttr.push_back(attr);
        }

        if (newAttr.empty()) {
            op->removeAttr(TORQ_FUSE_GROUP);
        }
        else {
            op->setAttr(TORQ_FUSE_GROUP, ArrayAttr::get(context, newAttr));
        }

        for (Value operand : op->getOperands()) {
            if (Operation *srcOp = operand.getDefiningOp())
                stack.push_back(srcOp);
        }
    }
}

bool isFuseGroupPrincipalOp(Operation *op, IntegerAttr fuseGroupAttr) {
    auto fuseGroupIdAttr = op->getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID);
    return fuseGroupIdAttr && fuseGroupIdAttr == fuseGroupAttr;
}

IntegerAttr isFuseGroupPrincipalOp(Operation *op) {
    ArrayAttr fuseGroupAttr = op->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);

    if (!fuseGroupAttr)
        return nullptr;

    for (IntegerAttr intAttr : fuseGroupAttr.getAsRange<IntegerAttr>()) {
        if (isFuseGroupPrincipalOp(op, intAttr))
            return intAttr;
    }

    return nullptr;
}

Operation *getFuseGroupPrincipalOpBackward(Operation *outputOp) {
    ArrayAttr fuseGroupArrAttr = outputOp->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
    assert(fuseGroupArrAttr && "outputOp is not part of a fuse-group");

    // A producer shared by several sibling fuse groups (for instance the dequant
    // chain feeding two opposite difference ops in a detection head) legitimately
    // carries one id per group, appended by nextFuseGroupAttr. It is the principal
    // of none of them, so there is no single canonical principal; walk back from
    // the first id. Every caller only uses the result to identify the group root
    // (conv, pooling, matmul) for tiling and memory checks, and the shared producer
    // is never itself such a root, so the first group's root is a stable
    // representative.
    IntegerAttr fuseGroupAttr = *fuseGroupArrAttr.getAsRange<IntegerAttr>().begin();

    std::deque<Operation *> stack = {outputOp};
    while (!stack.empty()) {
        Operation *op = stack.front();
        stack.pop_front();

        if (isFuseGroupPrincipalOp(op, fuseGroupAttr)) {
            return op;
        }

        for (auto operand : op->getOperands()) {
            // Operands can be block arguments (a function argument, or the
            // iter args of a surrounding tile loop when the walked op is a
            // fused clone); the walk simply does not continue through them.
            auto srcOp = operand.getDefiningOp();
            if (!srcOp)
                continue;

            if (auto attr = srcOp->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
                attr && llvm::is_contained(attr, fuseGroupAttr)) {
                stack.push_back(srcOp);
            }
        }
    }

    if (Operation *parent = outputOp->getParentOp()) {
        Operation *found = nullptr;
        parent->walk([&](Operation *candidate) {
            if (isFuseGroupPrincipalOp(candidate, fuseGroupAttr)) {
                found = candidate;
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        return found;
    }

    return nullptr;
}

bool isMarkedFuseGroup(Operation *op) {
    // We don't check if the array attribute is not empty, because we always add
    // something to it when we created it.
    return op->hasAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
}

bool checkShareFuseGroup(Operation *op1, Operation *op2) {
    ArrayAttr fuseGroupAttr1 = op1->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
    ArrayAttr fuseGroupAttr2 = op2->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);

    if (!fuseGroupAttr1 || !fuseGroupAttr2)
        return false;

    for (auto attr1 : fuseGroupAttr1) {
        if (llvm::is_contained(fuseGroupAttr2, attr1)) {
            return true;
        }
    }

    return false;
}

Value matchPerChannelFloatBias(Value value, ArrayRef<int64_t> outShape) {
    auto isVector = [&](Value candidate) {
        auto type = dyn_cast<RankedTensorType>(candidate.getType());
        return type && type.getRank() >= 1 && type.getShape().back() == outShape.back() &&
               type.getNumElements() == outShape.back() && isa<FloatType>(type.getElementType());
    };
    if (isVector(value))
        return value;
    if (auto expandOp = value.getDefiningOp<tensor::ExpandShapeOp>())
        return isVector(expandOp.getSrc()) ? expandOp.getSrc() : nullptr;

    auto bcastOp = value.getDefiningOp<linalg::GenericOp>();
    if (!bcastOp || !value.hasOneUse() || bcastOp.getNumDpsInputs() != 1 ||
        bcastOp.getNumDpsInits() != 1 || !bcastOp.getRegion().hasOneBlock())
        return nullptr;
    auto yield = dyn_cast<linalg::YieldOp>(bcastOp.getBody()->getTerminator());
    if (!yield || yield.getNumOperands() != 1)
        return nullptr;
    auto arg = dyn_cast<BlockArgument>(yield.getOperand(0));
    if (!arg || arg.getOwner() != bcastOp.getBody() || arg.getArgNumber() != 0)
        return nullptr;
    Value source = bcastOp.getInputs()[0];
    return isVector(source) ? source : nullptr;
}

std::optional<int64_t> isFuseGroupOutput(Operation *op) {
    auto fuseGroupAttr = op->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
    if (!fuseGroupAttr) {
        return std::nullopt;
    }

    for (auto attr : fuseGroupAttr) {
        auto intAttr = cast<IntegerAttr>(attr);

        bool foundUser = false;
        for (auto user : op->getUsers()) {
            if (auto userFuseGroupAttr = user->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
                userFuseGroupAttr && llvm::is_contained(userFuseGroupAttr, intAttr)) {
                foundUser = true;
                break;
            }
        }

        if (foundUser) {
            continue;
        }

        return getConstantIntValue(intAttr);
    }

    return std::nullopt;
}

Operation *getFuseGroupOutputOp(Operation *op, IntegerAttr fuseGroupAttr) {
    Operation *currentOp = op;
    bool inGroup = true;
    while (inGroup) {
        inGroup = false;
        for (auto user : currentOp->getUsers()) {
            auto userFuseGroupAttr = user->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP);
            if (!userFuseGroupAttr)
                continue;

            if (llvm::is_contained(userFuseGroupAttr, fuseGroupAttr)) {
                inGroup = true;
                currentOp = user;
                break;
            }
        }
    }
    return currentOp;
}

// Extract and return the tosa multiplier and shift values from a tosa::ApplyScaleOp
MultiplierShiftInfo getMultiplierAndShift(
    linalg::GenericOp genericOp, tosa::ApplyScaleOp applyScaleOp, int scaleValuesCount, bool quiet
) {
    // Report a match failure: emit an error, or (quiet) just note it under --debug for a caller
    // that has a fallback path.
    auto report = [&](Twine msg) -> MultiplierShiftInfo {
        if (quiet) {
            LLVM_DEBUG({ llvm::dbgs() << "getMultiplierAndShift: " << msg << "\n"; });
        }
        else {
            genericOp.emitError() << msg;
        }
        return {};
    };

    auto tosaMultiplier = applyScaleOp.getMultiplier();
    auto tosaShift = applyScaleOp.getShift();

    auto tosaMultiplierArg = dyn_cast<BlockArgument>(tosaMultiplier);
    auto tosaShiftArg = dyn_cast<BlockArgument>(tosaShift);

    Value tosaMultiplierValue =
        tosaMultiplierArg ? genericOp.getMatchingOpOperand(tosaMultiplierArg)->get() : nullptr;
    Value tosaShiftValue =
        tosaShiftArg ? genericOp.getMatchingOpOperand(tosaShiftArg)->get() : nullptr;

    auto tosaMultiplierType =
        tosaMultiplierValue ? cast<RankedTensorType>(tosaMultiplierValue.getType()) : nullptr;
    auto tosaShiftType =
        tosaShiftValue ? cast<RankedTensorType>(tosaShiftValue.getType()) : nullptr;

    if (tosaMultiplierType && tosaShiftType &&
        tosaMultiplierType.getShape() != tosaShiftType.getShape()) {
        return report("matching error multiplier and shift have different shapes!\n");
    }

    std::vector<int32_t> multiplier;
    if (tosaMultiplierValue) {
        auto mulConstV = computeArithConst(tosaMultiplierValue, true, {});
        if (failed(mulConstV)) {
            return report("multiplier must be a constant");
        }

        multiplier = attrValuesAsVec<int32_t>(*mulConstV);
        if (multiplier.size() != scaleValuesCount) {
            return report(
                "multiplier unexpected size:" + std::to_string(multiplier.size()) +
                " expected:" + std::to_string(scaleValuesCount) + "\n"
            );
        }
    }
    else {
        std::optional<int64_t> scalarMultiplier = getConstIntValue(tosaMultiplier);
        if (!scalarMultiplier.has_value()) {
            return report("matching error multiplier must be a scalar constant!\n");
        }
        multiplier = std::vector<int32_t>(scaleValuesCount, scalarMultiplier.value());
    }

    std::vector<int8_t> shift;
    if (tosaShiftValue) {
        auto shiftConstV = computeArithConst(tosaShiftValue, true, {});
        if (failed(shiftConstV)) {
            return report("shift must be a constant");
        }

        shift = attrValuesAsVec<int8_t>(*shiftConstV);
        if (shift.size() != scaleValuesCount) {
            return report("shift vect has unexpected size: " + std::to_string(shift.size()));
        }
    }
    else {
        std::optional<int64_t> scalarShift = getConstIntValue(tosaShift);
        if (!scalarShift.has_value()) {
            return report("matching error shift must be a scalar constant!\n");
        }
        shift = std::vector<int8_t>(scaleValuesCount, scalarShift.value());
    }
    return {std::move(multiplier), std::move(shift)};
}

// Input scaling is normally expressed as a linalg generic with 1 input and the following body:
// ^bb0(%in: i8, %out: i32):
//   %10 = arith.extsi %in : i8 to i32
//   %11 = arith.subi %10, %c-2_i32 : i32
//   %12 = tosa.apply_scale %11, %c107_i32, %c10_i8 {double_round = false} : (i32, i32, i8) -> i32
//   linalg.yield %12 : i32
// Sometimes followed by another linalg generic with the following body:
// ^bb0(%in: i32, %out: i32):
//   %10 = tosa.apply_scale %in, %c151_i32, %c32_i8 {double_round = true} : (i32, i32, i8) -> i32
//   linalg.yield %10 : i32
// It also support an alternative pattern used for input rescaling from i16:
// A sequence of linalg.generic ops where:
//   1. %in is first extended from i16 to i32,
//   2. shifted left by a constant,
//   3. and finally scaled via tosa.apply_scale.
//
// Example pattern:
// ^bb0(%in: i16, %out: i32):                     // linalg.generic (extsi)
//   %0 = arith.extsi %in : i16 to i32
//   linalg.yield %0 : i32
// ^bb0(%in: i32, %out: i32):                     // linalg.generic (shli)
//   %1 = arith.shli %in, %c15_i32 : i32
//   linalg.yield %1 : i32
// ^bb0(%in: i32, %out: i32):                     // linalg.generic (apply_scale)
//   %2 = tosa.apply_scale %in, %cM_i32, %cS_i8 {double_round = true} : (i32, i32, i8) -> i32
//   linalg.yield %2 : i32
bool foldBackwardShapeCast(Value &value) {
    if (!value.hasOneUse()) {
        return false;
    }
    if (auto expandOp = value.getDefiningOp<tensor::ExpandShapeOp>()) {
        value = expandOp.getSrc();
        return true;
    }
    if (auto collapseOp = value.getDefiningOp<tensor::CollapseShapeOp>()) {
        value = collapseOp.getSrc();
        return true;
    }
    return false;
}

bool foldBackwardYieldOnlyGeneric(Value &value) {
    if (!value.hasOneUse()) {
        return false;
    }
    auto genericOp = value.getDefiningOp<linalg::GenericOp>();
    if (!genericOp || genericOp.getInputs().size() != 1 || genericOp.getNumReductionLoops() > 0) {
        return false;
    }
    auto &region = genericOp.getRegion();
    if (!region.hasOneBlock()) {
        return false;
    }
    auto &body = region.front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(body.getTerminator());
    if (!yieldOp || yieldOp.getValues().size() != 1) {
        return false;
    }
    // Body must be just `yield %in`: no payload computation, so the generic is a pure
    // shape/broadcast copy of its single input.
    if (yieldOp.getValues()[0] != body.getArgument(0)) {
        return false;
    }
    // Only fold through identity or broadcast ops. Block ops with computed indexing
    // expressions (e.g. `d2 floordiv 2` for resize).
    if (!linalg::isaBroadcastOpInterface(genericOp)) {
        // Not a broadcast, so all maps must be identity.
        for (auto map : genericOp.getIndexingMapsArray()) {
            if (!map.isIdentity()) {
                return false;
            }
        }
    }
    value = genericOp.getInputs()[0];
    return true;
}

bool foldBackwardRescale(Value &value, ScaleInfo &scaleInfo) {
    linalg::GenericOp rescaleOp = value.getDefiningOp<linalg::GenericOp>();
    if (!rescaleOp || rescaleOp.getInputs().size() != 1) {
        return false;
    }
    if (rescaleOp.getNumReductionLoops() > 0) {
        // This is not an element-wise operation
        return false;
    }
    auto yieldOp = dyn_cast<linalg::YieldOp>(rescaleOp.getBody()->getTerminator());
    if (!yieldOp || yieldOp.getValues().size() != 1) {
        rescaleOp.emitError() << "matching error yieldOp is not a 1-valued yield!\n";
        return {};
    }

    auto applyScaleOp = yieldOp.getValues()[0].getDefiningOp<tosa::ApplyScaleOp>();
    if (!applyScaleOp) {
        LLVM_DEBUG({ llvm::dbgs() << "yield not an ApplyScale\n"; });
        return {};
    }

    // TODO: check double round?

    int zp = 0;
    Value in = applyScaleOp.getValue();
    if (auto ext = in.getDefiningOp<arith::ExtSIOp>()) {
        // direct extsi→apply_scale
        in = ext.getIn();
    }

    if (auto subOp = in.getDefiningOp<arith::SubIOp>()) {
        in = subOp.getLhs();
        if (auto ext = in.getDefiningOp<arith::ExtSIOp>()) {
            in = ext.getIn();
        }
        auto maybeZeroPoint = getConstIntValue(subOp.getRhs());
        if (!maybeZeroPoint) {
            LLVM_DEBUG({ llvm::dbgs() << "addOp.getRhs() is not a constant\n"; });
            return {};
        }
        zp = *maybeZeroPoint;
    }

    if (!isa<BlockArgument>(in)) {
        LLVM_DEBUG({ llvm::dbgs() << "applyScaleOp in is not a BlockArgument\n"; });
        return {};
    }

    Value input = rescaleOp.getInputs()[0];

    int64_t shiftAmount = 0;
    if (auto shiftGen = dyn_cast_or_null<linalg::GenericOp>(input.getDefiningOp())) {
        Operation *maybeBinary = getElementwiseBinaryOp(shiftGen, /*allowConstants*/ true);
        auto shliOp = dyn_cast_or_null<arith::ShLIOp>(maybeBinary);
        if (shliOp) {
            // The shift constant may be an arith.constant directly, or it may
            // be a BlockArgument of the enclosing linalg.generic (when the
            // constant tensor is passed as an input operand).  Resolve through
            // the block argument mapping so we can extract the value.
            Value shiftVal = shliOp.getRhs();
            if (auto blockArg = dyn_cast<BlockArgument>(shiftVal)) {
                shiftVal = shiftGen.getDpsInputOperand(blockArg.getArgNumber())->get();
            }
            // The constant may have been broadcast to the shape of the op.
            shiftVal = lookThroughBroadcastCopies(shiftVal);
            // Try scalar constant first, then dense splat tensor constant
            // (e.g. arith.constant dense<15> : tensor<1x1x1x1xi32>).
            std::optional<int64_t> maybeC = getConstIntValue(shiftVal);
            if (!maybeC) {
                if (auto denseAttr = returnDenseElementAttr(shiftVal)) {
                    if (denseAttr.isSplat())
                        maybeC = denseAttr.getSplatValue<APInt>().getSExtValue();
                }
            }
            if (maybeC) {
                shiftAmount = *maybeC;
                input = shiftGen.getInputs()[0];
                // Peel off its input tensor (the output of the extsi gen):
                Value extTensor = shiftGen.getInputs()[0];
                if (auto extGen = dyn_cast_or_null<linalg::GenericOp>(extTensor.getDefiningOp())) {
                    Operation *maybeUnaryExtOp = getElementwiseUnaryOp(extGen);
                    auto extOp = dyn_cast_or_null<arith::ExtSIOp>(maybeUnaryExtOp);
                    if (extOp) {
                        input = extGen.getInputs()[0];
                    }
                }
            }
        }
    }

    // Optional fold: stay quiet on failure (a non-constant table is a normal
    // miss here, and an emitted error would fail the enclosing fit probe).
    auto ms = getMultiplierAndShift(rescaleOp, applyScaleOp, 1, /*quiet=*/true);
    if (!ms) {
        LLVM_DEBUG({ llvm::dbgs() << "applyScaleOp multiplier and shift not found\n"; });
        return {};
    }
    // Apply shiftLeft to modify the effective scale
    int64_t effectiveShift = ms.shift[0] - shiftAmount;
    double scale = computeScaleDouble(ms.multiplier[0], effectiveShift);

    // Update scaling information
    scaleInfo.zp += zp;
    scaleInfo.scale *= scale;

    // Fold the operation(s)
    value = input;
    return true;
}

// ---------------------------------------------------------------------------
// Float clamp matching
//
// A float clamp is one or two chained bound applications over a single data
// input:
//
//   min:  arith.minimumf(data, c)      or      select(cmpf olt/ult a b, a, b)
//   max:  arith.maximumf(data, c)      or      select(cmpf ogt/ugt a b, a, b)
//
// (either operand order). The bound `c` resolves to a float constant through
// traceToConstFloat: an outer constant (or an outer arith.truncf/extf of one)
// captured by the body, or a 0-d / 1-element constant tensor input (or an
// outer width cast of one). The op-count check below requires the body to be
// exactly the clamp itself, so an in-body arith.constant or an in-body width
// cast for a bound is rejected -- canonicalization hoists such constants out
// of the body, so this is only a theoretical concern.
// A one-sided clamp leaves the other bound open at the float range limit.

namespace {

// One bound application: computes min(data, bound) or max(data, bound) with a
// resolvable constant bound. Sets isMin/bound/data on success; increments
// consumedOps by the number of body ops the application uses.
bool matchFloatBoundApplication(
    linalg::GenericOp op, Block &block, Value v, bool &isMin, float &bound, Value &data,
    int &consumedOps
) {
    Operation *def = v.getDefiningOp();
    if (!def || def->getBlock() != &block)
        return false;

    // Exactly one of the two operands resolves to a (non-NaN) float constant;
    // the other is the running data value.
    auto resolve = [&](Value a, Value b) {
        auto ca = traceToConstFloat(op, a, SplatPolicy::SingleElement);
        auto cb = traceToConstFloat(op, b, SplatPolicy::SingleElement);
        if (ca.has_value() == cb.has_value())
            return false;
        if (ca) {
            data = b;
            bound = ca->convertToFloat();
        }
        else {
            data = a;
            bound = cb->convertToFloat();
        }
        return !std::isnan(bound);
    };

    if (auto mnmx = dyn_cast<arith::MinimumFOp>(def)) {
        isMin = true;
        consumedOps += 1;
        return resolve(mnmx.getLhs(), mnmx.getRhs());
    }
    if (auto mnmx = dyn_cast<arith::MaximumFOp>(def)) {
        isMin = false;
        consumedOps += 1;
        return resolve(mnmx.getLhs(), mnmx.getRhs());
    }

    auto sel = dyn_cast<arith::SelectOp>(def);
    if (!sel)
        return false;
    auto cmp = sel.getCondition().getDefiningOp<arith::CmpFOp>();
    if (!cmp || cmp->getBlock() != &block)
        return false;

    Value a = cmp.getLhs(), b = cmp.getRhs();
    // The select's values must be exactly the compare's operands, so the result
    // is min(a, b) or max(a, b) depending on predicate and order.
    if (sel.getTrueValue() != a && sel.getTrueValue() != b)
        return false;
    if (sel.getFalseValue() != a && sel.getFalseValue() != b)
        return false;
    if (sel.getTrueValue() == sel.getFalseValue())
        return false;

    auto pred = cmp.getPredicate();
    bool isLt = pred == arith::CmpFPredicate::OLT || pred == arith::CmpFPredicate::ULT;
    bool isGt = pred == arith::CmpFPredicate::OGT || pred == arith::CmpFPredicate::UGT;
    if (!isLt && !isGt)
        return false;

    consumedOps += 2;
    if (!resolve(a, b))
        return false;
    // select(a LT b, a, b) = min, select(a LT b, b, a) = max;
    // select(a GT b, a, b) = max, select(a GT b, b, a) = min.
    isMin = isLt ? sel.getTrueValue() == a : sel.getTrueValue() == b;
    return true;
}

// A pure f32 -> bf16 width-conversion generic: body exactly
// {arith.truncf %in, linalg.yield}, same shape in and out.
bool isWidthConvertGeneric(linalg::GenericOp op) {
    if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1 || !op.getRegion().hasOneBlock())
        return false;
    if (op.getNumParallelLoops() != op.getNumLoops())
        return false;
    auto inTy = dyn_cast<RankedTensorType>(op.getInputs()[0].getType());
    auto outTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!inTy || !outTy || inTy.getShape() != outTy.getShape() || !inTy.getElementType().isF32() ||
        !outTy.getElementType().isBF16())
        return false;
    auto &block = op.getRegion().front();
    if (block.getOperations().size() != 2)
        return false;
    auto yieldOp = dyn_cast<linalg::YieldOp>(block.getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1)
        return false;
    auto truncf = yieldOp.getOperand(0).getDefiningOp<arith::TruncFOp>();
    if (!truncf)
        return false;
    auto arg = dyn_cast<BlockArgument>(truncf.getIn());
    return arg && arg.getOwner() == &block && arg.getArgNumber() == 0;
}

// A tail add/sub with a scalar constant: body exactly
// {arith.addf|arith.subf (data, const) in either order, linalg.yield}, same
// type in and out, and identity indexing maps on the data input and the
// output. Returns the ACT bias the op applies (the constant, negated for
// sub). `value` must be the data input. `c - data` is rejected: the ACT bias
// cannot flip the sign of the data.
std::optional<float> matchTailScalarConstAdd(linalg::GenericOp op, Value value) {
    if (op.getNumDpsInits() != 1 || op.getNumResults() != 1 || !op.getRegion().hasOneBlock())
        return std::nullopt;
    if (op.getNumDpsInputs() < 1 || op.getNumDpsInputs() > 2)
        return std::nullopt;
    if (op.getNumParallelLoops() != op.getNumLoops())
        return std::nullopt;

    auto inTy = dyn_cast<RankedTensorType>(value.getType());
    auto outTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!inTy || !outTy || inTy != outTy)
        return std::nullopt;

    auto &block = op.getRegion().front();
    if (block.getOperations().size() != 2)
        return std::nullopt;
    auto yieldOp = dyn_cast<linalg::YieldOp>(block.getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1)
        return std::nullopt;
    Operation *yieldDef = yieldOp.getOperand(0).getDefiningOp();
    if (!yieldDef)
        return std::nullopt;
    auto add = dyn_cast<arith::AddFOp>(yieldDef);
    auto sub = dyn_cast<arith::SubFOp>(yieldDef);
    if (!add && !sub)
        return std::nullopt;
    Value x = (add ? add->getOperand(0) : sub->getOperand(0));
    Value y = (add ? add->getOperand(1) : sub->getOperand(1));

    auto dataArg = dyn_cast<BlockArgument>(x);
    bool dataIsX = dataArg && dataArg.getOwner() == &block &&
                   dataArg.getArgNumber() < op.getNumDpsInputs() &&
                   op.getInputs()[dataArg.getArgNumber()] == value;
    unsigned dataArgNo = dataIsX ? dataArg.getArgNumber() : 0;
    if (!dataIsX) {
        auto argY = dyn_cast<BlockArgument>(y);
        dataIsX = false;
        if (!(argY && argY.getOwner() == &block && argY.getArgNumber() < op.getNumDpsInputs() &&
              op.getInputs()[argY.getArgNumber()] == value))
            return std::nullopt;
        dataArgNo = argY.getArgNumber();
    }
    // The fold replaces the op with a plain elementwise ACT bias, so the data
    // input and the output must be identity-mapped: a permuted map on a square
    // tensor, e.g. (d0, d1) -> (d1, d0), would be silently dropped.
    if (!op.getIndexingMapsArray()[dataArgNo].isIdentity() ||
        !op.getIndexingMapsArray()[op.getNumDpsInputs()].isIdentity())
        return std::nullopt;
    Value constOperand = dataIsX ? y : x;
    auto cf = traceToConstFloat(op, constOperand, SplatPolicy::SingleElement);
    if (!cf || std::isnan(cf->convertToFloat()))
        return std::nullopt;
    float bias = cf->convertToFloat();
    if (sub) {
        if (!dataIsX)
            return std::nullopt; // const - data: sign flip, not an ACT bias
        bias = -bias;
    }
    return bias;
}

} // namespace

// If the single user of `value` is a pure f32 -> bf16 width-conversion generic,
// advance `value` to its result (the conversion is fused into the consumer's ACT).
static void foldForwardTruncFOp(Value &value) {
    if (auto genericOp = getSingleUser<linalg::GenericOp>(value)) {
        if (isWidthConvertGeneric(genericOp))
            value = genericOp.getResult(0);
    }
}

std::optional<FloatClampRange> matchFloatClampRange(linalg::GenericOp op) {
    if (!op)
        return std::nullopt;
    if (op.getNumDpsInits() != 1 || op.getNumResults() != 1 || !op.getRegion().hasOneBlock())
        return std::nullopt;
    if (op.getNumParallelLoops() != op.getNumLoops())
        return std::nullopt;
    if (op.getNumDpsInputs() < 1 || op.getNumDpsInputs() > 3)
        return std::nullopt;

    auto resultTy = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!resultTy)
        return std::nullopt;
    Type resultElem = resultTy.getElementType();
    if (!resultElem.isF32() && !resultElem.isBF16())
        return std::nullopt;

    Block &block = op.getRegion().front();
    auto yieldOp = dyn_cast<linalg::YieldOp>(block.getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1)
        return std::nullopt;

    int consumedOps = 1; // the yield
    Value v = yieldOp.getOperand(0);

    // Optional trailing width conversion of the clamped value into the result
    // element type (the f32-clamp -> bf16-result form).
    bool convertsWidth = false;
    if (Operation *vDef = v.getDefiningOp()) {
        if (auto conv = dyn_cast<arith::TruncFOp>(vDef)) {
            v = conv.getIn();
            convertsWidth = true;
            consumedOps++;
        }
        else if (auto conv = dyn_cast<arith::ExtFOp>(vDef)) {
            v = conv.getIn();
            convertsWidth = true;
            consumedOps++;
        }
    }

    float lo = std::numeric_limits<float>::lowest();
    float hi = std::numeric_limits<float>::max();
    int applications = 0;

    // Walk the bound applications backward from the yield. The first one met
    // is the outer (its data is the inner application's result); only the
    // final `v` after the loop is the data input's block argument.
    while (true) {
        bool isMin;
        float bound;
        Value data;
        if (!matchFloatBoundApplication(op, block, v, isMin, bound, data, consumedOps))
            break;
        applications++;
        if (applications > 2)
            return std::nullopt;
        if (isMin)
            hi = std::min(hi, bound);
        else
            lo = std::max(lo, bound);
        v = data;
    }

    if (applications < 1)
        return std::nullopt;
    if (lo > hi)
        return std::nullopt;

    // The innermost data must be a block argument (the data input).
    auto dataArg = dyn_cast<BlockArgument>(v);
    if (!dataArg || dataArg.getOwner() != &block || dataArg.getArgNumber() >= op.getNumDpsInputs())
        return std::nullopt;
    unsigned dataInputIdx = dataArg.getArgNumber();

    // The body must be exactly the clamp (nothing else computes into it).
    if (static_cast<int>(block.getOperations().size()) != consumedOps)
        return std::nullopt;

    // The data input is elementwise with the result: identity map, same shape,
    // and (without a trailing conversion) the same element type.
    auto dataTy = dyn_cast<RankedTensorType>(op.getInputs()[dataInputIdx].getType());
    if (!dataTy || dataTy.getShape() != resultTy.getShape())
        return std::nullopt;
    if (!op.getIndexingMapsArray()[dataInputIdx].isIdentity() ||
        !op.getIndexingMapsArray()[op.getNumDpsInputs()].isIdentity())
        return std::nullopt;
    if (!convertsWidth && dataTy.getElementType() != resultElem)
        return std::nullopt;
    if (convertsWidth && dataTy.getElementType() == resultElem)
        return std::nullopt;

    return FloatClampRange{lo, hi, dataInputIdx, convertsWidth};
}

// Forward float ACT tail: from the producer's result, walk the single-user
// elementwise tail in ACT order (the ACT computes clamp(data * weight + bias,
// lo, hi)):
//   [f32->bf16 width conversion] [scalar const add/sub -> sci.floatBias]
//   [one- or two-sided clamp(s) -> sci.min/max f32 bit patterns]
// advancing `value` to the tail end and recording the consumed ops in
// sci.floatTailOps for the consumer to replace/erase.
static ScaleClampInfo foldForwardFloatTruncClamp(Value &value) {
    ScaleClampInfo sci;
    auto valueType = dyn_cast<ShapedType>(value.getType());
    if (!valueType) {
        LLVM_DEBUG({ llvm::errs() << "matching error value is not a ShapedType!\n"; });
        return {};
    }

    if (!llvm::isa<FloatType>(valueType.getElementType())) {
        return {};
    }

    // For floating point tensors the scale operation is not mandatory so we
    // initialize with the open clip range (full float range).
    float max = std::numeric_limits<float>::max();
    sci.max = reinterpret_cast<int32_t &>(max);
    float min = std::numeric_limits<float>::lowest();
    sci.min = reinterpret_cast<int32_t &>(min);

    // Step 1: a pure f32 -> bf16 width conversion generic.
    if (auto g = getSingleUser<linalg::GenericOp>(value)) {
        if (isWidthConvertGeneric(g)) {
            value = g.getResult(0);
            sci.floatTailOps.push_back(g.getOperation());
        }
    }

    // The ACT clip path is exercised for bf16 producers only (the f32 elementwise
    // producers stay on the Host/CSS fallback), so keep the working type bf16.
    if (cast<ShapedType>(value.getType()).getElementType().isBF16()) {
        // Step 2: a scalar const add/sub (the ACT bias). Only before any clamp:
        // the ACT adds the bias before clipping.
        if (auto g = getSingleUser<linalg::GenericOp>(value)) {
            if (auto bias = matchTailScalarConstAdd(g, value)) {
                sci.floatBias = *bias;
                value = g.getResult(0);
                sci.floatTailOps.push_back(g.getOperation());
            }
        }

        // Step 3: one-sided and two-sided clamps, composed.
        while (auto g = getSingleUser<linalg::GenericOp>(value)) {
            auto range = matchFloatClampRange(g);
            // A width-converting clamp (bf16 in / f32 out, the form where a
            // final ReLU/clamp is fused with the f32 conversion of a bf16
            // output) would end the tail on a different type than the producer;
            // stop before it so consumers keep the bf16 tail they expect.
            if (!range || range->convertsWidth || g.getInputs()[range->dataInputIdx] != value)
                break;
            float lo = llvm::bit_cast<float>(sci.min);
            float hi = llvm::bit_cast<float>(sci.max);
            sci.min = llvm::bit_cast<int32_t>(std::max(lo, range->lo));
            sci.max = llvm::bit_cast<int32_t>(std::min(hi, range->hi));
            value = g.getResult(0);
            sci.floatTailOps.push_back(g.getOperation());
        }

        LLVM_DEBUG({
            llvm::dbgs() << "foldForwardFloatTail: lo=" << llvm::bit_cast<float>(sci.min)
                         << " hi=" << llvm::bit_cast<float>(sci.max)
                         << " bias=" << (sci.floatBias ? *sci.floatBias : 0.0f) << "\n";
        });
    }

    return sci;
}

// Checks that the operation is an element-wise operation with the given arity
// An element-wise operation is defined as a linalg.generic op with:
//  - all parallel loops
// - arity inputs and one output
// - all indexing maps are identity
// - the init tensor is not used to compute the output
static bool isElementwiseOperation(linalg::GenericOp op, int arity) {

    // no reductions
    if (!op.isAllParallelLoops() || op.getNumLoops() < 1)
        return false;

    // aryity inputs and one output and all indexing maps are identity
    if (op.getNumDpsInputs() != arity || op.getNumDpsInits() != 1 ||
        !llvm::all_of(op.getIndexingMapsArray(), [](AffineMap map) { return map.isIdentity(); }))
        return false;

    // the init tensor is not used to compute the output
    if (op.payloadUsesValueFromOperand(op.getDpsInitOperand(0)))
        return false;

    return true;
}

//
// Find a fused per-channel add followed by clamp like this
//
//  %9 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
//  affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2,
//  d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%in, %bias :
//  tensor<1x32x112x112xf32>, tensor<1x32x112x112xf32>) outs(%8 : tensor<1x32x112x112xbf16>) {
//   ^bb0(%in: f32, %in_4: f32, %out: bf16):
//     %10 = arith.addf %in, %in_4 : f32
//     %11 = arith.truncf %10 : f32 to bf16
//     %12 = arith.cmpf ult, %11, %cst_1 : bf16
//     %13 = arith.select %12, %cst_1, %11 : bf16
//     %14 = arith.cmpf ugt, %13, %cst_3 : bf16
//     %15 = arith.select %14, %cst_3, %13 : bf16
//     linalg.yield %15 : bf16
//   } -> tensor<1x32x112x112xbf16>
//
//
struct FuseBiasMatcher {

    Value bias;     // this corresponds to %bias
    Value clampMin; // this corresponds to %cst_1
    Value clampMax; // this corresponds to %cst_3

    static std::optional<FuseBiasMatcher> match(Operation *op, std::string &failureReason) {

        auto genericOp = dyn_cast<linalg::GenericOp>(op);

        if (!genericOp) {
            failureReason = "not a linalg.generic op";
            return std::nullopt;
        }

        if (!isElementwiseOperation(genericOp, 2)) {
            failureReason = "operation is not elementwise with 2 inputs";
            return std::nullopt;
        }

        auto input0Type = dyn_cast<ShapedType>(genericOp.getDpsInputOperand(0)->get().getType());
        auto input1Type = dyn_cast<ShapedType>(genericOp.getDpsInputOperand(1)->get().getType());
        auto outputType = dyn_cast<ShapedType>(genericOp.getDpsInitOperand(0)->get().getType());

        // ensure expected types
        if (!input0Type || !input1Type || !outputType || !input0Type.getElementType().isF32() ||
            !input1Type.getElementType().isF32() || !outputType.getElementType().isBF16()) {
            failureReason = "expected F32 inputs and BF16 output, got different types";
            return std::nullopt;
        }

        // linalg.yield %15 : bf16

        auto returnOp = dyn_cast<linalg::YieldOp>(genericOp.getBody()->getTerminator());

        if (!returnOp) {
            failureReason = "expected linalg.yield terminator";
            return std::nullopt;
        }

        // %15 = arith.select %14, %cst_3, %13 : bf16

        auto select2Op = returnOp.getValues()[0].getDefiningOp<arith::SelectOp>();

        if (!select2Op) {
            failureReason = "expected arith.select operation as final result";
            return std::nullopt;
        }

        auto maxVal = select2Op.getTrueValue();

        // ensure maxVal is not defined in the genericOp
        if (maxVal.getParentRegion() == &genericOp.getBodyRegion()) {
            failureReason = "maxVal should not be defined inside genericOp body";
            return std::nullopt;
        }

        // %14 = arith.cmpf ugt, %13, %cst_3 : bf16

        auto cmp2Op = select2Op.getCondition().getDefiningOp<arith::CmpFOp>();
        if (!cmp2Op) {
            failureReason = "expected arith.cmpf operation as select condition";
            return std::nullopt;
        }

        if (cmp2Op.getPredicate() != arith::CmpFPredicate::UGT) {
            failureReason = "expected UGT predicate in cmp2";
            return std::nullopt;
        }

        if (cmp2Op.getLhs() != select2Op.getFalseValue()) {
            failureReason = "cmp2 lhs must match select2 false value";
            return std::nullopt;
        }

        if (cmp2Op.getRhs() != select2Op.getTrueValue()) {
            failureReason = "cmp2 rhs must match select2 true value";
            return std::nullopt;
        }

        // %13 = arith.select %12, %cst_1, %11 : bf16

        auto select1Op = cmp2Op.getLhs().getDefiningOp<arith::SelectOp>();

        if (!select1Op) {
            failureReason = "expected arith.select operation for cmp2 lhs";
            return std::nullopt;
        }

        auto minVal = select1Op.getTrueValue();

        // ensure minVal is not defined inside genericOp
        if (minVal.getParentRegion() == &genericOp.getBodyRegion()) {
            failureReason = "minVal should not be defined inside genericOp body";
            return std::nullopt;
        }

        // %12 = arith.cmpf ult, %11, %cst_1 : bf16

        auto cmp1Op = select1Op.getCondition().getDefiningOp<arith::CmpFOp>();
        if (!cmp1Op) {
            failureReason = "expected arith.cmpf operation as select1 condition";
            return std::nullopt;
        }

        if (cmp1Op.getPredicate() != arith::CmpFPredicate::ULT) {
            failureReason = "expected ULT predicate in cmp1";
            return std::nullopt;
        }

        if (cmp1Op.getLhs() != select1Op.getFalseValue()) {
            failureReason = "cmp1 lhs must match select1 false value";
            return std::nullopt;
        }

        if (cmp1Op.getRhs() != select1Op.getTrueValue()) {
            failureReason = "cmp1 rhs must match select1 true value";
            return std::nullopt;
        }

        // %11 = arith.truncf %10 : f32 to bf16

        auto truncOp = cmp1Op.getLhs().getDefiningOp<arith::TruncFOp>();

        if (!truncOp) {
            failureReason = "expected arith.truncf operation";
            return std::nullopt;
        }

        // %10 = arith.addf %in, %in_4 : f32

        auto addOp = truncOp.getIn().getDefiningOp<arith::AddFOp>();

        if (!addOp) {
            failureReason = "expected arith.addf operation as truncf input";
            return std::nullopt;
        }

        auto in1 = dyn_cast<BlockArgument>(addOp.getLhs());

        if (!in1) {
            failureReason = "addf lhs must be a block argument";
            return std::nullopt;
        }

        if (in1.getArgNumber() != 0) {
            failureReason = "addf lhs must be the first block argument (arg 0)";
            return std::nullopt;
        }

        auto in2 = dyn_cast<BlockArgument>(addOp.getRhs());

        if (!in2) {
            failureReason = "addf rhs must be a block argument";
            return std::nullopt;
        }

        auto bias = genericOp.getDpsInputOperand(1)->get();

        return FuseBiasMatcher{bias, minVal, maxVal};
    }
};

double operandRange(Value input, int32_t zeroPoint) {
    const unsigned bits = cast<RankedTensorType>(input.getType()).getElementTypeBitWidth();
    return static_cast<double>(uint64_t(1) << bits) + std::abs(static_cast<double>(zeroPoint));
}

int maximizeScaleShift(
    int minShift, double multiplier0, double multiplier1, double range0, double range1
) {
    constexpr int maxScaleShift = 30; // keeps 1 << shift within int range
    int shift = minShift;
    while (shift < maxScaleShift) {
        const auto factor = static_cast<double>(1U << (shift + 1));
        const double weight0 = std::abs(multiplier0) * factor;
        const double weight1 = std::abs(multiplier1) * factor;
        if (weight0 > std::numeric_limits<int16_t>::max() ||
            weight1 > std::numeric_limits<int16_t>::max() ||
            weight0 * range0 + weight1 * range1 > std::numeric_limits<int32_t>::max()) {
            break;
        }
        ++shift;
    }
    return shift;
}

int maxCommonScaleShift(ArrayRef<int32_t> multiplier, ArrayRef<int8_t> tosaShift) {
    int shift = *std::max_element(tosaShift.begin(), tosaShift.end());
    for (auto [mult, chShift] : llvm::zip_equal(multiplier, tosaShift)) {
        while (shift > chShift && (std::abs(int64_t(mult)) << (shift - chShift)) >
                                      std::numeric_limits<int32_t>::max()) {
            --shift;
        }
    }
    return shift;
}

// ScaleClamp is normally expressed as a linalg generic with the following body for integer:
// ^bb0(%in: i32, %in_3: i32, %in_4: i8, %out: i8):
//  [%16 = arith.subi %in, %c196_i32 : i32] optional
//   %17 = tosa.apply_scale %16, %in_3, %in_4 {double_round = true} : (i32, i32, i8) -> i32
//   %18 = arith.addi %17, %c-128_i32 : i32
//   %19 = arith.maxsi %18, %c-128_i32 : i32
//   %20 = arith.minsi %19, %c127_i32 : i32
//   %21 = arith.trunci %20 : i32 to i8
//   linalg.yield %21 : i8
// The 2nd and 3rd args to apply_scale can be vectors or scalars
// The addi is used to add the zero point and is optional
ScaleClampInfo foldForwardScaleClamp(
    Value &value, int scaleValuesCount, int shift8b, int shift16b, bool isElementWiseOp
) {
    ScaleClampInfo sci;
    auto valueType = dyn_cast<ShapedType>(value.getType());
    if (!valueType) {
        LLVM_DEBUG({ llvm::errs() << "matching error value is not a ShapedType!\n"; });
        return {};
    }

    if (llvm::isa<FloatType>(valueType.getElementType())) {
        return foldForwardFloatTruncClamp(value);
    }

    linalg::GenericOp genericOp = getSingleUser<linalg::GenericOp>(value);
    if (!genericOp) {
        // close to scaleclamp generic op to check expandshapeop for integer dtype
        if (auto expandOp = getSingleUser<tensor::ExpandShapeOp>(value)) {
            value = expandOp.getResult();
            genericOp = getSingleUser<linalg::GenericOp>(value);
        }
        if (!genericOp) {
            LLVM_DEBUG({
                llvm::dbgs(
                ) << "must have a single GenericOp scaleClampOp, we return empty object for "
                     "caller to further check\n";
            });
            return {};
        }
    }

    // expects one init, the value of p
    if (genericOp.getNumDpsInits() != 1) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error init is not 1!\n"; });
        return {};
    }

    // expects three inputs: data, multiplier and shift
    // multiplier and shift can be inputs or scalar constants
    const int dpsInputCount = genericOp.getNumDpsInputs();
    if (dpsInputCount < 1 || dpsInputCount > 3) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error inputs count: " << dpsInputCount << "\n"; });
        return {};
    }

    // this is an element-wise operation
    if (genericOp.getNumReductionLoops() > 0) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error reduction loops > 0!\n"; });
        return {};
    }

    auto initOpOperand = genericOp.getDpsInitOperand(0);
    auto initType = dyn_cast<ShapedType>(initOpOperand->get().getType());
    if (!initType) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error init type is not a ShapedType!\n"; });
        return {};
    }

    // match the body
    auto yieldOp = dyn_cast<linalg::YieldOp>(genericOp.getBody()->getTerminator());
    if (!yieldOp) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error yieldOp is not a yield!\n"; });
        return {};
    }

    auto truncOp = yieldOp.getValues()[0].getDefiningOp<arith::TruncIOp>();
    if (!truncOp) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error yieldOp is not a trunc!\n"; });
        return {};
    }
    auto minOp = truncOp.getIn().getDefiningOp<arith::MinSIOp>();
    if (!minOp) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error yieldOp is not a min!\n"; });
        return {};
    }
    // The max constant is used in the min operation
    auto maybeMaxConst = getConstIntValue(minOp.getRhs());
    if (!maybeMaxConst) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error minOp.getRhs() is not a constant!\n"; });
        return {};
    }
    sci.max = *maybeMaxConst;

    auto maxOp = minOp.getLhs().getDefiningOp<arith::MaxSIOp>();
    if (!maxOp) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error minOp.getLhs() is not a max!\n"; });
        return {};
    }
    // The min constant is used in the max operation
    auto maybeMinConst = getConstIntValue(maxOp.getRhs());
    if (!maybeMinConst) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error maxOp.getRhs() is not a constant!\n"; });
        return {};
    }
    sci.min = *maybeMinConst;

    // Adding zero-point is optional.
    auto addOp = maxOp.getLhs().getDefiningOp<arith::AddIOp>();
    auto applyScaleOp = maxOp.getLhs().getDefiningOp<tosa::ApplyScaleOp>();
    if (addOp) {
        auto maybeZeroPoint = getConstIntValue(addOp.getRhs());
        if (!maybeZeroPoint) {
            LLVM_DEBUG({ llvm::dbgs() << "matching error addOp.getRhs() is not a constant!\n"; });
            return {};
        }
        sci.zp = *maybeZeroPoint;
        applyScaleOp = addOp.getLhs().getDefiningOp<tosa::ApplyScaleOp>();
    }

    if (!applyScaleOp) {
        LLVM_DEBUG({ llvm::dbgs() << "matching error addOp.getLhs() is not an ApplyScale!\n"; });
        return {};
    }

    // The per-channel count is that of whichever table (multiplier or shift) is an operand; a
    // scalar constant in the body broadcasts. (Counting only the multiplier would let a
    // scalar-multiplier / per-channel-shift rescale through a per-tensor caller, whose
    // getMultiplierAndShift fold then materializes a new constant on every attempt and the
    // greedy driver never converges.)
    int actualScaleCount = 1;
    for (Value table : {applyScaleOp.getMultiplier(), applyScaleOp.getShift()}) {
        if (auto arg = dyn_cast<BlockArgument>(table)) {
            if (auto operand = genericOp.getMatchingOpOperand(arg)) {
                if (auto type = dyn_cast<RankedTensorType>(operand->get().getType()))
                    actualScaleCount = std::max<int64_t>(actualScaleCount, type.getNumElements());
            }
        }
    }
    if (actualScaleCount != scaleValuesCount) {
        LLVM_DEBUG({
            llvm::dbgs() << "foldForwardScaleClamp: rescale has " << actualScaleCount
                         << " scale values, caller expects " << scaleValuesCount << "\n";
        });
        return {};
    }

    auto inputData = applyScaleOp.getValue();

    if (auto subOp = inputData.getDefiningOp<arith::SubIOp>()) {
        inputData = subOp.getLhs();
        auto maybeBias = getConstIntValue(subOp.getRhs());
        if (!maybeBias) {
            LLVM_DEBUG({ llvm::dbgs() << "matching error subOp.getRhs() is not a constant!\n"; });
            return {};
        }
        // This is an additional bias applied before scaling
        sci.bias = *maybeBias;
    }

    auto dataArg = dyn_cast<BlockArgument>(inputData /*applyScaleOp.getValue()*/);
    if (!dataArg) {
        LLVM_DEBUG({
            llvm::dbgs() << "matching error applyScaleOp.getValue() is not a BlockArgument!\n";
        });
        return {};
    }

    // Extract TOSA multiplier and shift values (these are used in scale computation).
    // Optional fold: stay quiet on failure (a per-channel shift with a scalar multiplier,
    // or an IV-sliced table, is a normal miss here, and an emitted error would fail the
    // enclosing fit probe).
    auto ms = getMultiplierAndShift(genericOp, applyScaleOp, scaleValuesCount, /*quiet=*/true);
    if (!ms) {
        LLVM_DEBUG({
            llvm::dbgs() << "matching error applyScaleOp multiplier and shift not found!\n";
        });
        return {};
    }

    // Use operation-specific shift value strategy
    auto elementType = initType.getElementType();
    if (elementType.isInteger(8) || elementType.isInteger(16)) {
        if (isElementWiseOp) {
            // For element-wise operations (add/sub), use hardcoded shift values for stability
            if (elementType.isInteger(8)) {
                sci.scaleShift = shift8b;
            }
            else { // 16-bit
                sci.scaleShift = shift16b;
            }
        }
        else {
            // For other operations (convolution), keep every per-channel scale within int32
            sci.scaleShift = maxCommonScaleShift(ms.multiplier, ms.shift);
        }
    }
    else {
        LLVM_DEBUG({
            llvm::dbgs() << "matching error output type is not supported\n";
            elementType.dump();
        });
        return {};
    }
    sci.scaleNpu = compute_scale(ms.multiplier, ms.shift, sci.scaleShift);
    sci.scaleDouble = computeScaleDouble(ms.multiplier, ms.shift);

    value = genericOp.getResults()[0];

    // for some int16 conv2d case, there is a following extra clamp generic op for relu-like
    // operation
    linalg::GenericOp extraClampOp = getSingleUser<linalg::GenericOp>(value);
    if (extraClampOp) {
        // in general, compare with constant, so input number is 1
        if (extraClampOp.getNumDpsInputs() == 1 && extraClampOp.getNumDpsInits() == 1) {
            auto yieldOp =
                dyn_cast_or_null<linalg::YieldOp>(extraClampOp.getBody()->getTerminator());
            if (yieldOp) {
                if (auto maxOp = yieldOp.getValues()[0].getDefiningOp<arith::MaxSIOp>()) {
                    // The min constant is used in the max operation
                    if (auto maybeMinConst = getConstIntValue(maxOp.getRhs())) {
                        sci.min = *maybeMinConst;
                    }

                    // if maxOp lhs is input, means block finished, we will change output value and
                    // return, if not, there is other op, maybe config clamp max value we dont' have
                    // this kind of case now, need to do it later
                    auto lhs = dyn_cast_or_null<BlockArgument>(maxOp.getLhs());
                    if (lhs) {
                        value = extraClampOp.getResults()[0];
                    }
                    else {
                        LLVM_DEBUG({
                            llvm::errs()
                                << "REMINDER: there are more op for clamp, please check!\n";
                        });
                    }
                }
                else {
                    LLVM_DEBUG({
                        llvm::errs() << "REMINDER: there is other op for clamp, please check!\n";
                    });
                }
            }
        }
    }

    return sci;
}

// Zero point for convolution weights is normally expressed as a linalg generic taking in input
// the conv output tensor and a tensor computed by pooling_nhwc_sum which is multiplied by the wzp
// Example:
/*
  %5 = linalg.depthwise_conv_2d_nhwc_hwc ins(%padded)
  %7 = linalg.fill ins(%c0_i32 : i32) -> tensor<32xi32>
  %8 = linalg.generic
  ^bb0(%in: i8, %out: i32):
    %17 = arith.extsi %in : i8 to i32
    %18 = arith.addi %17, %out : i32
    linalg.yield %18 : i32
  } -> tensor<32xi32>
  %9 = linalg.generic ins(%5, %8)
  ^bb0(%in: i32, %in_3: i32, %out: i32):
    %17 = arith.muli %in_3, %c-128_i32 : i32
    %18 = arith.subi %in, %17 : i32
    linalg.yield %18 : i32
  } -> tensor<1x112x112x32xi32>
  %10 = tensor.empty() : tensor<3x3xi32>
  %11 = linalg.pooling_nhwc_sum  ins(%padded, %10)
  %12 = linalg.generic { ins(%9, %11) {
  ^bb0(%in: i32, %in_3: i32, %out: i32):
    %17 = arith.muli %in_3, %c33_i32 : i32
    %18 = arith.subi %in, %17 : i32
    linalg.yield %18 : i32
  } -> tensor<1x112x112x32xi32>
*/
int foldForwardWeightZp(Value &value) {
    linalg::GenericOp genericOp = getSingleUser<linalg::GenericOp>(value);
    if (!genericOp) {
        return 0;
    }
    if (genericOp.getNumDpsInputs() != 2 || genericOp.getNumReductionLoops() > 0) {
        return 0;
    }
    // This could be the linalg generic that multiplies the pooled input by the wzp before
    // subtracting it from conv output. If this is the case we can get the wzp from the muli instr.
    auto yieldOp = dyn_cast<linalg::YieldOp>(genericOp.getBody()->getTerminator());
    if (!yieldOp) {
        return 0;
    }
    auto subOp = yieldOp.getValues()[0].getDefiningOp<arith::SubIOp>();
    if (!subOp) {
        return 0;
    }
    auto muliOp = subOp.getRhs().getDefiningOp<arith::MulIOp>();
    if (!muliOp) {
        return 0;
    }
    auto maybeWzp = getConstIntValue(muliOp.getRhs());
    if (!maybeWzp) {
        return 0;
    }

    // Be sure that the other input of the muli is the result of a pooling_nhwc_sum
    BlockArgument muliLhs = dyn_cast_or_null<BlockArgument>(muliOp.getLhs());
    if (!muliLhs) {
        return 0;
    }
    auto srcOpnd = genericOp.getMatchingOpOperand(muliLhs)->get();
    if (!srcOpnd) {
        return 0;
    }
    auto muliLhsOp = srcOpnd.getDefiningOp();
    if (tensor::CollapseShapeOp collapsed = dyn_cast_or_null<tensor::CollapseShapeOp>(muliLhsOp)) {
        muliLhsOp = collapsed.getSrc().getDefiningOp();
    }
    auto poolOp = dyn_cast_or_null<linalg::PoolingNhwcSumOp>(muliLhsOp);
    if (!poolOp) {
        return 0;
    }

    // TODO: be sure that the other input of the subi is the conv output

    value = genericOp.getResults()[0];
    return *maybeWzp;
}

static LogicalResult foldLinalgFillTensorInsert(
    Value &value, SmallVector<int64_t> &padOffsetsAbove, SmallVector<int64_t> &padOffsetsBelow,
    Value &fillValue
) {

    auto insertSliceOp = value.getDefiningOp<tensor::InsertSliceOp>();

    if (!insertSliceOp) {
        return failure();
    }

    auto padDestTensor = insertSliceOp.getDest();

    auto inputFillOp = padDestTensor.getDefiningOp<linalg::FillOp>();

    if (!inputFillOp) {
        return failure();
    }

    if (llvm::any_of(
            insertSliceOp.getStaticOffsets(),
            [](int64_t offs) { return ShapedType::isDynamic(offs); }
        ) ||
        llvm::any_of(insertSliceOp.getStaticSizes(), [](int64_t size) {
            return ShapedType::isDynamic(size);
        })) {
        LLVM_DEBUG({ llvm::dbgs() << "Dynamic pad offsets sizes, or strides not supported\n"; });
        return failure();
    }

    if (llvm::any_of(insertSliceOp.getStaticStrides(), [](int64_t stride) {
            return stride != 1;
        })) {
        return failure();
    }

    auto destShape = cast<RankedTensorType>(padDestTensor.getType()).getShape();

    auto staticOffsets = insertSliceOp.getStaticOffsets();

    for (auto [i, size] : llvm::enumerate(insertSliceOp.getStaticSizes())) {
        padOffsetsAbove.push_back(staticOffsets[i]);
        padOffsetsBelow.push_back(destShape[i] - size - staticOffsets[i]);
    }

    if (inputFillOp.getInputs().size() != 1) {
        return failure();
    }

    fillValue = inputFillOp.getInputs()[0];

    value = insertSliceOp.getSource();

    return success();
}

static LogicalResult foldTensorPad(
    Value &value, SmallVector<int64_t> &padOffsetsAbove, SmallVector<int64_t> &padOffsetsBelow,
    Value &fillValue
) {

    auto padOp = value.getDefiningOp<tensor::PadOp>();

    if (!padOp) {
        return failure();
    }

    // find the value of low/hi, they may be static or constant values
    for (int i = 0; i < padOp.getSource().getType().getRank(); i++) {

        auto maybeLow = getConstantIntValue(padOp.getMixedLowPad()[i]);
        auto maybeHigh = getConstantIntValue(padOp.getMixedHighPad()[i]);

        if (!maybeLow || !maybeHigh) {
            // Reset the input arguments to their original state before failing
            padOffsetsAbove.pop_back_n(i);
            padOffsetsBelow.pop_back_n(i);

            return failure();
        }

        padOffsetsAbove.push_back(*maybeLow);
        padOffsetsBelow.push_back(*maybeHigh);
    }

    auto yieldOp = cast<tensor::YieldOp>(padOp.getBody()->getTerminator());

    fillValue = yieldOp.getValue();

    value = padOp.getSource();

    return success();
}

// If `val` is a unit-dim expand_shape of a static tensor.pad, rewrite it to
// expand_shape(unpadded_source) and report the pad offsets at the conv-input rank. This
// folds an even-kernel "same" conv's asymmetric pad (total pad k-1 is odd), which ONNX
// emits before the conv1d->2d reshape (pad -> expand_shape -> conv) where it would
// otherwise stay un-folded and be mis-lowered on the NSS path.
static LogicalResult peelPadUnderUnitExpand(
    Value &val, PatternRewriter &rewriter, SmallVector<int64_t> &above, SmallVector<int64_t> &below,
    Value &fillValue
) {
    auto expandOp = val.getDefiningOp<tensor::ExpandShapeOp>();
    if (!expandOp || !expandOp.getResult().hasOneUse()) {
        return failure();
    }
    auto padOp = expandOp.getSrc().getDefiningOp<tensor::PadOp>();
    if (!padOp || !padOp.getResult().hasOneUse()) {
        return failure();
    }

    // Only static padding.
    SmallVector<int64_t> low, high;
    for (OpFoldResult v : padOp.getMixedLowPad()) {
        auto c = getConstantIntValue(v);
        if (!c) {
            return failure();
        }
        low.push_back(*c);
    }
    for (OpFoldResult v : padOp.getMixedHighPad()) {
        auto c = getConstantIntValue(v);
        if (!c) {
            return failure();
        }
        high.push_back(*c);
    }

    auto reassoc = expandOp.getReassociationIndices();
    auto resultShape = cast<RankedTensorType>(expandOp.getResult().getType()).getShape();
    auto padSrcType = cast<RankedTensorType>(padOp.getSource().getType());
    auto padSrcShape = padSrcType.getShape();
    int64_t resultRank = resultShape.size();

    above.assign(resultRank, 0);
    below.assign(resultRank, 0);
    SmallVector<int64_t> newResultShape(resultRank, 1);

    // Map each source dim to the single non-unit dim of its expand group.
    for (auto [srcDim, group] : llvm::enumerate(reassoc)) {
        int64_t realDim = -1;
        for (int64_t d : group) {
            if (resultShape[d] != 1) {
                if (realDim != -1) {
                    return failure();
                }
                realDim = d;
            }
        }
        if (realDim == -1) {
            // Whole group is unit-sized; it must not be padded.
            if (low[srcDim] != 0 || high[srcDim] != 0) {
                return failure();
            }
            realDim = group.front();
        }
        above[realDim] = low[srcDim];
        below[realDim] = high[srcDim];
        newResultShape[realDim] = padSrcShape[srcDim];
    }

    // Re-expand the unpadded source at the conv-input rank.
    auto newType = RankedTensorType::get(newResultShape, padSrcType.getElementType());
    Value newExpand = tensor::ExpandShapeOp::create(
        rewriter, expandOp.getLoc(), newType, padOp.getSource(), reassoc
    );

    auto yieldOp = cast<tensor::YieldOp>(padOp.getBody()->getTerminator());
    fillValue = yieldOp.getValue();
    val = newExpand;
    return success();
}

// Two fill values are the same border iff they resolve to the same constant. Values
// that cannot be resolved to a constant are treated as different (conservative: they
// would fail the later constant-fill check anyway).
static bool sameFillConstant(Value a, Value b) {
    if (a == b) {
        return true;
    }
    if (auto ai = getConstIntValue(a), bi = getConstIntValue(b); ai && bi) {
        return *ai == *bi;
    }
    if (auto af = getFloatValue(a), bf = getFloatValue(b); af && bf) {
        return *af == *bf;
    }
    return false;
}

PaddingInfo foldBackwardPadding(
    Value &value, PatternRewriter &rewriter, bool nchw, Value outputValue,
    SmallVectorImpl<Operation *> *createdOps
) {
    // Process any extract_slice op and check there is no dynamic slice extraction
    Value val = value;
    SmallVector<tensor::ExtractSliceOp> extractSliceOps;
    // TODO: remove and check if anything breaks
    while (auto extractSliceOp = val.getDefiningOp<tensor::ExtractSliceOp>()) {
        // TODO: can abort marking here
        extractSliceOps.push_back(extractSliceOp);
        auto offsets = extractSliceOp.getStaticOffsets();
        auto sizes = extractSliceOp.getStaticSizes();
        auto strides = extractSliceOp.getStaticStrides();
        if (llvm::any_of(offsets, [](int64_t offset) { return ShapedType::isDynamic(offset); }) ||
            llvm::any_of(sizes, [](int64_t size) { return ShapedType::isDynamic(size); }) ||
            llvm::any_of(strides, [](int64_t stride) { return stride != 1; })) {
            LLVM_DEBUG({ llvm::dbgs() << "Dynamic offsets, sizes, or strides not supported\n"; });
            break;
        }
        val = extractSliceOp.getSource();
    }

    // The padding is implemented with a tensor::InsertSliceOp
    SmallVector<int64_t> padOffsetsAbove;
    SmallVector<int64_t> padOffsetsBelow;
    Value fillValue;

    // peelPadUnderUnitExpand materializes a new expand_shape while the fold is still
    // being validated below. Any bailout (return {}) leaves the caller's `value`
    // untouched, so erase those ops on the way out unless the fold commits.
    SmallVector<Operation *> peeledOps;
    llvm::scope_exit eraseUncommittedPeels([&] {
        for (Operation *op : llvm::reverse(peeledOps)) {
            if (op->use_empty()) {
                rewriter.eraseOp(op);
            }
        }
    });

    // Fold a chain of backward pads into one offset set, peeling a unit-dim reshape
    // between conv and pad (the asymmetric case; see peelPadUnderUnitExpand).
    bool usedReshapePeel = false;
    {
        int64_t rank = cast<RankedTensorType>(val.getType()).getRank();
        padOffsetsAbove.assign(rank, 0);
        padOffsetsBelow.assign(rank, 0);
        bool foundPad = false;
        // Whether a border-adding pad has already fixed the fill value. A second
        // border pad with a different fill cannot be one PaddingInfo.
        bool haveBorderFill = false;
        while (true) {
            SmallVector<int64_t> above, below;
            Value fv;
            bool folded = succeeded(foldTensorPad(val, above, below, fv)) ||
                          succeeded(foldLinalgFillTensorInsert(val, above, below, fv));
            if (!folded) {
                if (failed(peelPadUnderUnitExpand(val, rewriter, above, below, fv))) {
                    break;
                }
                usedReshapePeel = true;
                if (Operation *peeled = val.getDefiningOp()) {
                    peeledOps.push_back(peeled);
                }
            }
            if (above.size() != padOffsetsAbove.size()) {
                // A reshape changed the rank between two pads: unsupported.
                return {};
            }
            bool allZero = llvm::all_of(above, [](int64_t x) { return x == 0; }) &&
                           llvm::all_of(below, [](int64_t x) { return x == 0; });
            for (size_t i = 0; i < above.size(); ++i) {
                padOffsetsAbove[i] += above[i];
                padOffsetsBelow[i] += below[i];
            }
            // Compose the fill across the chain. A border-adding pad fixes the fill;
            // if a later border pad disagrees, the composed border is ambiguous and
            // cannot be represented by a single PaddingInfo, so bail. A zero-width
            // pad only supplies a fallback fill.
            if (!allZero) {
                if (haveBorderFill && !sameFillConstant(fillValue, fv)) {
                    LLVM_DEBUG({ llvm::dbgs() << "Conflicting fill values across pads\n"; });
                    return {};
                }
                fillValue = fv;
                haveBorderFill = true;
            }
            else if (!fillValue) {
                fillValue = fv;
            }
            foundPad = true;
        }
        if (!foundPad) {
            return {};
        }
    }

    if (padOffsetsBelow.size() != 4) {
        LLVM_DEBUG({ llvm::dbgs() << "Padding supported only for 4-D tensors\n"; });
        return {};
    }

    // Check there is no padding except on the H and W dimensions
    int hDim = 1, wDim = 2;
    if (nchw) {
        hDim = 2;
        wDim = 3;
    }

    for (size_t i = 0; i < padOffsetsBelow.size(); ++i) {
        if (i == hDim || i == wDim) {
            continue;
        }
        if (padOffsetsBelow[i] != 0 || padOffsetsAbove[i] != 0) {
            // We are only able to handle padding on the H and W dimensions of 4D tensors
            LLVM_DEBUG({ llvm::dbgs() << "Padding in an unsupported dimension\n"; });
            return {};
        }
    }

    // Check if output spatial dims >= padding_input spatial dims.
    // In such cases, we skip folding and leave the pad as a separate op.
    if (outputValue) {
        auto inputType = cast<RankedTensorType>(val.getType());
        auto outputType = cast<RankedTensorType>(outputValue.getType());
        auto inputShape = inputType.getShape();
        auto outputShape = outputType.getShape();
        int64_t inputH = inputShape[hDim];
        int64_t inputW = inputShape[wDim];
        int64_t outputH = outputShape[hDim];
        int64_t outputW = outputShape[wDim];

        if (outputH > inputH || outputW > inputW) {
            LLVM_DEBUG({
                llvm::dbgs() << "[foldBackwardPadding] Skipping: output spatial dims (" << outputH
                             << "x" << outputW << ") >= padding_input spatial dims (" << inputH
                             << "x" << inputW << ")\n";
            });
            return {};
        }
    }

    // Check the padding border comes from a constant FillOp
    std::optional<int64_t> maybeFillValue = getConstIntValue(fillValue);

    if (!maybeFillValue) {
        auto maybeFloatFillValue = getFloatValue(fillValue);

        if (!maybeFloatFillValue) {
            LLVM_DEBUG({ llvm::dbgs() << "Cannot find supported fill value\n"; });
            return {};
        }

        float floatFillValue = *maybeFloatFillValue;
        maybeFillValue = *reinterpret_cast<int32_t *>(&floatFillValue);
    }

    // Compute the padding applied to the source tensor
    int32_t top = padOffsetsAbove[hDim];
    int32_t left = padOffsetsAbove[wDim];
    int32_t bottom = padOffsetsBelow[hDim];
    int32_t right = padOffsetsBelow[wDim];

    // The conv HW forces the "same" split (kernel_before/after = floor/ceil((k-1)/2)) on
    // any padded side, so only fold an asymmetric pad matching that split; one it cannot
    // reproduce (e.g. [7,9] on k=17) must stay un-folded. Scoped to the reshape-peel path
    // so the direct-fold path (incl. strided 2D convs/pools) is unchanged.
    if (usedReshapePeel && outputValue && (top != bottom || left != right)) {
        auto inShape = cast<RankedTensorType>(val.getType()).getShape();
        auto outShape = cast<RankedTensorType>(outputValue.getType()).getShape();
        auto matchesNaturalSplit = [](int64_t inSz, int64_t outSz, int32_t before, int32_t after) {
            if (before == after) {
                return true;
            }
            int64_t effKernel = inSz + before + after - outSz + 1;
            if (effKernel < 1) {
                return false;
            }
            int32_t natBefore = (effKernel - 1) / 2;
            int32_t natAfter = effKernel - 1 - natBefore;
            return before == natBefore && after == natAfter;
        };
        if (!matchesNaturalSplit(inShape[hDim], outShape[hDim], top, bottom) ||
            !matchesNaturalSplit(inShape[wDim], outShape[wDim], left, right)) {
            LLVM_DEBUG({
                llvm::dbgs() << "[foldBackwardPadding] asymmetric pad does not match the HW "
                                "same-padding split; not folding\n";
            });
            return {};
        }
    }

    // TODO: see above; this should be removed.
    // If we found extract_slice ops we have to update them.
    // We currently need to support only horizontal slice extraction (used for tiling)
    SmallVector<Operation *> newExtractOps;
    if (!extractSliceOps.empty()) {
        int32_t simTop = top, simBottom = bottom;
        for (tensor::ExtractSliceOp extractOp : llvm::reverse(extractSliceOps)) {
            SmallVector<int64_t> offsets{extractOp.getStaticOffsets()};
            SmallVector<int64_t> sizes{extractOp.getStaticSizes()};
            auto extractSrcShape = cast<RankedTensorType>(extractOp.getSourceType()).getShape();
            if (offsets[hDim] + sizes[hDim] <= extractSrcShape[hDim] - simBottom) {
                simBottom = 0;
            }
            else if (offsets[hDim] + sizes[hDim] != extractSrcShape[hDim]) {
                LLVM_DEBUG({ llvm::dbgs() << "[foldBackwardPadding] Unexpected padding bottom\n"; }
                );
                return {};
            }
            if (offsets[hDim] >= simTop) {
                simTop = 0;
            }
            else if (offsets[hDim] != 0) {
                LLVM_DEBUG({ llvm::dbgs() << "[foldBackwardPadding] Unexpected padding top\n"; });
                return {};
            }
        }
        for (tensor::ExtractSliceOp extractOp : llvm::reverse(extractSliceOps)) {
            // Adjust the offsets and sizes to account for the padding
            SmallVector<int64_t> offsets{extractOp.getStaticOffsets()};
            SmallVector<int64_t> sizes{extractOp.getStaticSizes()};
            auto strides = extractOp.getStaticStrides();
            auto extractSrcShape = cast<RankedTensorType>(extractOp.getSourceType()).getShape();

            // Adjust top/bottom padding
            if (offsets[hDim] + sizes[hDim] <= extractSrcShape[hDim] - bottom) {
                // The bottom of the y-tile is above the padded area: disable bottom pad in conv
                bottom = 0;
            }
            else {
                // The bottom of the y-tile includes the padded area: remove padding from the tile
                // since bottom padding will be done by the kernel
                sizes[hDim] -= bottom;
            }

            if (offsets[hDim] >= top) {
                // The start of the y-tile is after the padded area: disable top pad in conv
                offsets[hDim] -= top; // TBV: do we need this?
                top = 0;
            }
            else {
                // The start of the y-tile includes the padded area: remove padding from the tile
                // since top padding will be done by the kernel
                sizes[hDim] -= top;
            }

            sizes[wDim] -= left;
            sizes[wDim] -= right;

            tensor::ExtractSliceOp newExtractSliceOp = tensor::ExtractSliceOp::create(
                rewriter, value.getLoc(), val,
                getAsIndexOpFoldResult(rewriter.getContext(), offsets),
                getAsIndexOpFoldResult(rewriter.getContext(), sizes),
                getAsIndexOpFoldResult(rewriter.getContext(), strides)
            );

            newExtractOps.push_back(newExtractSliceOp);
            val = newExtractSliceOp.getResult();
        }
    }

    // Update value to fold the padding
    value = val;

    // The fold committed: keep the peel the folded value now points to (it is still
    // use_empty here since the caller rewires it after we return), but let the
    // scope-exit guard drop any intermediate peels left dead by a chained fold.
    Operation *committed = value.getDefiningOp();
    bool committedIsPeel = committed && llvm::is_contained(peeledOps, committed);
    llvm::erase_if(peeledOps, [&](Operation *op) { return op == committed; });
    if (createdOps) {
        if (committedIsPeel)
            createdOps->push_back(committed);
        llvm::append_range(*createdOps, newExtractOps);
    }

    return PaddingInfo{{left, right, top, bottom}, maybeFillValue.value()};
}

static std::vector<int32_t> computePerChannelValuesInt(Value constV, int channelDim) {
    auto constAttr = returnDenseElementAttr(constV);
    auto shape = constAttr.getType().getShape();
    const int64_t numChannels = shape[channelDim];
    std::vector<int32_t> perChannelValues(numChannels);
    std::vector<uint8_t> hasValue(numChannels);
    int64_t channelSize = 1;
    for (int64_t i = channelDim + 1; i < shape.size(); ++i) {
        channelSize *= shape[i];
    }

    int64_t i = 0;
    for (auto value : constAttr.getValues<int32_t>()) {
        auto channel = (i++ / channelSize) % numChannels;
        if (!hasValue[channel]) {
            perChannelValues[channel] = value;
            hasValue[channel] = true;
        }
        else if (perChannelValues[channel] != value) {
            // The constant tensor has different values for the same channel
            return {};
        }
    }
    return perChannelValues;
}

static std::vector<float> computePerChannelValuesFloat(Value constV, int channelDim) {
    auto constAttr = returnDenseElementAttr(constV);
    auto shape = constAttr.getType().getShape();
    const int64_t numChannels = shape[channelDim];
    std::vector<float> perChannelValues(numChannels);
    std::vector<uint8_t> hasValue(numChannels);
    int64_t channelSize = 1;
    for (int64_t i = channelDim + 1; i < shape.size(); ++i) {
        channelSize *= shape[i];
    }

    int64_t i = 0;
    for (auto apValue : constAttr.getValues<APFloat>()) {
        float value = apValue.convertToFloat();
        auto channel = (i++ / channelSize) % numChannels;
        if (!hasValue[channel]) {
            perChannelValues[channel] = value;
            hasValue[channel] = true;
        }
        else if (perChannelValues[channel] != value) {
            // TODO: maybe we should use a tolerance to the comparison
            // The constant tensor has different values for the same channel
            return {};
        }
    }
    return perChannelValues;
}

template <typename T> static bool elementwiseAdd(std::vector<T> &result, const std::vector<T> &v1) {
    if (result.size() != v1.size()) {
        return false;
    }
    for (size_t i = 0; i < v1.size(); ++i) {
        result[i] += v1[i];
    }
    return true;
}

bool foldForwardPerChannelAdd(
    Value &value, int channelDim, VectorIntOrFloat &bias, int32_t *input_zp, Value inValue,
    int32_t *w_zp
) {
    auto valueType = dyn_cast<ShapedType>(value.getType());
    if (!valueType) {
        LLVM_DEBUG({ llvm::errs() << "matching error value is not a ShapedType!\n"; });
        return {};
    }

    // bf16 there is truncfOp for fp32 to bf16, fold truncfOp
    if (llvm::isa<FloatType>(valueType.getElementType())) {
        foldForwardTruncFOp(value);
    }

    linalg::GenericOp addOp = getSingleUser<linalg::GenericOp>(value);
    if (!addOp || addOp.getNumDpsInputs() > (inValue ? 3 : 2)) {
        // Normal case is two inputs, one for the value to add to and one for the bias
        // in some cases the bias is a constant scalar, in this case we have only one input
        // in some other cases when the weights have a zero point we have a third input
        return false;
    }

    // Check that addOp represents an Add or Sub operation
    auto yieldOp = dyn_cast<linalg::YieldOp>(addOp.getBody()->getTerminator());
    if (!yieldOp) {
        LLVM_DEBUG({ llvm::dbgs() << "foldForwardPerChannelAdd No yield op\n"; });
        return false;
    }
    auto lastOp = yieldOp.getValues()[0].getDefiningOp();
    if (!lastOp) {
        return false;
    }

    // in case the addition has the form:
    //
    //     %10 = arith.addf %in, %in_3 : f32
    //     %11 = arith.truncf %10 : f32 to bf16
    //     linalg.yield %11 : bf16
    //
    // we find the addf op behind the truncf op
    if (auto truncfOp = dyn_cast<arith::TruncFOp>(lastOp)) {
        if (truncfOp.getIn().getType().isF32() && truncfOp.getType().isBF16()) {
            lastOp = truncfOp.getIn().getDefiningOp();
        }
    }

    if (bias.ints.size() && !dyn_cast<arith::AddIOp>(lastOp) && !dyn_cast<arith::SubIOp>(lastOp)) {
        LLVM_DEBUG({ llvm::dbgs() << "foldForwardPerChannelAdd No AddIOp or SubIOp\n"; });
        return false;
    }
    if (bias.floats.size() && !dyn_cast<arith::AddFOp>(lastOp) &&
        !dyn_cast<arith::SubFOp>(lastOp)) {
        LLVM_DEBUG({ llvm::dbgs() << "foldForwardPerChannelAdd No AddFOp or SubFOp\n"; });
        return false;
    }
    // TODO: check that one of the operand is coming from value
    // TODO: check that one of the operand is coming from inValue if specified

    // Compute the result of the add operation assuming value is 0.
    // Also zero-out the DPS init (outs) operands: for a pure elementwise op
    // they are completely overwritten, so their provenance is irrelevant, but
    // outlineAndReturnOps would otherwise try to trace them back and fail when
    // they originate from a dispatch input load.
    SmallVector<Value> zeros = {inValue, value};
    zeros.append(addOp.getDpsInits().begin(), addOp.getDpsInits().end());
    auto maybeConstV = computeArithConst(addOp, true, zeros);
    if (failed(maybeConstV)) {
        LLVM_DEBUG({
            llvm::dbgs() << "foldForwardPerChannelAdd computeArithConst in:"
                         << addOp.getNumDpsInputs() << " FAILED\n";
        });
        return false;
    }

    // Check that all the values in each channel have the same value
    // and update the per-channel bias values
    if (bias.ints.size()) {
        const auto &perChannel = computePerChannelValuesInt(*maybeConstV, channelDim);
        if (!elementwiseAdd(bias.ints, perChannel)) {
            // The constant tensor has unexpected size
            LLVM_DEBUG({ llvm::dbgs() << "foldForwardPerChannelAdd int tensor bad size\n"; });
            return false;
        }
    }
    else if (bias.floats.size()) {
        const auto &perChannel = computePerChannelValuesFloat(*maybeConstV, channelDim);
        if (!elementwiseAdd(bias.floats, perChannel)) {
            // The constant tensor has unexpected size
            LLVM_DEBUG({ llvm::dbgs() << "foldForwardPerChannelAdd float tensor bad size\n"; });
            return false;
        }
    }
    else {
        LLVM_DEBUG({ llvm::dbgs() << "foldForwardPerChannelAdd tensor no int no float\n"; });
        return false;
    }

    if (inValue && addOp.getNumDpsInputs() == 3 && w_zp != nullptr) {
        // When there are 3 inputs it means the weights have a zero point
        auto addWZpByInZp = dyn_cast_or_null<arith::AddIOp>(lastOp);
        if (!addWZpByInZp) {
            // Last op is supposed to be adding the wzp*input_zp to the result
            assert(false && "Last op is supposed to be adding the wzp*input_zp to the result");
            return false;
        }
        // Ignore this add and go back to its operand (which should subtract the w*input_zp)
        lastOp = addWZpByInZp.getLhs().getDefiningOp();
    }

    // extract input_zp
    // input zp only valid for int8, so we only check muli op in pattern
    // %12 = linalg.generic {...} ins(%8, %11 : tensor<1x1000xi32>, tensor<1000xi32>) outs(%4 :
    // tensor<1x1000xi32>) { ^bb0(%in: i32, %in_1: i32, %out: i32):
    //     %15 = arith.muli %in_1, %c-128_i32 : i32
    //     %16 = arith.subi %in, %15 : i32
    //     linalg.yield %16 : i32
    // } -> tensor<1x1000xi32>
    // Note: the arith.muli op can be omitted if the corresponding zeroPoint is 1
    if (input_zp != nullptr) {
        *input_zp = 0;
        auto subiOp = dyn_cast_or_null<arith::SubIOp>(lastOp);
        if (subiOp) {
            // First op is supposed to be subtracting the weight*input_zp to the result
            auto opnd1 = subiOp.getOperand(1);
            if (auto op1 = opnd1.getDefiningOp()) {
                auto muliOp = dyn_cast_or_null<arith::MulIOp>(op1);
                auto maybeInputZp = getConstIntValue(muliOp.getRhs());
                if (maybeInputZp.has_value()) {
                    *input_zp = *maybeInputZp;
                }
                lastOp = subiOp.getLhs().getDefiningOp();
            }
            else {
                // No arith.muli, zero point must be 1
                *w_zp = 1;
            }
        }
        if (inValue && addOp.getNumDpsInputs() == 3 && w_zp != nullptr) {
            // When there are 3 inputs it means the weights have a zero point
            // We can extract the wzp from the first muli operation in the linalg.generic body:
            // %18 = arith.muli %in_1, %c12_i32 : i32 // %in_1: perChAdd(in), %c12: weights
            // zero-point %19 = arith.subi %in, %18 : i32 %20 = arith.muli %in_2, %c-128_i32 : i32
            // // %in_2: perChAdd(w), %c-128: in zero-point %21 = arith.subi %19, %20 : i32 %22 =
            // arith.addi %21, %c-49152_i32 : i32 // %c-49152: weights zero-point * in zero-point
            // linalg.yield %22 : i32
            // Note: the arith.muli ops can be omitted if the corresponding zeroPoint is 1

            auto subInByWZp = dyn_cast_or_null<arith::SubIOp>(lastOp);
            if (!subInByWZp) {
                // First op is supposed to be subtracting the input*weight_zp to the result
                return false;
            }
            auto opnd1 = subInByWZp.getOperand(1);
            if (auto op1 = opnd1.getDefiningOp()) {
                auto muliOp = dyn_cast_or_null<arith::MulIOp>(op1);
                auto maybeWeightZp = getConstIntValue(muliOp.getRhs());
                if (maybeWeightZp.has_value()) {
                    *w_zp = *maybeWeightZp;
                }
            }
            else {
                // No arith.muli, zero point must be 1
                *w_zp = 1;
            }
        }
    }

    // Update value to fold the operation
    value = addOp.getResultTensors()[0];
    return true;
}

using RegionComputationFn = std::function<APIntOrFloat(const APIntOrFloatArray &)>;

static RegionComputationFn getValueComputeFn(LinalgOp linalgOp, Value value) {

    if (auto blockArg = dyn_cast<BlockArgument>(value)) {

        if (blockArg.getOwner() != linalgOp.getBlock()) {
            // the value is an argument to another block, we don't support this
            return nullptr;
        }

        return [blockArg](const APIntOrFloatArray &inputs) {
            if (!blockArg.getType().isInteger()) {
                return APIntOrFloat{std::nullopt, inputs.apFloats[blockArg.getArgNumber()]};
            }
            else {
                return APIntOrFloat{inputs.apInts[blockArg.getArgNumber()], std::nullopt};
            }
        };
    }
    else if (!value.getDefiningOp()) {
        // the value is an argument to another block, we don't support this
        return nullptr;
    }
    else {

        auto op = value.getDefiningOp();

        if (auto yieldOp = dyn_cast<linalg::YieldOp>(op)) {

            // support only one yield value
            if (yieldOp.getValues().size() != 1) {
                return nullptr;
            }

            RegionComputationFn valueFn = getValueComputeFn(linalgOp, yieldOp.getValues()[0]);

            return [valueFn](const APIntOrFloatArray &inputs) { return valueFn(inputs); };
        }
        else if (auto constOp = dyn_cast<arith::ConstantOp>(op)) {

            if (auto fVal = dyn_cast<FloatAttr>(constOp.getValueAttr())) {
                return [fVal](const APIntOrFloatArray &inputs) {
                    return APIntOrFloat{std::nullopt, fVal.getValue()};
                };
            }
            else if (auto iVal = dyn_cast<IntegerAttr>(constOp.getValueAttr())) {
                return [iVal](const APIntOrFloatArray &inputs) {
                    return APIntOrFloat{iVal.getValue(), std::nullopt};
                };
            }
            else {
                return nullptr;
            }
        }
        else if (auto sitofpOp = dyn_cast<arith::SIToFPOp>(op)) {

            RegionComputationFn inFn = getValueComputeFn(linalgOp, sitofpOp.getIn());

            if (!inFn) {
                return nullptr;
            }

            FloatType floatTy = cast<FloatType>(sitofpOp.getType());

            const llvm::fltSemantics &floatSemantic = floatTy.getFloatSemantics();
            auto width = floatTy.getWidth();

            return [inFn, &floatSemantic, width](const APIntOrFloatArray &inputs) {
                APFloat apf(floatSemantic, APInt::getZero(width));
                apf.convertFromAPInt(
                    inFn(inputs).apInt.value(), /*IsSigned=*/true, APFloat::rmNearestTiesToEven
                );
                return APIntOrFloat{std::nullopt, apf};
            };
        }
        else if (auto extSiOp = dyn_cast<arith::ExtSIOp>(op)) {

            RegionComputationFn inFn = getValueComputeFn(linalgOp, extSiOp.getIn());

            if (!inFn) {
                return nullptr;
            }

            int width = extSiOp.getType().getIntOrFloatBitWidth();

            return [inFn, width](const APIntOrFloatArray &inputs) {
                return APIntOrFloat{inFn(inputs).apInt.value().sext(width), std::nullopt};
            };
        }
        else if (auto shliOp = dyn_cast<arith::ShLIOp>(op)) {

            RegionComputationFn lhsFn = getValueComputeFn(linalgOp, shliOp.getLhs());
            RegionComputationFn rhsFn = getValueComputeFn(linalgOp, shliOp.getRhs());

            if (!rhsFn || !lhsFn) {
                return nullptr;
            }

            return [lhsFn, rhsFn](const APIntOrFloatArray &inputs) {
                return APIntOrFloat{
                    lhsFn(inputs).apInt.value().shl(rhsFn(inputs).apInt.value()), std::nullopt
                };
            };
        }
        else if (auto divfOp = dyn_cast<arith::DivFOp>(op)) {

            RegionComputationFn lhsFn = getValueComputeFn(linalgOp, divfOp.getLhs());
            RegionComputationFn rhsFn = getValueComputeFn(linalgOp, divfOp.getRhs());

            if (!rhsFn || !lhsFn) {
                return nullptr;
            }

            return [lhsFn, rhsFn](const APIntOrFloatArray &inputs) {
                return APIntOrFloat{
                    std::nullopt, lhsFn(inputs).apFloat.value() / rhsFn(inputs).apFloat.value()
                };
            };
        }
        else if (auto mulfOp = dyn_cast<arith::AddIOp>(op)) {

            RegionComputationFn lhsFn = getValueComputeFn(linalgOp, mulfOp.getLhs());
            RegionComputationFn rhsFn = getValueComputeFn(linalgOp, mulfOp.getRhs());

            if (!rhsFn || !lhsFn) {
                return nullptr;
            }

            return [lhsFn, rhsFn](const APIntOrFloatArray &inputs) {
                return APIntOrFloat{
                    lhsFn(inputs).apInt.value() + rhsFn(inputs).apInt.value(), std::nullopt
                };
            };
        }
        else if (auto mulfOp = dyn_cast<arith::MulIOp>(op)) {

            RegionComputationFn lhsFn = getValueComputeFn(linalgOp, mulfOp.getLhs());
            RegionComputationFn rhsFn = getValueComputeFn(linalgOp, mulfOp.getRhs());

            if (!rhsFn || !lhsFn) {
                return nullptr;
            }

            return [lhsFn, rhsFn](const APIntOrFloatArray &inputs) {
                return APIntOrFloat{
                    lhsFn(inputs).apInt.value() * rhsFn(inputs).apInt.value(), std::nullopt
                };
            };
        }
        else if (auto subiOp = dyn_cast<arith::SubIOp>(op)) {

            RegionComputationFn lhsFn = getValueComputeFn(linalgOp, subiOp.getLhs());
            RegionComputationFn rhsFn = getValueComputeFn(linalgOp, subiOp.getRhs());

            if (!rhsFn || !lhsFn) {
                return nullptr;
            }

            return [lhsFn, rhsFn](const APIntOrFloatArray &inputs) {
                return APIntOrFloat{
                    lhsFn(inputs).apInt.value() - rhsFn(inputs).apInt.value(), std::nullopt
                };
            };
        }
        else if (auto mulfOp = dyn_cast<arith::MulFOp>(op)) {

            RegionComputationFn lhsFn = getValueComputeFn(linalgOp, mulfOp.getLhs());
            RegionComputationFn rhsFn = getValueComputeFn(linalgOp, mulfOp.getRhs());

            if (!rhsFn || !lhsFn) {
                return nullptr;
            }

            return [lhsFn, rhsFn](const APIntOrFloatArray &inputs) {
                return APIntOrFloat{
                    std::nullopt, lhsFn(inputs).apFloat.value() * rhsFn(inputs).apFloat.value()
                };
            };
        }
        else if (auto mulfOp = dyn_cast<arith::AddFOp>(op)) {
            RegionComputationFn lhsFn = getValueComputeFn(linalgOp, mulfOp.getLhs());
            RegionComputationFn rhsFn = getValueComputeFn(linalgOp, mulfOp.getRhs());
            if (!rhsFn || !lhsFn) {
                return nullptr;
            }
            return [lhsFn, rhsFn](const APIntOrFloatArray &inputs) {
                return APIntOrFloat{
                    std::nullopt, lhsFn(inputs).apFloat.value() + rhsFn(inputs).apFloat.value()
                };
            };
        }
        else if (auto fptosiOp = dyn_cast<arith::FPToSIOp>(op)) {

            RegionComputationFn inFn = getValueComputeFn(linalgOp, fptosiOp.getIn());

            if (!inFn) {
                return nullptr;
            }

            unsigned bitWidth = llvm::cast<IntegerType>(fptosiOp.getType()).getWidth();

            return [inFn, bitWidth](const APIntOrFloatArray &inputs) {
                bool ignored;
                APSInt api(bitWidth, /*isUnsigned=*/false);
                inFn(inputs).apFloat.value().convertToInteger(api, APFloat::rmTowardZero, &ignored);
                return APIntOrFloat{api, std::nullopt};
            };
        }
        else {
            LLVM_DEBUG({ llvm::dbgs() << "unsupported operation: " << op->getName() << "\n"; });
            return nullptr;
        }
    }
}

ScaleClampInfo getDefaultScaleClampInfo(Type outElemType, Operation *srcOp) {
    ScaleClampInfo scInfo;
    scInfo.zp = 0;
    scInfo.scaleNpu = {};
    scInfo.scaleDouble = {};

    bool isInt = outElemType.isInteger();

    if (isInt) {
        unsigned bitWidth = outElemType.getIntOrFloatBitWidth();

        if (bitWidth == 8) {
            scInfo.min = -128;
            scInfo.max = 127;
            scInfo.scaleShift = 28;
        }
        else if (bitWidth == 16) {
            scInfo.min = -32768;
            scInfo.max = 32767;
            scInfo.scaleShift = 12;
        }
        else {
            llvm::report_fatal_error("Unhandled integer bit width for default scale/clamp");
        }
    }
    else {
        // float / bf16 path
        scInfo.min = 0xff800000; // -inf
        scInfo.max = 0x7f800000; // +inf
        scInfo.scaleShift = 0;
    }

    return scInfo;
}

Operation *getElementwiseTernaryOp(linalg::GenericOp op, bool allowConstants) {

    Value output = op.getResultTensors()[0];
    auto rank = cast<RankedTensorType>(output.getType()).getRank();

    // if rank == 0 (scalar) there is no loop
    if (rank > 0 && op.getNumLoops() < 1) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwise ternary op loop number < 1\n"; });
        return {};
    }

    if (op.getNumParallelLoops() != op.getNumLoops()) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseTernaryOp expect all loops are parallel\n"; });
        return {};
    }

    // We expect 3 inputs but must also accept 1 or 2 if the same is used for multiple operands
    if (op.getNumDpsInputs() != 3 && op.getNumDpsInputs() != 2 && op.getNumDpsInputs() != 1) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseTernaryOp expect 3 inputs (or 2/1)\n"; });
        return {};
    }

    if (op.getNumDpsInits() != 1) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseTernaryOp expect 1 init\n"; });
        return {};
    }

    // All inputs are used
    for (int i = 0; i < op.getNumDpsInputs(); i++) {
        if (!op.payloadUsesValueFromOperand(op.getDpsInputOperand(i))) {
            LLVM_DEBUG({ llvm::dbgs() << "elementwiseTernaryOp input " << i << " is not used\n"; });
            return {};
        }
    }

    auto yieldOp = dyn_cast<linalg::YieldOp>(op.getBody()->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseTernaryOp expect 1 yield\n"; });
        return {};
    }

    // Check the yielded result comes from an op with three operands
    Operation *ternaryOp = yieldOp.getOperand(0).getDefiningOp();
    if (!ternaryOp || ternaryOp->getNumOperands() != 3) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseTernaryOp expect 3 operands\n"; });
        return {};
    }

    // Check the three operands are coming directly from the block args or constants
    for (int i = 0; i < 3; ++i) {
        auto operand = ternaryOp->getOperand(i);
        if (auto extsi = operand.getDefiningOp<arith::ExtSIOp>()) {
            operand = extsi.getIn();
        }
        bool ok = isa<BlockArgument>(operand) ||
                  (allowConstants && isa<arith::ConstantOp>(operand.getDefiningOp()));
        if (!ok) {
            LLVM_DEBUG({
                llvm::dbgs() << "elementwiseTernaryOp operand " << i
                             << " is not block arg (or constant if allowed)\n";
            });
            return {};
        }
    }

    return ternaryOp;
}

Operation *getElementwiseBinaryOp(linalg::GenericOp op, bool allowConstants) {

    Value output = op.getResultTensors()[0];
    auto rank = cast<RankedTensorType>(output.getType()).getRank();

    // if rank == 0 (scalar) there is no loop
    if (rank > 0 && op.getNumLoops() < 1) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwise binary op loop number < 1\n"; });
        return {};
    }

    if (op.getNumParallelLoops() != op.getNumLoops()) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseBinaryOp expect all loops are parallel\n"; });
        return {};
    }

    // We expect 2 inputs but we must also accept 1 in case the same is used for both operands
    if (op.getNumDpsInputs() != 2 && op.getNumDpsInputs() != 1) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseBinaryOp expect 2 inputs (or 1)\n"; });
        return {};
    }

    if (op.getNumDpsInits() != 1) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseBinaryOp expect 1 init\n"; });
        return {};
    }

    // Both inputs are used
    for (int i = 0; i < op.getNumDpsInputs(); i++) {
        if (!op.payloadUsesValueFromOperand(op.getDpsInputOperand(i))) {
            LLVM_DEBUG({ llvm::dbgs() << "elementwiseBinaryOp input " << i << " is not used\n"; });
            return {};
        }
    }

    auto yieldOp = dyn_cast<linalg::YieldOp>(op.getBody()->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseBinaryOp expect 1 yield\n"; });
        return {};
    }

    // Check the yielded result comes from an op with two operands
    // Handle case where yield operand is an extsi wrapping the binary op
    Value yieldValue = yieldOp.getOperand(0);
    if (auto extsi = yieldValue.getDefiningOp<arith::ExtSIOp>()) {
        yieldValue = extsi.getIn();
    }

    Operation *bynaryOp = yieldValue.getDefiningOp();
    if (!bynaryOp || bynaryOp->getNumOperands() != 2) {
        LLVM_DEBUG({ llvm::dbgs() << "elementwiseBinaryOp expect 2 operands\n"; });
        return {};
    }
    // Check the two operands are coming directly from the block args with optional sign extension
    auto lhs = bynaryOp->getOperand(0);
    if (auto extsi = lhs.getDefiningOp<arith::ExtSIOp>()) {
        lhs = extsi.getIn();
    }
    auto rhs = bynaryOp->getOperand(1);
    if (auto extsi = rhs.getDefiningOp<arith::ExtSIOp>()) {
        rhs = extsi.getIn();
    }

    // The two operands are block args (data) or constants. With
    // allowConstants a constant may also be width-cast in the body
    // (arith.truncf/extf of an in-body/outer constant or of a 0-d constant
    // tensor input) -- the importer decomposes f32 scalars over bf16 data
    // that way; traceToConstFloat/Int fold the cast at pattern time.
    auto isConstLike = [&](Value v) {
        return traceToConstFloat(op, v, SplatPolicy::SingleElement).has_value() ||
               traceToConstInt(op, v, SplatPolicy::SingleElement).has_value();
    };
    bool lhsOK =
        isa<BlockArgument>(lhs) ||
        (allowConstants && (isa<arith::ConstantOp>(lhs.getDefiningOp()) || isConstLike(lhs)));
    bool rhsOK =
        isa<BlockArgument>(rhs) ||
        (allowConstants && (isa<arith::ConstantOp>(rhs.getDefiningOp()) || isConstLike(rhs)));
    if (!(lhsOK && rhsOK)) {
        LLVM_DEBUG({
            llvm::dbgs() << "lhs is block arg: " << lhsOK << ", rhsOK is block arg: " << rhsOK
                         << ", constant allowed: " << allowConstants << "\n";
        });
        return {};
    }

    return bynaryOp;
}

Operation *getElementwiseUnaryOp(linalg::GenericOp op) {
    if (op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
        return {};

    auto yieldOp = dyn_cast<linalg::YieldOp>(op.getBody()->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1)
        return {};

    Operation *opInBody = yieldOp.getOperand(0).getDefiningOp();
    if (!opInBody || opInBody->getNumOperands() != 1)
        return {};

    auto input = opInBody->getOperand(0);
    if (!(isa<BlockArgument>(input) || isa<arith::ConstantOp>(input.getDefiningOp())))
        return {};

    return opInBody;
}

LogicalResult foldForwardDepthToSpace(
    linalg::TransposeOp transposeOp, PatternRewriter &rewriter,
    const std::optional<IntegerAttr> &maybeFuseGroupAttr
) {
    auto perm_values = transposeOp.getPermutation();

    const llvm::SmallVector<int64_t> d2s_dcr_perm{
        0, 1, 3, 2, 4, 5
    }; // Specific perm for DCR mode
       // Refer https://onnx.ai/onnx/operators/onnx__DepthToSpace.html
    const llvm::SmallVector<int64_t> d2s_crd_perm{
        0, 1, 4, 2, 5, 3
    }; // Specific perm for CRD mode
       // Refer https://onnx.ai/onnx/operators/onnx__DepthToSpace.html

    int d2s_mode = 0;
    if (perm_values == llvm::ArrayRef<int64_t>(d2s_dcr_perm)) {
        d2s_mode = 1;
    }
    if (perm_values == llvm::ArrayRef<int64_t>(d2s_crd_perm)) {
        d2s_mode = 2;
    }
    // Depth2Space necessary condition, either perm matches CRD or DCR perm
    if (!d2s_mode) {
        return rewriter.notifyMatchFailure(transposeOp, "Not DepthToSpace");
    }
    auto p_op = transposeOp.getOperand(0).getDefiningOp();
    if (!p_op) {
        return rewriter.notifyMatchFailure(transposeOp, "Not DepthToSpace");
    }

    auto expandOp = mlir::dyn_cast<tensor::ExpandShapeOp>(p_op); // Reshape Op
    if (!expandOp) {
        return rewriter.notifyMatchFailure(transposeOp, "Not DepthToSpace");
    }

    // Pattern for D2S CollapseShape after transpose.
    auto collapseOp = getSingleUser<tensor::CollapseShapeOp>(transposeOp->getResult(0));
    if (!collapseOp) {
        return rewriter.notifyMatchFailure(transposeOp, "Not DepthToSpace");
    }
    auto childShape = mlir::cast<RankedTensorType>(collapseOp.getResult().getType()).getShape();
    auto parentShape = mlir::cast<RankedTensorType>(expandOp.getResult().getType()).getShape();
    auto blockSize = childShape[1] / parentShape[1];
    if (blockSize != 2) {
        return rewriter.notifyMatchFailure(transposeOp, "Depth2space only supports blocksize of 2");
    }

    if (markOpFuseGroup(expandOp, rewriter, maybeFuseGroupAttr) &&
        markOpFuseGroup(collapseOp, rewriter, maybeFuseGroupAttr))
        return success();

    Type elementType =
        mlir::cast<RankedTensorType>(transposeOp.getOperand(0).getType()).getElementType();
    assert(elementType.isInteger() && "Only integer type supported");
    int dtype_size = elementType.getIntOrFloatBitWidth() / 8;
    const auto wram_width = 32 / dtype_size;
    const auto num_inputs = 2;

    auto d2s_input_type = Permutation::nhwc2nchw();
    auto d2s_output_type = d2s_input_type.reverse();

    // Create weights for the d2s interleaving operation
    auto d2s_weights = genD2SWeights(wram_width);
    auto d2s_enum_mode =
        d2s_mode == 1 ? torq_hl::DepthToSpaceModeEnum::DCR : torq_hl::DepthToSpaceModeEnum::CRD;

    auto d2sOp = torq_hl::DepthToSpaceOp::create(
        rewriter, transposeOp.getLoc(),
        transposeType(collapseOp.getResult().getType(), d2s_input_type),
        createInitTensorNCHW(collapseOp, rewriter), blockSize, d2s_enum_mode,
        createI8Const(
            rewriter, transposeOp, d2s_weights, llvm::ArrayRef<int64_t>{wram_width * num_inputs}
        ),
        transposeValue(expandOp.getOperand(0), d2s_input_type, transposeOp.getLoc(), rewriter)
    );
    auto targetOp =
        transposeValue(d2sOp.getOutput(), d2s_output_type, transposeOp.getLoc(), rewriter);
    collapseOp.replaceAllUsesWith(targetOp);
    rewriter.eraseOp(expandOp);
    rewriter.eraseOp(collapseOp);
    rewriter.replaceOp(transposeOp, targetOp);
    return success();
}

LogicalResult detectTableOp(
    linalg::GenericOp op, tensor::ExtractOp extract, Type inputElementType, bool &isTableOp,
    StringRef *reason
) {
    isTableOp = false;

    auto indices = extract.getIndices();
    if (indices.empty())
        return success();

    auto addOp = indices[0].getDefiningOp<arith::AddIOp>();
    if (!addOp)
        return success();

    isTableOp = true;

    if (!inputElementType.isInteger(8)) {
        if (reason)
            *reason = "Only i8 TableOp supported";
        return failure();
    }

    // If the LUT is i16 (from swish table fusion), defer to I16ExtractTableOpPattern.
    auto tableType = dyn_cast<RankedTensorType>(extract.getTensor().getType());
    if (tableType && !tableType.getElementType().isInteger(8)) {
        if (reason)
            *reason = "Table tensor is not i8; deferring to I16ExtractTableOpPattern";
        return failure();
    }

    auto indexCastOp = dyn_cast<arith::IndexCastOp>(op.getBody()->front());
    if (!indexCastOp) {
        if (reason)
            *reason = "Expected firstOp is a arith.indexCast op";
        return failure();
    }

    // One operand of addOp must be the indexCastOp result.
    Value indexCastResult = indexCastOp.getResult();
    if (indexCastResult != addOp.getLhs() && indexCastResult != addOp.getRhs()) {
        if (reason)
            *reason = "we expect one addOp operand from indexCastOp";
        return failure();
    }

    return success();
}

bool isConstantTableLookup(linalg::GenericOp op) {
    if (op.getNumDpsInputs() != 1 || op->getNumResults() != 1)
        return false;
    auto extract = op.getBody()->getTerminator()->getOperand(0).getDefiningOp<tensor::ExtractOp>();
    if (!extract || !extract.getTensor().getDefiningOp<arith::ConstantOp>())
        return false;
    Type inputElementType = cast<ShapedType>(op.getDpsInputs()[0].getType()).getElementType();
    bool isTableOp = false;
    return succeeded(detectTableOp(op, extract, inputElementType, isTableOp)) && isTableOp;
}

bool isRoundingRightShiftOp(linalg::GenericOp op, arith::ShRSIOp &shrsiOp1) {
    if (op.getNumDpsInputs() > 2 || op.getNumDpsInits() != 1) {
        return false;
    }

    // Get the yield op and its defining op
    auto *body = op.getBody();
    auto yieldOp = dyn_cast<linalg::YieldOp>(body->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1) {
        return false;
    }

    Value addVal = yieldOp.getOperand(0);
    auto addOp = addVal.getDefiningOp<arith::AddIOp>();
    if (!addOp) {
        return false;
    }

    shrsiOp1 = addOp.getLhs().getDefiningOp<arith::ShRSIOp>();
    if (!shrsiOp1) {
        return false;
    }

    auto extuiOp = addOp.getRhs().getDefiningOp<arith::ExtUIOp>();
    if (!extuiOp) {
        return false;
    }

    auto trunciOp = extuiOp.getIn().getDefiningOp<arith::TruncIOp>();
    if (!trunciOp) {
        if (auto andiOp = extuiOp.getIn().getDefiningOp<arith::AndIOp>()) {
            trunciOp = andiOp.getRhs().getDefiningOp<arith::TruncIOp>();
        }
        else if (auto selectOp = extuiOp.getIn().getDefiningOp<arith::SelectOp>()) {
            // select(cond, trunci, 0) or select(cond, 0, trunci) forms.
            // Guards the rounding bit so it's 0 when the shift amount is 0.
            Value trueVal = selectOp.getTrueValue();
            Value falseVal = selectOp.getFalseValue();
            if (matchPattern(falseVal, m_Zero())) {
                trunciOp = trueVal.getDefiningOp<arith::TruncIOp>();
            }
            else if (matchPattern(trueVal, m_Zero())) {
                trunciOp = falseVal.getDefiningOp<arith::TruncIOp>();
            }
        }
        if (!trunciOp) {
            return false;
        }
    }
    // check if trunciOp is actually a truncation to i1
    if (!trunciOp.getType().isInteger(1)) {
        return false;
    }

    auto shrsiOp2 = trunciOp.getIn().getDefiningOp<arith::ShRSIOp>();
    if (!shrsiOp2) {
        return false;
    }

    // check if shrisiOp1 and shrisiOp2 input is argument of the op
    auto shrsiOp1Input = shrsiOp1.getOperand(0);
    auto shrsiOp2input = shrsiOp2.getOperand(0);
    if (!isa<BlockArgument>(shrsiOp1Input) || !isa<BlockArgument>(shrsiOp2input)) {
        return false;
    }
    return true;
}

// Body shape (as tosa-to-linalg emits from tosa.table with i16 input):
//   shli(extsi(lut[i]), 7) + muli(subi(extsi(lut[i+1]), extsi(lut[i])), frac)
//   where frac = input & 127.
LogicalResult matchI16InterpolatedTable(linalg::GenericOp op, LinalgTableMatchInfo &info) {
    if (op.getInputs().size() != 1 || op.getResults().size() != 1)
        return failure();

    Value input = op.getInputs()[0];
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    if (!inputType || !inputType.getElementType().isInteger(16))
        return failure();

    auto outputType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
    if (!outputType || !outputType.getElementType().isInteger(32))
        return failure();

    // Lookup must be per-element; permuted/broadcast indexing breaks callers.
    for (AffineMap m : op.getIndexingMapsArray())
        if (!m.isIdentity())
            return failure();

    auto &block = op.getRegion().front();
    auto yieldOp = cast<linalg::YieldOp>(block.getTerminator());
    if (yieldOp.getValues().size() != 1)
        return failure();

    auto finalAdd = yieldOp.getValues()[0].getDefiningOp<arith::AddIOp>();
    if (!finalAdd)
        return failure();

    arith::ShLIOp shli = finalAdd.getLhs().getDefiningOp<arith::ShLIOp>();
    arith::MulIOp muli = finalAdd.getRhs().getDefiningOp<arith::MulIOp>();
    if (!shli || !muli) {
        shli = finalAdd.getRhs().getDefiningOp<arith::ShLIOp>();
        muli = finalAdd.getLhs().getDefiningOp<arith::MulIOp>();
    }
    if (!shli || !muli)
        return failure();

    if (APInt shAmt; !matchPattern(shli.getRhs(), m_ConstantInt(&shAmt)) || shAmt != 7)
        return failure();

    auto ext0 = shli.getLhs().getDefiningOp<arith::ExtSIOp>();
    if (!ext0)
        return failure();

    // muli = subi(slope) * fraction.
    arith::SubIOp subi;
    Value fracSide;
    if (auto s = muli.getLhs().getDefiningOp<arith::SubIOp>()) {
        subi = s;
        fracSide = muli.getRhs();
    }
    else if (auto s = muli.getRhs().getDefiningOp<arith::SubIOp>()) {
        subi = s;
        fracSide = muli.getLhs();
    }
    if (!subi)
        return failure();

    // fraction = input & 127 (lower 7 bits = interpolation step 2^7). Without
    // this check, any value reaching the slope multiply would pass.
    auto andi = fracSide.getDefiningOp<arith::AndIOp>();
    if (!andi)
        return failure();
    APInt mask;
    if (!matchPattern(andi.getRhs(), m_ConstantInt(&mask)) &&
        !matchPattern(andi.getLhs(), m_ConstantInt(&mask)))
        return failure();
    if (mask != 127)
        return failure();

    // slope = lut[i+1] - lut[i].
    auto extA = subi.getLhs().getDefiningOp<arith::ExtSIOp>();
    auto extB = subi.getRhs().getDefiningOp<arith::ExtSIOp>();
    if (!extA || !extB)
        return failure();
    if (extB != ext0)
        return failure();
    arith::ExtSIOp ext1 = extA;

    auto extract0 = ext0.getIn().getDefiningOp<tensor::ExtractOp>();
    auto extract1 = ext1.getIn().getDefiningOp<tensor::ExtractOp>();
    if (!extract0 || !extract1)
        return failure();
    if (extract0.getTensor() != extract1.getTensor())
        return failure();

    Value lutTensor = extract0.getTensor();
    auto lutType = dyn_cast<RankedTensorType>(lutTensor.getType());
    if (!lutType || lutType.getNumElements() != 513 || !lutType.getElementType().isInteger(16))
        return failure();

    auto lutConst = lutTensor.getDefiningOp<arith::ConstantOp>();
    if (!lutConst)
        return failure();
    auto lutAttr = dyn_cast<DenseIntElementsAttr>(lutConst.getValue());
    if (!lutAttr)
        return failure();

    info.input = input;
    info.lutData = lutAttr;
    return success();
}

bool isCollapseOrExpandShapeGeneric(Operation *op) {
    if (!isa<linalg::GenericOp>(op))
        return false;

    auto genericOp = dyn_cast<linalg::GenericOp>(op);

    if (genericOp.getNumDpsInputs() != 1 || genericOp.getNumDpsInits() != 1)
        return false;

    auto inType = cast<RankedTensorType>(genericOp.getDpsInputs()[0].getType());
    auto outType = cast<RankedTensorType>(genericOp.getDpsInits()[0].getType());
    if (!inType || !outType)
        return false;

    if (inType.getNumElements() != outType.getNumElements())
        return false;

    if (inType.getElementType() != outType.getElementType())
        return false;

    Region &region = genericOp.getRegion();

    if (!region.hasOneBlock())
        return false;

    Block &block = region.front();

    return block.getOperations().size() == 1 && mlir::isa<mlir::linalg::YieldOp>(block.front());
}

StringRef getCastOpName(Value input, Value output) {
    auto inputType = dyn_cast<RankedTensorType>(input.getType());
    auto outputType = dyn_cast<RankedTensorType>(output.getType());
    auto inputElementType = inputType.getElementType();
    auto outputElementType = outputType.getElementType();

    if ((inputElementType.isF32() || inputElementType.isBF16()) && outputElementType.isInteger()) {
        return "f2i";
    }
    else if ((inputElementType.isF32() || inputElementType.isBF16()) &&
             (outputElementType.isF32() || outputElementType.isBF16())) {
        return "f2f";
    }
    else if (inputElementType.isInteger() && outputElementType.isInteger()) {
        return "i2i";
    }
    else if (inputElementType.isInteger() &&
             (outputElementType.isF32() || outputElementType.isBF16())) {
        return "i2f";
    }

    return "";
}

bool getIntegerConstantValue(arith::ConstantOp constOp, int32_t *value) {
    if (!constOp || !value) {
        return false;
    }

    auto attr = constOp.getValue();
    if (!attr) {
        LLVM_DEBUG({ llvm::errs() << "constantOp has no attribute \n"; });
        return false;
    }

    int32_t data = 0;

    if (auto intAttr = dyn_cast_if_present<IntegerAttr>(attr)) {
        data = intAttr.getInt();
    }
    else if (auto denseAttr = dyn_cast<DenseIntElementsAttr>(attr)) {
        if (denseAttr.isSplat() || denseAttr.getNumElements() == 1) {
            data = (*denseAttr.begin()).getSExtValue();
        }
        else {
            LLVM_DEBUG({ llvm::errs() << "constant is not scalar \n"; });
            return false;
        }
    }
    else {
        LLVM_DEBUG({ llvm::errs() << "unsupported constant type \n"; });
        return false;
    }

    *value = data;

    return true;
}

// rescale op cannot work for floating point data type
// if create something from rescale scalar which means only works for integer type
Value create1DimTensorFromRescaleScalar(
    linalg::GenericOp srcOp, tosa::ApplyScaleOp applyScaleOp, ScaleInfo &scaleInfo,
    const Type &elementType, PatternRewriter &rewriter
) {
    // Fold the whole rescale generic (input zero-point, scale, output zero-point
    // and clamp) by recursively evaluating its constant def-use slice. Replaying
    // only the apply_scale by hand would drop the output zero-point and clamp.
    Value result = srcOp.getResults()[0];
    if (cast<RankedTensorType>(result.getType()).getElementType() != elementType) {
        return nullptr;
    }
    auto folded = computeArithConst(result, /*recursive=*/true, {});
    if (failed(folded)) {
        LLVM_DEBUG({ llvm::errs() << "rescale scalar fold: not a compile-time constant\n"; });
        return nullptr;
    }
    return *folded;
}

bool foldScalarRescale(
    Value &input, ScaleInfo &scaleInfo, const Type &elementType, PatternRewriter &rewriter
) {

    linalg::GenericOp rescaleOp = input.getDefiningOp<linalg::GenericOp>();

    if (!rescaleOp) {
        LLVM_DEBUG({ llvm::errs() << "Value input definingOp is not linalg.generic op\n"; });
        return false;
    }

    auto yieldOp = dyn_cast<linalg::YieldOp>(rescaleOp.getBody()->getTerminator());
    if (!yieldOp) {
        LLVM_DEBUG({ llvm::errs() << "There is no yield in linalg.generic body\n"; });
        return false;
    }

    auto yieldValues = yieldOp.getValues();
    if (yieldValues.size() != 1) {
        LLVM_DEBUG({ llvm::errs() << "Linalg.yield operand is not 1 \n"; });
        return false;
    }

    tosa::ApplyScaleOp applyScaleOp;
    applyScaleOp = yieldValues[0].getDefiningOp<tosa::ApplyScaleOp>();
    if (!applyScaleOp) {
        LLVM_DEBUG({ llvm::errs() << "apply scale op does not exist\n"; });
        return false;
    }
    auto output = create1DimTensorFromRescaleScalar(
        rescaleOp, applyScaleOp, scaleInfo, elementType, rewriter
    );

    if (output) {
        input = output;
        return true;
    }
    return false;
}

Value makeBitcast(
    linalg::LinalgOp srcOp, PatternRewriter &rewriter, RankedTensorType resultType, Value input
) {
    return torq_hl::BitcastOp::create(rewriter, srcOp.getLoc(), resultType, input);
}

static Value makeRescale16(
    linalg::GenericOp srcOp, PatternRewriter &rewriter, Value input, int32_t scaleFactor,
    int shiftFactor, int32_t inputZp = 0, int32_t outputZp = 0, bool inputUnsigned = false
) {

    auto outputType = dyn_cast<RankedTensorType>(input.getType());
    int8_t weight_data = 1;
    int32_t bias_data = -inputZp;
    std::vector<int8_t> weights = {weight_data};
    const std::vector<int32_t> bias = {bias_data};
    const std::vector<int32_t> scale = {scaleFactor};

    // make the rescale
    return torq_hl::FMAOp::create(
               rewriter, srcOp.getLoc(), outputType, createInitTensor(srcOp, rewriter, outputType),
               outputZp, std::numeric_limits<int16_t>::min(), std::numeric_limits<int16_t>::max(),
               shiftFactor, createI8Const(rewriter, srcOp, weights, llvm::ArrayRef<int64_t>{1}),
               createI32Const(rewriter, srcOp, interleave(bias, scale)), input, inputUnsigned
    )
        .getResult(0);
}

Value makeI16LUTFromVals(
    linalg::LinalgOp srcOp, PatternRewriter &rewriter, Value input, SmallVector<int32_t> values,
    int32_t scaleFactor, int shiftFactor, int32_t inputZp, int32_t outputZp, bool saturateI16
) {
    const std::vector<APInt> bias = {APInt(32, -inputZp, /*isSigned=*/true)};
    const std::vector<APInt> scale = {APInt(32, scaleFactor, /*isSigned=*/true)};
    Value packedTable = createI32Const(
        rewriter, srcOp, values, llvm::ArrayRef<int64_t>{static_cast<int64_t>(values.size())}
    );
    return syna::torq_hl::TableOp::create(
               rewriter, srcOp.getLoc(), dyn_cast<RankedTensorType>(input.getType()),
               createInitTensor(srcOp, rewriter, dyn_cast<RankedTensorType>(input.getType())),
               createIConst(rewriter, srcOp, interleave(bias, scale)), input, packedTable, nullptr,
               shiftFactor != 0 ? rewriter.getI32IntegerAttr(shiftFactor) : nullptr,
               outputZp != 0 ? rewriter.getI32IntegerAttr(outputZp) : nullptr,
               saturateI16 ? rewriter.getBoolAttr(true) : nullptr
    )
        .getResult(0);
}

SmallVector<int8_t> getBfloatReciprocalLutData() {
    // Magic base LUT: recip's mantissa correction, one entry per (i16 bit
    // pattern) % 128. See scripts/torch/bfloat16_softmax.py to reproduce.
    static const int8_t base128[128] = {
        (int8_t)-0x80, 0x7E, 0x7C, 0x7A, 0x78, 0x76, 0x75, 0x73, 0x71, 0x6F, 0x6D, 0x6C, 0x6A,
        0x68,          0x67, 0x65, 0x64, 0x62, 0x60, 0x5F, 0x5D, 0x5C, 0x5A, 0x59, 0x58, 0x56,
        0x55,          0x53, 0x52, 0x51, 0x4F, 0x4E, 0x4D, 0x4C, 0x4A, 0x49, 0x48, 0x47, 0x45,
        0x44,          0x43, 0x42, 0x41, 0x40, 0x3F, 0x3D, 0x3C, 0x3B, 0x3A, 0x39, 0x38, 0x37,
        0x36,          0x35, 0x34, 0x33, 0x32, 0x31, 0x30, 0x2F, 0x2E, 0x2D, 0x2C, 0x2C, 0x2B,
        0x2A,          0x29, 0x28, 0x27, 0x26, 0x25, 0x25, 0x24, 0x23, 0x22, 0x21, 0x21, 0x20,
        0x1F,          0x1E, 0x1E, 0x1D, 0x1C, 0x1B, 0x1B, 0x1A, 0x19, 0x18, 0x18, 0x17, 0x16,
        0x16,          0x15, 0x14, 0x14, 0x13, 0x12, 0x12, 0x11, 0x10, 0x10, 0x0F, 0x0E, 0x0E,
        0x0D,          0x0D, 0x0C, 0x0B, 0x0B, 0x0A, 0x0A, 0x09, 0x09, 0x08, 0x07, 0x07, 0x06,
        0x06,          0x05, 0x05, 0x04, 0x04, 0x03, 0x03, 0x02, 0x02, 0x01, 0x01
    };
    // naively, we would subtract the exponent, and compute the mantissa
    // directly from the base table.  However, to avoid needing to & away the
    // mantissa bits, leave them in the exponent calculation and subtract that
    // error from the mantissa LUT: lut[i] += i % 128 (wrapping i8).
    SmallVector<int8_t> lutData(256);
    for (int i = 0; i < 256; i++)
        lutData[i] = static_cast<int8_t>(base128[i % 128] + (i % 128));
    return lutData;
}

// 'a', 'b', 'c' correspond to those in scripts/bf16luts.py comments/prints
Value makeScaledLut(
    linalg::GenericOp srcOp, PatternRewriter &rewriter, Value input, int32_t aScaleFactor,
    int aShiftFactor, int32_t aInputZp, int32_t aOutputZp, SmallVector<int32_t> bValues,
    int32_t cScaleFactor, int cShiftFactor, int32_t cInputZp, int32_t cOutputZp, bool cInputUnsigned
) {
    auto inputType = cast<RankedTensorType>(input.getType());
    bool bitcast = inputType.getElementType().isBF16();
    if (bitcast)
        input = makeBitcast(
            srcOp, rewriter, RankedTensorType::get(inputType.getShape(), rewriter.getI16Type()),
            input
        );
    Value lookuped;
    if (cInputUnsigned) {
        // The table's P read path (ALU bypass) always reads the i16 input
        // signed, so the unsigned c rescale stays a separate torq_hl.fma.
        auto scaledInput = makeRescale16(
            srcOp, rewriter, input, cScaleFactor, cShiftFactor, cInputZp, cOutputZp, cInputUnsigned
        );
        lookuped = makeI16LUTFromVals(srcOp, rewriter, scaledInput, bValues);
    }
    else {
        lookuped = makeI16LUTFromVals(
            srcOp, rewriter, input, bValues, cScaleFactor, cShiftFactor, cInputZp, cOutputZp
        );
    }
    auto output =
        makeRescale16(srcOp, rewriter, lookuped, aScaleFactor, aShiftFactor, aInputZp, aOutputZp);
    if (bitcast)
        output = makeBitcast(srcOp, rewriter, inputType, output);
    return output;
}

Value makeSelect(
    linalg::GenericOp srcOp, PatternRewriter &rewriter, Value pred, Value ifTrue, Value ifFalse
) {
    auto resultType = dyn_cast<RankedTensorType>(ifTrue.getType());
    return torq_hl::SelectOp::create(
               rewriter, srcOp.getLoc(), resultType, createInitTensor(srcOp, rewriter, resultType),
               pred, ifTrue, ifFalse
    )
        .getOutput();
}

Value makeElementWiseBinary(
    linalg::GenericOp srcOp, PatternRewriter &rewriter, Value input0, Value input1,
    torq_hl::ElementwiseOpEnum opType
) {
    auto resultType = dyn_cast<RankedTensorType>(input0.getType());
    if (opType == torq_hl::ElementwiseOpEnum::GREATER)
        resultType = RankedTensorType::get(resultType.getShape(), rewriter.getI1Type());

    return torq_hl::ElementWiseBinaryOp::create(
               rewriter, srcOp.getLoc(), resultType, createInitTensor(srcOp, rewriter, resultType),
               opType, input0, input1, /*isUnsigned=*/false
    )
        .getOutput();
}

static bool isSingleTensorReductionOp(linalg::LinalgOp linalgOp) {
    // Keep only simple reductions that are safe to include in fusion clone:
    // one input, one init/output, projected-permutation indexing.
    if (linalgOp.getNumReductionLoops() == 0) {
        return false;
    }
    if (linalgOp.getNumDpsInits() != 1) {
        return false;
    }
    if (linalgOp.getNumDpsInputs() != 1) {
        return false;
    }
    if (!linalgOp.hasOnlyProjectedPermutations()) {
        return false;
    }

    return true;
}

static bool shouldInclude(Operation *op) {
    // Allow-list of ops that are considered fusible/supporting for bias/scale
    // extraction. Anything else becomes a traversal boundary.
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op)) {
        if (linalg::isElementwise(linalgOp)) {
            return true;
        }

        if (isSingleTensorReductionOp(linalgOp)) {
            return true;
        }

        if (isa<linalg::TransposeOp, linalg::FillOp>(op)) {
            return true;
        }

        return false;
    }

    // Rank-reducing slices that also drop elements (e.g. ConvTranspose 257 -> Slice
    // 256) must not be fused into the producer: the HW op keeps the full shape and
    // an unrealized_conversion_cast would be left behind.
    if (auto extractOp = dyn_cast<tensor::ExtractSliceOp>(op))
        return isVolumePreservingExtractSlice(extractOp);

    if (isa<tensor::CollapseShapeOp, tensor::ExpandShapeOp, tensor::EmptyOp>(op)) {
        return true;
    }

    if (isa<arith::ConstantOp>(op)) {
        return true;
    }

    if (isa<affine::AffineApplyOp>(op)) {
        return true;
    }

    return false;
}

// True when `operand` is derived purely from compile-time constants, uniform
// fills, and (when the anchor's filter shape is known) per-channel reductions
// of that filter: the fusible epilogue sources.  Elementwise and reduction
// generics qualify only when every one of their inputs does, so a term that
// mixes in any other runtime data (a sibling conv of a decomposed sum, a
// running accumulator, a residual/skip activation) fails the trace.  The
// quantized input-zero-point correction is a per-channel reduction of the
// (possibly runtime) filter, which is why the filter counts alongside
// constants.
static bool tracesToEpilogueSource(
    Value operand, std::optional<ArrayRef<int64_t>> filterShape,
    llvm::DenseMap<Value, bool> *memo = nullptr, int depth = 0
);

// Worker for tracesToEpilogueSource.  `memo` maps each value to the result of
// the first time it was traced: in a DAG the same value is reached more than
// once (a shared broadcast, a bias generic with a repeated input), and the
// second visit must reuse the first decision rather than reject it.
static bool tracesToEpilogueSourceWorker(
    Value operand, std::optional<ArrayRef<int64_t>> filterShape, llvm::DenseMap<Value, bool> *memo,
    int depth
) {
    if (depth > 12)
        return false;
    Operation *defOp = operand.getDefiningOp();
    if (!defOp)
        return false;
    if (isa<arith::ConstantOp, linalg::FillOp, tensor::EmptyOp>(defOp))
        return true;
    // The tile-fit probe's stand-in for a cut loop's tensor.empty init.
    if (auto loc = dyn_cast<NameLoc>(defOp->getLoc()))
        if (isa<bufferization::AllocTensorOp>(defOp) && loc.getName() == TORQ_PROBE_LOOP_INIT)
            return true;
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(defOp))
        // The result is the destination buffer with a region of the source
        // inserted: a constant pipeline only when both sides are.  A runtime
        // destination (a residual, an accumulator buffer) must not be counted
        // as a constant epilogue source.
        return tracesToEpilogueSource(insert.getSource(), filterShape, memo, depth + 1) &&
               tracesToEpilogueSource(insert.getDest(), filterShape, memo, depth + 1);
    if (isa<linalg::BroadcastOp, linalg::TransposeOp, tensor::ReshapeOp, tensor::ExpandShapeOp,
            tensor::CollapseShapeOp, tensor::ExtractSliceOp>(defOp))
        return tracesToEpilogueSource(defOp->getOperand(0), filterShape, memo, depth + 1);
    if (auto generic = dyn_cast<linalg::GenericOp>(defOp)) {
        if (generic.getNumDpsInputs() == 0)
            return false;
        // The input-zero-point correction: a per-channel reduction over the
        // anchor's filter (its input carries the filter's shape, however the
        // filter tensor itself is materialized).
        if (filterShape && isSingleTensorReductionOp(generic) && generic.getNumDpsInputs() == 1) {
            auto inType = dyn_cast<RankedTensorType>(generic.getDpsInputs()[0].getType());
            if (inType && inType.hasStaticShape() &&
                cast<RankedTensorType>(inType).getShape() == *filterShape)
                return true;
        }
        for (Value input : generic.getInputs())
            if (!tracesToEpilogueSource(input, filterShape, memo, depth + 1))
                return false;
        return true;
    }
    if (auto affine = dyn_cast<affine::AffineApplyOp>(defOp)) {
        for (Value src : affine.getOperands())
            if (!tracesToEpilogueSource(src, filterShape, memo, depth + 1))
                return false;
        return true;
    }
    // The input-zero-point correction inlined by the tiler: a per-chunk sum of
    // the anchor's filter built in an scf.for (marked TORQ_REDUCTION_TILING_LOOP)
    // into a [C, chunks] table, reduced back to [C] by a linalg.reduce, and
    // read per chunk through an extract_slice (peeled above).
    if (auto reduce = dyn_cast<linalg::ReduceOp>(defOp)) {
        if (reduce.getNumDpsInputs() != 1)
            return false;
        auto tableFor = reduce.getDpsInputs()[0].getDefiningOp<scf::ForOp>();
        return tableFor && tableFor->hasAttr("torq-reduction-tiling-loop");
    }
    if (auto forall = dyn_cast<scf::ForallOp>(defOp)) {
        Block &body = forall.getRegion().front();
        Region *bodyRegion = body.getParent();
        auto resolve = [&](Value in) -> Value {
            while (auto extract = in.getDefiningOp<tensor::ExtractSliceOp>())
                if (extract->getParentRegion() == bodyRegion)
                    in = extract.getSource();
                else
                    break;
            return in;
        };
        SmallVector<Value> externalInputs;
        bool hasCompute = false;
        for (Operation &op : body) {
            if (isa<tensor::ExtractSliceOp, tensor::EmptyOp, scf::YieldOp, scf::InParallelOp,
                    tensor::ParallelInsertSliceOp>(op))
                continue;
            auto generic = dyn_cast<linalg::GenericOp>(&op);
            if (!generic || !linalg::isElementwise(generic))
                return false;
            hasCompute = true;
            for (Value in : generic.getInputs()) {
                Value resolved = resolve(in);
                if (resolved.getParentRegion() == bodyRegion)
                    return false;
                externalInputs.push_back(resolved);
            }
        }
        // A partition loop without any elementwise compute just shuttles its
        // input (runtime data) into the buffer: not a constant pipeline.
        if (!hasCompute)
            return false;
        for (Value in : externalInputs)
            if (!tracesToEpilogueSource(in, filterShape, memo, depth + 1))
                return false;
        return true;
    }
    // The fit-check pipeline replaces scf.forall with an equivalent scf.for
    // (ReplaceForLoopsWithMidIteration), so the same channel partition loop
    // also arrives as an iter_args loop: one carried buffer, static bounds,
    // each iteration writing a disjoint slice (write-only partition).  Peel
    // to the body's data inputs; an accumulator loop reads the carried value
    // as data (read-modify-write) and is never peeled.
    if (auto forOp = dyn_cast<scf::ForOp>(defOp)) {
        if (forOp.getNumRegionIterArgs() != 1)
            return false;
        if (!forOp.getLowerBound().getDefiningOp<arith::ConstantOp>() ||
            !forOp.getUpperBound().getDefiningOp<arith::ConstantOp>() ||
            !forOp.getStep().getDefiningOp<arith::ConstantOp>())
            return false;
        Value carried = forOp.getRegionIterArgs()[0];
        Block &forBody = forOp.getBodyRegion().front();
        bool hasCompute = false;
        for (Operation &op : forBody) {
            if (isa<linalg::GenericOp>(op))
                hasCompute = true;
            if (auto generic = dyn_cast<linalg::GenericOp>(op)) {
                if (!linalg::isElementwise(generic))
                    return false;
                for (Value in : generic.getInputs()) {
                    Value v = in;
                    while (auto e = v.getDefiningOp<tensor::ExtractSliceOp>())
                        v = e.getSource();
                    if (v == carried)
                        return false;
                    if (!tracesToEpilogueSource(v, filterShape, memo, depth + 1))
                        return false;
                }
            }
            else if (auto nested = dyn_cast<scf::ForallOp>(op)) {
                for (Value r : nested->getResults())
                    if (!tracesToEpilogueSource(r, filterShape, memo, depth + 1))
                        return false;
                hasCompute = true;
            }
            else if (auto nested = dyn_cast<scf::ForOp>(op)) {
                for (Value r : nested->getResults())
                    if (!tracesToEpilogueSource(r, filterShape, memo, depth + 1))
                        return false;
                hasCompute = true;
            }
            else if (!isa<
                         tensor::ExtractSliceOp, tensor::InsertSliceOp, tensor::EmptyOp,
                         scf::YieldOp, scf::InParallelOp, tensor::ParallelInsertSliceOp,
                         arith::ConstantOp>(op))
                return false;
        }
        if (!hasCompute)
            return false;
        return true;
    }
    return false;
}

static bool tracesToEpilogueSource(
    Value operand, std::optional<ArrayRef<int64_t>> filterShape, llvm::DenseMap<Value, bool> *memo,
    int depth
) {
    if (memo) {
        if (auto it = memo->find(operand); it != memo->end())
            return it->second;
    }
    bool result = tracesToEpilogueSourceWorker(operand, filterShape, memo, depth);
    if (memo)
        (*memo)[operand] = result;
    return result;
}

// True when `operand` is the extracted input-zero-point correction sum: the
// per-channel sum of the anchor's filter arriving as a block argument of the
// enclosing region (the dispatch; the slicing plan extracts per-channel
// filter reductions out of the dispatch).  It is a legal epilogue source only
// in the strict correction form inside `generic`:
//   %m = muli %colsum, %scalar     (%scalar: scalar or rank-0 operand)
//   %r = addi/subi %chain, %m      (the chain value, and nothing else)
// A rank-1 i32 block argument used as bare data (a residual/skip activation)
// is runtime input and must keep stopping the walk.
static bool isExtractedColsumCorrection(
    linalg::GenericOp generic, Value operand, Value chain,
    std::optional<ArrayRef<int64_t>> filterShape
) {
    if (!isa<BlockArgument>(operand))
        return false;
    // Map the chain value to its body argument in `generic` (inputs precede
    // inits); the correction must combine the product with that argument.
    BlockArgument chainArg;
    bool chainFound = false;
    for (unsigned i = 0, e = generic.getNumDpsInputs(); i < e; ++i)
        if (generic.getInputs()[i] == chain) {
            chainArg = generic.getBody()->getArgument(i);
            chainFound = true;
            break;
        }
    if (!chainFound)
        return false;
    BlockArgument argBody;
    bool argFound = false;
    for (unsigned i = 0, e = generic.getNumDpsInputs(); i < e; ++i)
        if (generic.getInputs()[i] == operand) {
            argBody = generic.getBody()->getArgument(i);
            argFound = true;
            break;
        }
    if (!argFound)
        return false;
    auto ty = dyn_cast<RankedTensorType>(operand.getType());
    if (!ty || ty.getRank() != 1 || !ty.hasStaticShape() || !ty.getElementType().isInteger(32))
        return false;
    if (filterShape && filterShape->size() >= 1) {
        int64_t first = (*filterShape)[0];
        int64_t last = (*filterShape)[filterShape->size() - 1];
        if (ty.getShape()[0] != first && ty.getShape()[0] != last)
            return false;
    }
    for (auto &use : argBody.getUses()) {
        auto muli = dyn_cast<arith::MulIOp>(use.getOwner());
        if (!muli || muli->getParentOp() != generic.getOperation())
            return false;
        Value other = (muli.getLhs() == use.get()) ? muli.getRhs() : muli.getLhs();
        // A body argument is scalar-typed; the rank lives on the matching
        // operand.  The factor may be a scalar value or a rank-0 tensor, but
        // a higher-rank operand (e.g. an activation) makes the multiply
        // elementwise: runtime data, not a per-channel correction.
        if (auto oa = dyn_cast<BlockArgument>(other)) {
            if (auto opOperand = generic.getMatchingOpOperand(oa))
                if (auto ty = dyn_cast<RankedTensorType>(opOperand->get().getType()))
                    if (ty.getRank() != 0)
                        return false;
        }
        else if (auto cst = other.getDefiningOp<arith::ConstantOp>()) {
            if (auto dense = dyn_cast<DenseElementsAttr>(cst.getValue()))
                if (dense.getNumElements() > 1)
                    return false;
        }
        else {
            return false;
        }
        for (auto &mu : muli.getResult().getUses()) {
            auto add = dyn_cast<arith::AddIOp>(mu.getOwner());
            auto sub = dyn_cast<arith::SubIOp>(mu.getOwner());
            if (!add && !sub)
                return false;
            Value lhs = add ? add.getLhs() : sub.getLhs();
            Value rhs = add ? add.getRhs() : sub.getRhs();
            if (lhs != chainArg && rhs != chainArg)
                return false;
        }
    }
    return true;
}

// True when `generic` merges in, besides `value`, data that is not an
// epilogue source (see tracesToEpilogueSource): the fusion-plan walk must
// stop before such a merge so the plan never spans unrelated computations.
// tracesToEpilogueSource sees through the tile-and-fuse partition forms of a
// constant pipeline (extract/insert chains, channel-partitioned scf.forall
// and the scf.for iter_args form the fit-check pipeline rewrites them to),
// so a conv bias materialized that way still counts as an epilogue source,
// while runtime data (sibling conv outputs of a decomposed sum — possibly
// wrapped in a convert/transpose — residuals, carried accumulators as block
// arguments) does not.
static bool hasNonEpilogueOtherInput(
    linalg::GenericOp generic, Value value, std::optional<ArrayRef<int64_t>> filterShape
) {
    // The walk may fuse through a merge only when every input besides the
    // walked value is an epilogue source: a constant pipeline (constants,
    // fills, and the shape/broadcast ops over them — including a bias
    // broadcast tiled into channel-partitioned scf.forall/insert_slice
    // chains) or a per-channel reduction of the anchor's filter (the
    // quantized zero-point correction).  The strict extracted input-zero-
    // point correction, a rank-1 per-channel sum of the anchor's filter
    // consumed as sumW * scalar, is accepted even though it arrives as a
    // block argument.
    //
    // Any other runtime input stops the walk before the merge, so the merge
    // keeps its own task instead of spanning the anchor's plan: spanning it
    // would let createNewBias const-outline that input as the anchor's
    // per-channel bias, which mis-folds for
    // - a sibling conv/matmul output (a decomposed conv sum): right only
    //   when the sibling constant-folds, which it does under constant test
    //   inputs — the silent-corruption case;
    // - a residual/skip activation: wrong math, it is runtime data;
    // - a carried accumulator block argument (the slice program's running
    //   result): its first tile would be outlined as the anchor's "bias".
    //
    // The constant pipelines must be walked through rather than matched by
    // structure here: doing the latter changed the tile-and-fuse probe's
    // task counts and broke models the unconditional walk tiles fine
    // (efficientnet SE blocks).
    for (Value operand : generic.getInputs()) {
        if (operand == value)
            continue;
        if (isa<BlockArgument>(operand) &&
            isExtractedColsumCorrection(generic, operand, value, filterShape))
            continue;
        llvm::DenseMap<Value, bool> memo;
        if (!tracesToEpilogueSource(operand, filterShape, &memo))
            return true;
    }
    return false;
}

// The anchor op's filter shape, if any: the fusion-plan walk may trace
// epilogue terms through constants and per-channel reductions of the filter,
// but through no other runtime value.
static std::optional<ArrayRef<int64_t>> anchorFilterShape(Value value) {
    Operation *defOp = value.getDefiningOp();
    if (auto conv = dyn_cast_or_null<linalg::ConvolutionOpInterface>(defOp)) {
        auto ty = dyn_cast<RankedTensorType>(conv.filter().getType());
        if (ty && ty.hasStaticShape())
            return ty.getShape();
    }
    if (auto mm = dyn_cast_or_null<linalg::MatmulOp>(defOp)) {
        auto ty = dyn_cast<RankedTensorType>(mm.getInputs()[1].getType());
        if (ty && ty.hasStaticShape())
            return ty.getShape();
    }
    if (auto bmm = dyn_cast_or_null<linalg::BatchMatmulOp>(defOp)) {
        auto ty = dyn_cast<RankedTensorType>(bmm.getInputs()[1].getType());
        if (ty && ty.hasStaticShape())
            return ty.getShape();
    }
    return std::nullopt;
}

// The dim of the anchor result `value` that holds the output channels: the output channel of a
// conv, the channel of a depthwise conv or a pooling, the N dim of a matmul.
static std::optional<int64_t> anchorChannelDim(Value value) {
    auto linalgOp = value.getDefiningOp<linalg::LinalgOp>();
    if (!linalgOp || linalgOp.getNumDpsInits() != 1)
        return std::nullopt;
    AffineMap outputMap = linalgOp.getMatchingIndexingMap(linalgOp.getDpsInitOperand(0));
    auto outputDim = [&](unsigned loop) {
        return outputMap.getResultPosition(getAffineDimExpr(loop, value.getContext()));
    };
    SmallVector<unsigned> loops;
    if (linalg::isaConvolutionOpInterface(linalgOp)) {
        FailureOr<linalg::ConvolutionDimensions> dims = linalg::inferConvolutionDims(linalgOp);
        if (failed(dims))
            return std::nullopt;
        loops.append(dims->outputChannel.empty() ? dims->depth : dims->outputChannel);
        // A pooling has no filter channels: its channel loop is a batch loop, beside N.
        if (loops.empty())
            llvm::copy_if(dims->batch, std::back_inserter(loops), [&](unsigned loop) {
                return outputDim(loop) != 0;
            });
    }
    else if (linalg::isaContractionOpInterface(linalgOp)) {
        FailureOr<linalg::ContractionDimensions> dims = linalg::inferContractionDims(linalgOp);
        if (failed(dims))
            return std::nullopt;
        loops.append(dims->n);
    }
    if (loops.size() != 1)
        return std::nullopt;
    std::optional<unsigned> dim = outputDim(loops.front());
    return dim ? std::optional<int64_t>(*dim) : std::nullopt;
}

// The dim of the result of `consumer` that holds dim `channelDim` of its operand `value`, the
// chain value of the fusion walk; nullopt when the op merges the channels with other dims, drops
// them, or is an op this does not see through.
static std::optional<int64_t>
channelDimAfter(Operation *consumer, Value value, std::optional<int64_t> channelDim) {
    if (!channelDim)
        return std::nullopt;
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(consumer)) {
        if (linalgOp.getNumDpsInits() != 1)
            return std::nullopt;
        AffineMap outputMap = linalgOp.getMatchingIndexingMap(linalgOp.getDpsInitOperand(0));
        for (OpOperand *operand : linalgOp.getDpsInputOperands()) {
            AffineMap map = linalgOp.getMatchingIndexingMap(operand);
            if (operand->get() != value || *channelDim >= map.getNumResults())
                continue;
            std::optional<unsigned> dim = outputMap.getResultPosition(map.getResult(*channelDim));
            return dim ? std::optional<int64_t>(*dim) : std::nullopt;
        }
        return std::nullopt;
    }
    if (auto expand = dyn_cast<tensor::ExpandShapeOp>(consumer)) {
        // The channels go to the one dim of their group that isn't a unit dim.
        SmallVector<ReassociationIndices> groups = expand.getReassociationIndices();
        std::optional<int64_t> result;
        for (int64_t dim : groups[*channelDim]) {
            if (expand.getResultType().getDimSize(dim) == 1)
                continue;
            if (result)
                return std::nullopt;
            result = dim;
        }
        return result ? result : std::optional<int64_t>(groups[*channelDim].front());
    }
    if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(consumer)) {
        SmallVector<ReassociationIndices> groups = collapse.getReassociationIndices();
        for (auto [dim, group] : llvm::enumerate(groups)) {
            if (!llvm::is_contained(group, *channelDim))
                continue;
            bool otherDimsUnit = llvm::all_of(group, [&](int64_t srcDim) {
                return srcDim == *channelDim || collapse.getSrcType().getDimSize(srcDim) == 1;
            });
            return otherDimsUnit ? std::optional<int64_t>(dim) : std::nullopt;
        }
        return std::nullopt;
    }
    if (auto extract = dyn_cast<tensor::ExtractSliceOp>(consumer)) {
        llvm::SmallBitVector dropped = extract.getDroppedDims();
        if (dropped.test(*channelDim))
            return std::nullopt;
        int64_t dim = *channelDim;
        for (int64_t srcDim = 0; srcDim < *channelDim; ++srcDim)
            dim -= dropped.test(srcDim);
        return dim;
    }
    return std::nullopt;
}

// The loops an indexing map result reads.
static llvm::SmallBitVector loopsOf(AffineExpr expr, unsigned numLoops) {
    llvm::SmallBitVector loops(numLoops);
    expr.walk([&](AffineExpr e) {
        if (auto dimExpr = dyn_cast<AffineDimExpr>(e))
            loops.set(dimExpr.getPosition());
    });
    return loops;
}

// Marks the dims of `dims` along which a slice inserted at `offsets` with `sizes` doesn't cover
// the destination `shape`: the tensor differs there between the slice and the rest.
static void addPartitionedDims(
    llvm::SmallBitVector &dims, ArrayRef<int64_t> offsets, ArrayRef<int64_t> sizes,
    ArrayRef<int64_t> shape
) {
    for (auto [dim, size] : llvm::enumerate(shape))
        if (offsets[dim] != 0 || sizes[dim] != size)
            dims.set(dim);
}

// The dims of `value` along which its elements may differ, for a constant the fusion walk may
// fold into the anchor's bias (see tracesToEpilogueSource). A unit dim never differs; a value
// made by an op this does not see through may differ along all its other dims.
static llvm::SmallBitVector epilogueVaryingDims(Value value, int depth = 0) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type)
        return llvm::SmallBitVector(); // a scalar
    llvm::SmallBitVector nonUnit(type.getRank());
    for (auto [dim, size] : llvm::enumerate(type.getShape()))
        nonUnit[dim] = size != 1;
    Operation *defOp = value.getDefiningOp();
    if (!defOp || depth > 12)
        return nonUnit;
    llvm::SmallBitVector dims(type.getRank());
    if (auto constOp = dyn_cast<arith::ConstantOp>(defOp))
        return isa<SplatElementsAttr>(constOp.getValue()) ? dims : nonUnit;
    if (isa<tensor::EmptyOp>(defOp))
        return dims;
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(defOp)) {
        // A loop varies when the payload reads an operand that varies along a dim the loop
        // indexes, or queries the loop with linalg.index.
        unsigned numLoops = linalgOp.getNumLoops();
        llvm::SmallBitVector loops(numLoops);
        for (OpOperand &operand : linalgOp->getOpOperands()) {
            if (!linalgOp.payloadUsesValueFromOperand(&operand))
                continue;
            AffineMap map = linalgOp.getMatchingIndexingMap(&operand);
            llvm::SmallBitVector operandDims = epilogueVaryingDims(operand.get(), depth + 1);
            for (int dim : operandDims.set_bits())
                loops |= loopsOf(map.getResult(dim), numLoops);
        }
        linalgOp.getBlock()->walk([&](linalg::IndexOp index) { loops.set(index.getDim()); });
        AffineMap outputMap = linalgOp.getIndexingMapMatchingResult(cast<OpResult>(value));
        for (auto [dim, expr] : llvm::enumerate(outputMap.getResults()))
            dims[dim] = loopsOf(expr, numLoops).anyCommon(loops);
        return dims &= nonUnit;
    }
    if (auto expand = dyn_cast<tensor::ExpandShapeOp>(defOp)) {
        llvm::SmallBitVector srcDims = epilogueVaryingDims(expand.getSrc(), depth + 1);
        SmallVector<ReassociationIndices> groups = expand.getReassociationIndices();
        for (auto [srcDim, group] : llvm::enumerate(groups))
            for (int64_t dim : group)
                dims[dim] = srcDims.test(srcDim);
        return dims &= nonUnit;
    }
    if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(defOp)) {
        llvm::SmallBitVector srcDims = epilogueVaryingDims(collapse.getSrc(), depth + 1);
        SmallVector<ReassociationIndices> groups = collapse.getReassociationIndices();
        for (auto [dim, group] : llvm::enumerate(groups))
            dims[dim] = llvm::any_of(group, [&](int64_t srcDim) { return srcDims.test(srcDim); });
        return dims &= nonUnit;
    }
    if (auto extract = dyn_cast<tensor::ExtractSliceOp>(defOp)) {
        llvm::SmallBitVector srcDims = epilogueVaryingDims(extract.getSource(), depth + 1);
        llvm::SmallBitVector dropped = extract.getDroppedDims();
        int64_t dim = 0;
        for (int64_t srcDim = 0; srcDim < extract.getSourceType().getRank(); ++srcDim)
            if (!dropped.test(srcDim))
                dims[dim++] = srcDims.test(srcDim);
        return dims &= nonUnit;
    }
    if (auto insert = dyn_cast<tensor::InsertSliceOp>(defOp)) {
        if (insert.getSourceType().getRank() != type.getRank())
            return nonUnit;
        dims = epilogueVaryingDims(insert.getDest(), depth + 1);
        dims |= epilogueVaryingDims(insert.getSource(), depth + 1);
        addPartitionedDims(
            dims, insert.getStaticOffsets(), insert.getStaticSizes(), type.getShape()
        );
        return dims &= nonUnit;
    }
    if (auto forall = dyn_cast<scf::ForallOp>(defOp)) {
        // A result is its shared output with tiles inserted in parallel.
        unsigned resultNumber = cast<OpResult>(value).getResultNumber();
        dims = epilogueVaryingDims(forall.getOutputs()[resultNumber], depth + 1);
        BlockArgument sharedOut = forall.getRegionIterArgs()[resultNumber];
        for (Operation &op : forall.getTerminator().getYieldingOps()) {
            auto insert = dyn_cast<tensor::ParallelInsertSliceOp>(op);
            if (!insert || insert.getDest() != sharedOut)
                continue;
            if (insert.getSourceType().getRank() != type.getRank())
                return nonUnit;
            dims |= epilogueVaryingDims(insert.getSource(), depth + 1);
            addPartitionedDims(
                dims, insert.getStaticOffsets(), insert.getStaticSizes(), type.getShape()
            );
        }
        return dims &= nonUnit;
    }
    return nonUnit;
}

// True when the inputs of `linalgOp` besides the chain value `value` hold one value per channel
// (dim `channelDim` of `value`), and its payload queries no other loop with linalg.index. The
// group folds such a merge into the anchor's per-channel bias, which computeBias reads at index 0
// of every other dim: a term that differs along another dim (a positional term, the Add of a
// [1, C, H, W] or [W] constant, a residual) must stay out of the group. With no known channel
// dim, only terms that are the same everywhere fold.
static bool otherInputsArePerChannel(
    linalg::LinalgOp linalgOp, Value value, std::optional<int64_t> channelDim
) {
    std::optional<unsigned> channelLoop;
    for (OpOperand *operand : linalgOp.getDpsInputOperands()) {
        AffineMap map = linalgOp.getMatchingIndexingMap(operand);
        if (operand->get() != value || !channelDim || *channelDim >= map.getNumResults())
            continue;
        if (auto dimExpr = dyn_cast<AffineDimExpr>(map.getResult(*channelDim)))
            channelLoop = dimExpr.getPosition();
    }
    SmallVector<int64_t> loopRanges = linalgOp.getStaticLoopRanges();
    auto isPerChannel = [&](unsigned loop) { return loopRanges[loop] == 1 || loop == channelLoop; };
    for (OpOperand *operand : linalgOp.getDpsInputOperands()) {
        if (operand->get() == value)
            continue;
        AffineMap map = linalgOp.getMatchingIndexingMap(operand);
        llvm::SmallBitVector operandDims = epilogueVaryingDims(operand->get());
        for (int dim : operandDims.set_bits()) {
            llvm::SmallBitVector loops = loopsOf(map.getResult(dim), map.getNumDims());
            if (!llvm::all_of(loops.set_bits(), isPerChannel))
                return false;
        }
    }
    WalkResult walk = linalgOp.getBlock()->walk([&](linalg::IndexOp index) {
        return isPerChannel(index.getDim()) ? WalkResult::advance() : WalkResult::interrupt();
    });
    return !walk.wasInterrupted();
}

// Returns the single op that linearly consumes `value` in an elementwise
// chain, or nullptr when the value is dead or consumed non-linearly.
//
// A value consumed in-place by a linalg.generic (used as both a data input
// and its output accumulator, which yields two SSA uses from one op) counts
// as a single linear consumer.
static Operation *getLinearChainConsumer(Value value) {
    Operation *consumer = nullptr;
    for (Operation *user : value.getUsers()) {
        if (consumer && consumer != user) {
            return nullptr;
        }
        consumer = user;
    }
    if (!consumer) {
        return nullptr;
    }
    if (value.hasOneUse()) {
        return consumer;
    }
    unsigned consumerUses = 0;
    for (OpOperand &use : value.getUses()) {
        if (use.getOwner() == consumer) {
            consumerUses++;
        }
    }
    // The consumer's extra use is linear only when it consumes the value
    // in-place: once as a data input and once as its output accumulator.
    if (consumerUses != 2) {
        return nullptr;
    }
    auto generic = dyn_cast<linalg::GenericOp>(consumer);
    if (!generic) {
        return nullptr;
    }
    if (!llvm::is_contained(generic.getInputs(), value)) {
        return nullptr;
    }
    if (!llvm::is_contained(generic.getOutputs(), value)) {
        return nullptr;
    }
    return generic;
}

static FailureOr<Value> pickGroupResultInt8(Value value, Operation *stopBefore = nullptr) {
    // Follow the linear single-consumer chain forward until we hit an int
    // rescale/clamp boundary, which defines the terminal value for fusion
    // planning.  The walk stops before a generic that merges in anything but
    // constant epilogue terms or reductions of the anchor's filter, so the
    // plan never spans unrelated computations (a sibling conv of a decomposed
    // sum, a running accumulator, an activation).  When `stopBefore` is set,
    // the value feeding it is the terminal: the plan spans up to, but never
    // through, that op.
    std::optional<ArrayRef<int64_t>> filterShape = anchorFilterShape(value);
    while (true) {
        auto consumer = getLinearChainConsumer(value);
        if (!consumer) {
            if (value.use_empty()) {
                // Dead value: no terminal exists.
                return failure();
            }
            // Fan-out (a tiled conv result both inserted into a group buffer
            // and merged into an add): `value` is a valid terminal.  The plan
            // spans up to it and never crosses the branch into the other
            // consumers.
            return value;
        }
        if (stopBefore && consumer == stopBefore)
            return value;
        if (auto genericOp = dyn_cast<linalg::GenericOp>(consumer)) {
            if (hasNonEpilogueOtherInput(genericOp, value, filterShape))
                return value;
            value = genericOp.getResult(0);
            for (auto &op : genericOp.getRegion().getOps()) {
                if (isa<linalg::YieldOp>(op)) {
                    continue;
                }
                if (isa<tosa::ApplyScaleOp>(op) || isa<arith::TruncIOp>(op) ||
                    isa<arith::MaxSIOp>(op) || isa<arith::MinSIOp>(op)) {
                    // Found quantized rescale tail (apply_scale + clamp/trunc).
                    return value;
                }
            }
        }
        else if (shouldInclude(consumer)) {
            // Shape-only op: keep walking through the transformed value.
            value = consumer->getResult(0);
        }
        else {
            // Non-target user kind: current value is the best terminal point.
            return value;
        }
    }
    return value;
}

// True if `op` is a tensor.collapse_shape that only drops unit dims.
static bool isUnitDimCollapseOp(Operation *op) {
    auto collapseOp = dyn_cast<tensor::CollapseShapeOp>(op);
    return collapseOp && isUnitDimReshape(collapseOp);
}

// True if `value` is the result of a 1D conv or pool lifted to 2D: a unit-dim expand
// produces its image.
static bool isLifted1DConvResult(Value value) {
    auto linalgOp = value.getDefiningOp<linalg::LinalgOp>();
    if (!linalgOp || !linalg::isaConvolutionOpInterface(linalgOp))
        return false;
    auto expandOp = linalgOp.getDpsInputs()[0].getDefiningOp<tensor::ExpandShapeOp>();
    return expandOp && isUnitDimReshape(expandOp);
}

static bool isFusedF32ClampTruncf(linalg::GenericOp op);

// The float fusion folds every walked op except a clamp terminal into the bias: computeBias
// evaluates the chain at a zero anchor output, so the chain must be the anchor plus something
// independent of it. Only bias adds/subs and casts are; a clamp in the chain (e.g. a bf16
// ReLU/Clip, cmpf+select or maximumf/minimumf, ahead of the f32 output conversion), a scale or
// any other op would be erased with the group but represented nowhere.
static bool isFoldableIntoFloatBias(linalg::GenericOp op, Value chainInput) {
    if (op.getNumDpsInits() != 1)
        return false;
    // Values computed from the chain input; each must stay "chain input + independent term".
    llvm::SmallPtrSet<Value, 4> derived;
    for (OpOperand *in : op.getDpsInputOperands()) {
        if (in->get() == chainInput)
            derived.insert(op.getMatchingBlockArgument(in));
    }
    if (derived.empty())
        return false;
    for (Operation &bodyOp : op.getRegion().front().without_terminator()) {
        if (isa<arith::ConstantOp>(bodyOp))
            continue;
        bool lhs = bodyOp.getNumOperands() > 0 && derived.contains(bodyOp.getOperand(0));
        bool rhs = bodyOp.getNumOperands() > 1 && derived.contains(bodyOp.getOperand(1));
        if (isa<arith::ExtFOp, arith::TruncFOp>(bodyOp) ||
            (isa<arith::AddFOp>(bodyOp) && !(lhs && rhs)) || (isa<arith::SubFOp>(bodyOp) && !rhs)) {
            if (lhs || rhs)
                derived.insert(bodyOp.getResult(0));
            continue;
        }
        return false;
    }
    auto yield = cast<linalg::YieldOp>(op.getRegion().front().getTerminator());
    return yield.getNumOperands() == 1 && derived.contains(yield.getOperand(0));
}

static FailureOr<Value> pickGroupResultFloat(Value value, Operation *stopBefore = nullptr) {
    // Float fusion ends at a truncation or clamp generic. Shape/layout ops are
    // traversed speculatively while looking for that terminal. If the chain ends
    // first, or reaches a generic that merges in runtime data, fall back to the
    // last generic result so those ops stay outside the fuse group; when there is
    // no generic, the anchor remains the fallback. For a 1D conv or pool lifted to
    // 2D, the unit-dim collapses right after the fallback (the collapse back to 1D)
    // join the group: left out, the whole 2D result would be one buffer. A unit-dim
    // expand does not join: the conv lowering rebuilds a collapse of its result, not
    // an expand (e.g. [1,C,W] to [1,1,C,W] before a Slice). A generic
    // with an integer result (the quantize after a dequantized conv) is not a float
    // tail, even though it clamps: the group ends before it.
    std::optional<ArrayRef<int64_t>> filterShape = anchorFilterShape(value);
    const bool lifted1D = isLifted1DConvResult(value);
    // The dim of `value` that holds the channels, for the per-channel check of merged terms.
    std::optional<int64_t> channelDim = anchorChannelDim(value);
    Value fallbackResult = value;
    bool onlyUnitDimCollapses = lifted1D; // since fallbackResult
    while (true) {
        Operation *consumer = getLinearChainConsumer(value);
        if (!consumer) {
            if (value.use_empty())
                return failure();
            return fallbackResult;
        }
        if (stopBefore && consumer == stopBefore)
            return value;
        auto merge = dyn_cast<linalg::LinalgOp>(consumer);
        if (merge && !otherInputsArePerChannel(merge, value, channelDim))
            return fallbackResult;
        std::optional<int64_t> nextChannelDim = channelDimAfter(consumer, value, channelDim);
        if (auto genericOp = dyn_cast<linalg::GenericOp>(consumer)) {
            if (hasNonEpilogueOtherInput(genericOp, value, filterShape) ||
                !isa<FloatType>(getElementTypeOrSelf(genericOp.getResult(0))))
                return fallbackResult;
            if (!isFusedF32ClampTruncf(genericOp) && !isFoldableIntoFloatBias(genericOp, value)) {
                // Leave it to its own pattern: the group ends before it.
                return fallbackResult;
            }
            value = genericOp.getResult(0);
            fallbackResult = value;
            onlyUnitDimCollapses = lifted1D;
            for (Operation &bodyOp : genericOp.getRegion().getOps()) {
                if (isa<linalg::YieldOp>(bodyOp))
                    continue;
                if (isa<arith::TruncFOp, arith::MaximumFOp, arith::MinimumFOp>(bodyOp)) {
                    // Found float rescale tail (clamp/trunc boundary).
                    return value;
                }
            }
        }
        else if (shouldInclude(consumer)) {
            value = consumer->getResult(0);
            onlyUnitDimCollapses = onlyUnitDimCollapses && isUnitDimCollapseOp(consumer);
            if (onlyUnitDimCollapses)
                fallbackResult = value;
        }
        else {
            return fallbackResult;
        }
        channelDim = nextChannelDim;
    }
}

static FailureOr<Value> pickGroupResult(Value value, Operation *stopBefore = nullptr) {
    // Dispatch terminal-value selection by element type family.
    auto valueType = dyn_cast<ShapedType>(value.getType()).getElementType();
    if (valueType.isInteger()) {
        return pickGroupResultInt8(value, stopBefore);
    }
    if (valueType.isBF16() || valueType.isF32()) {
        return pickGroupResultFloat(value, stopBefore);
    }
    return failure();
}

// Support functions for fusion plan
static LogicalResult
computeGroup(Value value, Value groupResult, SmallVector<Operation *> &opsToGroup);

static bool isRescaleF32(Operation *op) {
    if (auto genericOp = dyn_cast<linalg::GenericOp>(op)) {
        for (auto &op : genericOp.getRegion().getOps()) {
            if (isa<arith::TruncFOp>(op) || isa<arith::MaximumFOp>(op) ||
                isa<arith::MinimumFOp>(op)) {
                return true;
            }
        }
    }
    return false;
}

static bool isRescaleInt(Operation *op) {
    if (auto genericOp = dyn_cast<linalg::GenericOp>(op)) {
        for (auto &op : genericOp.getRegion().getOps()) {
            if (isa<tosa::ApplyScaleOp>(op) || isa<arith::TruncIOp>(op) ||
                isa<arith::MaxSIOp>(op) || isa<arith::MinSIOp>(op)) {
                return true;
            }
        }
    }
    return false;
}

static bool isRescale(Operation *op) {
    auto shapedType = dyn_cast<ShapedType>(op->getResult(0).getType());
    if (!shapedType) {
        return false;
    }
    auto valueType = shapedType.getElementType();
    if (valueType.isInteger()) {
        return isRescaleInt(op);
    }
    if (valueType.isBF16() || valueType.isF32()) {
        return isRescaleF32(op);
    }
    return false;
}

static LogicalResult findPerChannelBiasDimsFromRescale(Operation *rescaleOp, int64_t &biasChDim) {
    // Heuristic: Look for tosa.apply_scale op in the rescale body, which may indicate per-channel
    // quantization axis
    auto applyScaleOps = rescaleOp->getRegion(0).getOps<tosa::ApplyScaleOp>();
    if (applyScaleOps.empty()) {
        LLVM_DEBUG(
            llvm::dbgs()
            << "[findPerChannelBiasDimsFromRescale] no tosa.apply_scale ops found -> failure\n"
        );
        return failure();
    }
    auto applyScaleOp = *applyScaleOps.begin();
    auto scale = applyScaleOp.getMultiplier();
    int argPos = 0;
    if (auto scaleBArg = mlir::dyn_cast<BlockArgument>(scale)) {
        scale = scaleBArg.getOwner()->getParentOp()->getOperand(scaleBArg.getArgNumber());
        argPos = scaleBArg.getArgNumber();
    }
    auto scaleType = dyn_cast<RankedTensorType>(scale.getType());

    // If the scale or multiplier is a 1D tensor, we can infer the bias channel from the iterator
    // indexing of the apply_scale op
    if (scaleType && scaleType.getRank() != 1) {
        LLVM_DEBUG(
            llvm::dbgs()
            << "[findPerChannelBiasDimsFromRescale] scale is not 1D tensor -> cannot infer bias "
               "channel dim -> failure\n"
        );
        return failure();
    }
    else if (!scaleType) {
        // A scalar multiplier (per-tensor quantization) says nothing about the channel dim.
        // Reading the indexing map of generic operand 0 would pick the data input's first dim.
        LLVM_DEBUG(
            llvm::dbgs() << "[findPerChannelBiasDimsFromRescale] scale is a scalar -> cannot "
                            "infer bias channel dim -> failure\n"
        );
        return failure();
    }

    auto indexingMaps = applyScaleOp->getParentOfType<linalg::GenericOp>().getIndexingMapsArray();
    auto dimExprs = indexingMaps[argPos].getResults();
    auto dimExpr = cast<AffineDimExpr>(dimExprs[0]);
    biasChDim = dimExpr.getPosition();
    LLVM_DEBUG(
        llvm::dbgs() << "[findPerChannelBiasDimsFromRescale] found biasChDim=" << biasChDim
                     << " -> success\n"
    );
    return success();
}

static LogicalResult
findPerChannelBiasDimsFromBroadcast(FusionPlan &fusionPlan, int64_t &biasChDim) {

    // Heuristic: Look for linalg.generic ops which are not in candidates and have broadcast
    // semantics, which may indicate channel bias expanded to the full dimension of the input
    for (auto op : fusionPlan.neededOps) {
        LLVM_DEBUG(llvm::dbgs() << "[findPerChannelBiasDimsFromBroadcast] checking op: ";
                   op->print(llvm::dbgs()); llvm::dbgs() << "\n";);
        if (isRescale(op)) {
            LLVM_DEBUG(llvm::dbgs()
                           << "[findPerChannelBiasDimsFromBroadcast] skipping rescale op: ";
                       op->print(llvm::dbgs()); llvm::dbgs() << "\n";);
            continue;
        }
        if (auto bcast = dyn_cast<linalg::BroadcastOp>(op)) {
            auto bcastDims = bcast.getDimensions();
            auto bcastType = cast<RankedTensorType>(bcast.getType(0));
            for (int i = 0; i < bcastType.getRank(); i++) {
                if (!llvm::is_contained(bcastDims, i)) {
                    biasChDim = i;
                    fusionPlan.channelDimOp = op;
                    LLVM_DEBUG(
                        llvm::dbgs() << "[findPerChannelBiasDimsFromBroadcast] found biasChDim="
                                     << biasChDim << " from linalg.broadcast -> success\n"
                    );
                    return success();
                }
            }
            return failure();
        }
        auto genericOp = dyn_cast<linalg::GenericOp>(op);
        if (!genericOp) {
            LLVM_DEBUG(
                llvm::dbgs() << "[findPerChannelBiasDimsFromBroadcast] op is not a linalg.generic, "
                                "skipping\n"
            );
            continue;
        }
        auto bcastDims = isaBroadcastOpInterface(genericOp);
        if (!bcastDims) {
            // An elementwise op can read the bias unbroadcast, e.g. 1xC through (0, d1).
            std::optional<int64_t> operandChDim;
            bool ambiguous = false;
            for (OpOperand *operand : genericOp.getDpsInputOperands()) {
                AffineMap map = genericOp.getMatchingIndexingMap(operand);
                auto type = dyn_cast<RankedTensorType>(operand->get().getType());
                if (!type || map.isIdentity() || map.getNumResults() != type.getRank())
                    continue;
                SmallVector<int64_t> dims;
                bool valid = true;
                for (auto [i, expr] : llvm::enumerate(map.getResults())) {
                    if (auto dim = dyn_cast<AffineDimExpr>(expr)) {
                        if (type.getDimSize(i) != 1)
                            dims.push_back(dim.getPosition());
                    }
                    else if (!isa<AffineConstantExpr>(expr) ||
                             cast<AffineConstantExpr>(expr).getValue() != 0) {
                        valid = false;
                    }
                }
                if (!valid || dims.size() != 1)
                    continue;
                ambiguous |= operandChDim && *operandChDim != dims[0];
                operandChDim = dims[0];
            }
            if (operandChDim && !ambiguous) {
                biasChDim = *operandChDim;
                fusionPlan.channelDimOp = op;
                LLVM_DEBUG(
                    llvm::dbgs() << "[findPerChannelBiasDimsFromBroadcast] found biasChDim="
                                 << biasChDim << " from a broadcast operand map -> success\n"
                );
                return success();
            }
            LLVM_DEBUG(
                llvm::dbgs() << "[findPerChannelBiasDimsFromBroadcast] op is not a "
                                "broadcast op, skipping\n"
            );
            continue;
        }
        LLVM_DEBUG({
            llvm::dbgs() << "[findPerChannelBiasDimsFromBroadcast] broadcast dims: [";
            for (auto d : *bcastDims)
                llvm::dbgs() << d << " ";
            llvm::dbgs() << "]\n";
        });
        llvm::SmallVector<int64_t> nonBcastDims;
        // Identify dims not involved in broadcasting (i.e. potential bias channel dim)
        for (int i = 0; i < genericOp.getNumLoops(); i++) {
            if (!llvm::is_contained(*bcastDims, i)) {
                nonBcastDims.push_back(i);
            }
        }
        LLVM_DEBUG({
            llvm::dbgs() << "[findPerChannelBiasDimsFromBroadcast] non-broadcast dims: [";
            for (auto d : nonBcastDims)
                llvm::dbgs() << d << " ";
            llvm::dbgs() << "]\n";
        });
        if (nonBcastDims.size() == 1) {
            biasChDim = nonBcastDims[0];
            fusionPlan.channelDimOp = op;
            LLVM_DEBUG(
                llvm::dbgs() << "[findPerChannelBiasDimsFromBroadcast] found biasChDim="
                             << biasChDim << " -> success\n"
            );
            return success();
        }
        // TODO if the bias channel is ambiguously broadcast like a single value is
        // broadcasted to all dims then we need to handle that case as well, for now we skip
        // it since it's less likely to be correct to pick any particular dim as the bias
        // channel
        LLVM_DEBUG(
            llvm::dbgs() << "[findPerChannelBiasDimsFromBroadcast] all dims are broadcast, "
                            "no bias channel dim -> skipping\n"
        );
    }
    return failure();
}

static LogicalResult findPerChannelBiasDims(FusionPlan &fusionPlan, int64_t &biasChDim) {
    // Hueristic: Look for evidence of per-channel bias in the fusion plan, either from rescale ops
    // or broadcast patterns, and infer the bias channel dimension if possible. If we find a rescale
    // op, we prioritize the bias channel dim inferred from its apply_scale pattern, as it is more
    // directly tied to quantization semantics. If not, we look for broadcast patterns in
    // linalg.generic ops as a secondary signal.
    LLVM_DEBUG(llvm::dbgs() << "[findPerChannelBiasDims] starting\n");
    biasChDim = -1;
    auto finalOpV = fusionPlan.getFusedOutput();
    bool foundRescale = isRescale(finalOpV.getDefiningOp());
    if (foundRescale) {
        auto foundBiasChDimFromRescale =
            findPerChannelBiasDimsFromRescale(finalOpV.getDefiningOp(), biasChDim);
        if (succeeded(foundBiasChDimFromRescale)) {
            LLVM_DEBUG(
                llvm::dbgs() << "[findPerChannelBiasDims] using rescale-derived biasChDim="
                             << biasChDim << " -> success\n"
            );
            return success();
        }
    }
    auto foundBiasChDimFromBcast = findPerChannelBiasDimsFromBroadcast(fusionPlan, biasChDim);
    if (succeeded(foundBiasChDimFromBcast)) {
        LLVM_DEBUG(
            llvm::dbgs() << "[findPerChannelBiasDims] using broadcast-derived biasChDim="
                         << biasChDim << " -> success\n"
        );
        return success();
    }
    LLVM_DEBUG(llvm::dbgs() << "[findPerChannelBiasDims] all heuristics exhausted -> failure\n");
    return failure();
}

static FailureOr<FusionPlan> createFusionPlan(
    Value value, std::optional<int64_t> knownChannelDim, Operation *stopBefore = nullptr
) {
    // Build a backward fusion plan rooted at `value`.
    // The plan captures operations between `value` (anchor) and a selected terminal
    // result (`groupResult`) that are eligible for cloning/folding later.
    // When `stopBefore` is set, the terminal is the value feeding `stopBefore`
    // (the plan spans up to, but never through, that op).
    FusionPlan fusionPlan;
    auto valueType = dyn_cast<ShapedType>(value.getType());
    if (!valueType) {
        LLVM_DEBUG({ llvm::errs() << "matching error value is not a ShapedType!\n"; });
        return failure();
    }

    // Choose the final op/value of the fusible chain (typically at the end of
    // elementwise/rescale/clamp sequence).
    auto groupResult = pickGroupResult(value, stopBefore);
    if (failed(groupResult)) {
        LLVM_DEBUG({ llvm::dbgs() << "pickGroupResult FAILED\n"; });
        return failure();
    }

    // Walk backward from groupResult toward anchor and collect only supported ops.
    SmallVector<Operation *> opsToGroup;
    if (failed(computeGroup(value, *groupResult, opsToGroup))) {
        LLVM_DEBUG({ llvm::dbgs() << "computeGroup FAILED\n"; });
        return failure();
    }

    // Persist the computed plan for downstream bias/scale extraction utilities.
    fusionPlan.anchor = value.getDefiningOp();
    fusionPlan.neededOps.insert(fusionPlan.neededOps.end(), opsToGroup.begin(), opsToGroup.end());
    for (auto op : fusionPlan.neededOps) {
        LLVM_DEBUG({
            llvm::dbgs() << "createFusionPlan neededOp: ";
            op->print(llvm::dbgs());
            llvm::dbgs() << "\n";
        });
    }

    auto op = fusionPlan.anchor;
    if (fusionPlan.isFusable()) {
        do {
            op = *op->getUsers().begin();
            if (isa<tensor::ExpandShapeOp>(op)) {
                fusionPlan.includedExpandShape = op;
            }
            if (isa<linalg::TransposeOp>(op)) {
                fusionPlan.includedTranspose = op;
            }
            if (isa<tensor::CollapseShapeOp>(op)) {
                fusionPlan.includedCollapseShape = op;
            }
        } while (op->getResult(0) != *groupResult);
    }
    if (knownChannelDim.has_value()) {
        fusionPlan.channelDim = *knownChannelDim;
        LLVM_DEBUG(
            llvm::dbgs() << "createFusionPlan using provided channelDim: " << fusionPlan.channelDim
                         << "\n"
        );
    }
    else {
        int64_t biasChDim;
        if (succeeded(findPerChannelBiasDims(fusionPlan, biasChDim))) {
            fusionPlan.channelDim = biasChDim;
        }
        else if (!isRescale(groupResult->getDefiningOp())) {
            // The channel dim doesn't matter here since NCHW and NHWC behaves same for non bias
            // cases
            return failure();
        }
        else {
            fusionPlan.channelDim = -1; // -1 indicates that we couldn't find a bias channel dim,
                                        // but we still want to proceed with the fusion plan
            LLVM_DEBUG(
                llvm::dbgs() << "createFusionPlan could not find bias channel dim, setting to -1\n"
            );
        }
    }

    return fusionPlan;
}

FailureOr<FusionPlan> buildFusionPlanAndRebindOutput(
    Value &value, std::optional<int64_t> knownChannelDim, Operation *stopBefore
) {
    auto plan = createFusionPlan(value, knownChannelDim, stopBefore);
    if (failed(plan)) {
        return failure();
    }
    // Update the output to be the selected group result for downstream use.
    value = plan->getFusedOutput();
    return *plan;
}

static LogicalResult
computeGroup(Value anchor, Value groupResult, SmallVector<Operation *> &opsToGroup) {
    // Backward traversal from the chosen terminal result to collect the minimal
    // connected subgraph needed to compute bias/scale relative to `anchor`.
    llvm::SmallVector<Value, 8> worklist;
    worklist.push_back(groupResult);
    llvm::SmallPtrSet<Operation *, 8> visited;

    while (!worklist.empty()) {
        Value v = worklist.pop_back_val();
        Operation *defOp = v.getDefiningOp();
        if (!defOp || visited.contains(defOp)) {
            continue;
        }
        if (v.getParentRegion() != anchor.getParentRegion()) {
            // Do not cross region boundaries (e.g. nested control-flow regions).
            continue;
        }
        visited.insert(defOp);

        // Stop expansion through non-allowlisted ops (except anchor itself).
        if (v != anchor && !shouldInclude(defOp)) {
            continue;
        }
        if (v == anchor) {
            // Anchor is handled as external root; no need to include it in neededOps.
            continue;
        }
        // Insert at front so producer ordering is closer to topological order.
        opsToGroup.insert(opsToGroup.begin(), defOp);

        for (Value input : defOp->getOperands()) {
            worklist.push_back(input);
        }
    }
    // opsToGroup.insert(opsToGroup.begin(), anchor.getDefiningOp());
    LLVM_DEBUG({
        llvm::dbgs() << "computeGroup opsToGroup:\n";
        for (auto op : opsToGroup) {
            op->print(llvm::dbgs());
            llvm::dbgs() << "\n";
        }
    });

    // Sort the ops by their order in the block to ensure correct cloning order later
    LLVM_DEBUG({
        llvm::dbgs() << "computeGroup before sort opsToGroup:\n";
        for (auto op : opsToGroup) {
            op->print(llvm::dbgs(), OpPrintingFlags().printGenericOpForm());
            llvm::dbgs() << "\n";
        }
    });
    std::sort(opsToGroup.begin(), opsToGroup.end(), [](Operation *a, Operation *b) {
        return a->isBeforeInBlock(b);
    });
    LLVM_DEBUG({
        llvm::dbgs() << "computeGroup after sort opsToGroup:\n";
        for (auto op : opsToGroup) {
            op->print(llvm::dbgs(), OpPrintingFlags().printGenericOpForm());
            llvm::dbgs() << "\n";
        }
    });
    return success();
}

static FailureOr<Value> getWeightZp(Value bias, OpBuilder &builder) {
    auto biasOp = dyn_cast_if_present<linalg::GenericOp>(bias.getDefiningOp());
    if (!biasOp) {
        return failure();
    }
    if (biasOp.getNumOperands() < 4) {
        return failure();
    }

    // Get the first Op from start of biasOp block
    auto &region = biasOp.getRegion();
    auto &block = region.front();
    auto firstOp = block.getOperations().begin();

    auto weightZpOp = firstOp->getOperand(1).getDefiningOp();
    if (auto constOp = dyn_cast<arith::ConstantOp>(weightZpOp)) {
        auto constType = dyn_cast<RankedTensorType>(constOp.getType());
        if (!constType) {
            OpBuilder::InsertionGuard guard(builder);
            builder.setInsertionPointAfter(constOp);
            auto ty = dyn_cast<IntegerType>(constOp.getType());
            SmallVector<int64_t> newShape{1};
            auto newTy = RankedTensorType::get(newShape, builder.getIntegerType(ty.getWidth()));
            auto emTensor =
                tensor::EmptyOp::create(
                    builder, biasOp.getLoc(), ArrayRef<int64_t>{newShape}, newTy.getElementType()
                )
                    .getResult();
            auto zeroOp =
                linalg::FillOp::create(builder, bias.getLoc(), constOp.getResult(), emTensor);
            return zeroOp.getResult(0);
        }
    }
    return weightZpOp->getResult(0);
}

static Value postProcessBias(Value bias, OpBuilder &builder) {
    // This rewrite targets the specific fused-bias form that carries extra operands.
    // Leave simpler generics unchanged.
    auto biasOp = dyn_cast_if_present<linalg::GenericOp>(bias.getDefiningOp());
    if (!biasOp) {
        // Nothing to normalize when bias is not produced by linalg.generic.
        return bias;
    }
    if (biasOp->getNumOperands() < 4) {
        // Extra operands are the weight zero point tensors
        return bias;
    }

    OpBuilder::InsertionGuard guard(builder);
    builder.setInsertionPoint(biasOp);
    assert(biasOp->getNumOperands() < 5 && "Bias op with greater than 4 operands is not expected");
    // Operand#1 is the weight zero point, we explicitly neutralize to zero
    auto operand = biasOp.getOperand(1);

    auto opTy = mlir::dyn_cast<ShapedType>(operand.getType());

    auto zeroAttr = DenseElementsAttr::get(opTy, builder.getZeroAttr(opTy.getElementType()));
    auto zeroConst = arith::ConstantOp::create(builder, biasOp->getLoc(), opTy, zeroAttr);

    biasOp->setOperand(1, zeroConst);

    return biasOp->getResult(0);
}

static FailureOr<Value> createNewBias(
    FusionPlan &fusionPlan, OpBuilder &builder, llvm::SmallVectorImpl<Operation *> &opsToDelete,
    std::optional<Value> &optionalWeightZp
) {
    if (fusionPlan.isFusable() == false) {
        LLVM_DEBUG(llvm::dbgs() << "createNewBias: fusionPlan is not fusable -> failure\n");
        return failure();
    }
    // Builds a per-channel bias tensor from a fusion plan by cloning the relevant
    // subgraph, optionally extracting weight zero-point information, normalizing
    // shape (including inverse collapse when needed), and reducing non-channel
    // dimensions into a 1D bias vector with appropriate accumulator type handling.
    int endIdx = fusionPlan.neededOps.size() - 1;
    if (!isRescale(fusionPlan.neededOps.back())) {
        // If the tail op is not a rescale/clamp stage, include the full fusion range.
        // This usually happens in BF16 cases where there is no rescale after anchor op
        endIdx = fusionPlan.neededOps.size();
    }
    auto bias =
        createClonedBlock(builder, fusionPlan, fusionPlan.neededOps, 0, endIdx, opsToDelete);

    if (!bias) {
        // Fallback: no cloneable bias-producing chain was found.
        // Materialize a zero 1D bias over the channel dimension.
        return failure();
    }
    auto maybeWeightZp = getWeightZp(bias, builder);
    if (succeeded(maybeWeightZp)) {
        // Thread optional weight zero-point back to caller for downstream quant handling.
        optionalWeightZp = *maybeWeightZp;
    }
    // Canonicalize bias clone shape/operands before reduction. Currently weight zero-point is
    // neutralized
    bias = postProcessBias(bias, builder);

    LLVM_DEBUG({
        llvm::dbgs() << "computeBias: Ops to Delete:\n";
        for (auto op : opsToDelete) {
            op->print(llvm::dbgs(), OpPrintingFlags().printGenericOpForm());
            llvm::dbgs() << "\n";
        }
    });
    fusionPlan.opsToFuse.insert(fusionPlan.opsToFuse.end(), opsToDelete.begin(), opsToDelete.end());
    return bias;
}

FailureOr<Value>
computeBias(FusionPlan &fusionPlan, int biasChDim, std::optional<Value> &optionalWeightZp) {
    LLVM_DEBUG({ llvm::dbgs() << "computeBias: biasChDim=" << biasChDim << "\n"; });
    auto firstOp = fusionPlan.anchor;
    auto loc = firstOp->getLoc();

    auto parentRegion = fusionPlan.anchor->getParentRegion();
    auto owner = parentRegion->getParentOp();
    OpBuilder builder(owner->getContext());
    SmallVector<Operation *, 8> opsToDelete;

    OpBuilder::InsertionGuard g(builder);
    // Clone the bias chain right before the group's terminal op. Every chain
    // member sits before that op, so operands the clones keep from the original
    // IR (traversal boundaries such as tiled extract_slices) are all defined by
    // then. Cloning at the anchor breaks dominance when such an operand is
    // defined between the anchor and the terminal op.
    builder.setInsertionPoint(fusionPlan.getFusedOutput().getDefiningOp());
    auto maybeBias = createNewBias(fusionPlan, builder, opsToDelete, optionalWeightZp);
    if (failed(maybeBias)) {
        return failure();
    }

    Value bias = *maybeBias;
    auto biasTy = dyn_cast<ShapedType>(bias.getType());
    if (!biasTy || biasChDim < 0 || biasChDim >= biasTy.getRank())
        return failure();

    // All non-channel dims will be collapsed to produce a 1D per-channel bias.
    SmallVector<int64_t> outputShape{biasTy.getShape()[biasChDim]};

    Type biasElTy = biasTy.getElementType();
    Type torqBiasTy = biasElTy.isFloat() ? (Type)builder.getF32Type() : (Type)builder.getI32Type();

    // Rank-reducing slice: fix index 0 on all non-channel dims (values are uniform there).
    SmallVector<OpFoldResult> offsets(biasTy.getRank(), builder.getIndexAttr(0));
    SmallVector<OpFoldResult> sizes(biasTy.getRank(), builder.getIndexAttr(1));
    SmallVector<OpFoldResult> strides(biasTy.getRank(), builder.getIndexAttr(1));
    sizes[biasChDim] = builder.getIndexAttr(outputShape[0]);

    bias = tensor::ExtractSliceOp::create(
               builder, loc, RankedTensorType::get(outputShape, biasElTy), bias, offsets, sizes,
               strides
    )
               .getResult();

    // Cast element type to the accumulator type used by the hardware (f32 or i32).
    if (biasElTy != torqBiasTy) {
        auto castTy = RankedTensorType::get(outputShape, torqBiasTy);
        auto initTensor =
            tensor::EmptyOp::create(builder, loc, ArrayRef<int64_t>(outputShape), torqBiasTy)
                .getResult();
        AffineMap identityMap = builder.getMultiDimIdentityMap(1);
        auto genericOp = linalg::GenericOp::create(
            builder, loc, TypeRange{castTy}, ValueRange{bias}, ValueRange{initTensor},
            ArrayRef<AffineMap>{identityMap, identityMap},
            SmallVector<utils::IteratorType, 1>{utils::IteratorType::parallel},
            [&](OpBuilder &b, Location nestedLoc, ValueRange args) {
                Value castResult;
                if (biasElTy.isFloat())
                    castResult = arith::ExtFOp::create(b, nestedLoc, torqBiasTy, args[0], nullptr)
                                     .getResult();
                else if (biasElTy.isInteger(64))
                    // Warning: assumes 64-bit bias values fit in 32 bits
                    castResult =
                        arith::TruncIOp::create(b, nestedLoc, torqBiasTy, args[0]).getResult();
                else
                    castResult =
                        arith::ExtSIOp::create(b, nestedLoc, torqBiasTy, args[0]).getResult();
                linalg::YieldOp::create(b, nestedLoc, ArrayRef<Value>{castResult});
            }
        );
        bias = genericOp.getResult(0);
    }

    IRRewriter irRewriter(builder.getContext());
    bias = createCompileTimeConstOp(bias.getDefiningOp(), irRewriter).value_or(bias);
    return bias;
}

static mlir::FailureOr<Value>
modifyMulValue(Value mul, Value biasScale, Operation *lastOp, OpBuilder &builder) {
    auto bTy = mlir::dyn_cast<ShapedType>(biasScale.getType());
    auto mulTy = mul.getType();

    // Handle ShapedType mul value
    if (auto ty = mlir::dyn_cast<ShapedType>(mulTy)) {
        // If shape already matches, return as-is
        if (ty.getShape().back() == bTy.getShape().back()) {
            return mul;
        }
        // Otherwise, reshape it to match the bias scale shape
        auto newShape = bTy.getShape().back();
        auto init = tensor::EmptyOp::create(
                        builder, lastOp->getLoc(), ArrayRef<int64_t>{newShape}, ty.getElementType()
        )
                        .getResult();
        return linalg::BroadcastOp::create(
                   builder, lastOp->getLoc(), mul, init, SmallVector<int64_t>{0}
        )
            .getResult()[0];
    }

    // Handle IntegerType mul value
    if (auto ty = mlir::dyn_cast<IntegerType>(mulTy)) {
        auto newShape = bTy.getShape().back();
        auto newTy = RankedTensorType::get(newShape, builder.getIntegerType(ty.getWidth()));
        auto emTensor =
            tensor::EmptyOp::create(
                builder, lastOp->getLoc(), ArrayRef<int64_t>{newShape}, newTy.getElementType()
            )
                .getResult();
        return linalg::FillOp::create(builder, lastOp->getLoc(), mul, emTensor).getResult(0);
    }

    // If neither type, return failure
    return failure();
}

static Value peelExtractSlices(Value value) {
    while (auto sliceOp = value.getDefiningOp<tensor::ExtractSliceOp>()) {
        value = sliceOp.getSource();
    }
    return value;
}

// The common shift for per-channel constant multipliers and shifts, see maxCommonScaleShift.
static std::optional<int8_t> constCommonScaleShift(Value mul, Value shift) {
    if (!isa<ShapedType>(mul.getType()) || !isa<ShapedType>(shift.getType())) {
        return std::nullopt;
    }
    auto mulConst = computeArithConst(peelExtractSlices(mul), true, {});
    auto shiftConst = computeArithConst(peelExtractSlices(shift), true, {});
    if (failed(mulConst) || failed(shiftConst)) {
        return std::nullopt;
    }
    auto multipliers = attrValuesAsVec<int32_t>(*mulConst);
    auto shifts = attrValuesAsVec<int8_t>(*shiftConst);
    if (multipliers.size() != shifts.size()) {
        return std::nullopt;
    }
    return maxCommonScaleShift(multipliers, shifts);
}

// Without a precomputed commonShift, per-channel shifts are normalized to their minimum.
mlir::FailureOr<Value> modifyShiftValue(
    Value shift, std::optional<int8_t> commonShift, Operation *lastOp, ScaleClampInfo &scInfo,
    OpBuilder &builder
) {
    Value commonShiftV;
    Value origShiftV = peelExtractSlices(shift);
    auto shiftTy = origShiftV.getType();
    // The shift factor, when it is known without computing the IR below.
    std::optional<int8_t> knownShift = commonShift;

    OpBuilder::InsertionGuard g(builder);
    builder.setInsertionPointAfter(origShiftV.getDefiningOp());
    if (commonShift) {
        commonShiftV = arith::ConstantOp::create(
            builder, lastOp->getLoc(), builder.getI8IntegerAttr(*commonShift)
        );
    }
    else if (auto shapedTy = mlir::dyn_cast<ShapedType>(shiftTy)) {
        auto emTensor = createI8Const(
            builder, *lastOp, ArrayRef<int8_t>{std::numeric_limits<int8_t>::max()}, {}
        );
        auto rOp = linalg::ReduceOp::create(
            builder, lastOp->getLoc(), origShiftV, emTensor.getResult(), ArrayRef<int64_t>{0},
            [](OpBuilder &b, Location loc, ValueRange args) {
                auto min = arith::MinSIOp::create(b, loc, args[0], args[1]);
                linalg::YieldOp::create(b, loc, ArrayRef<Value>{min});
            }
        );

        commonShiftV =
            tensor::ExtractOp::create(builder, lastOp->getLoc(), rOp.getResult(0), ValueRange{})
                .getResult();
        if (origShiftV.getDefiningOp<arith::ConstantOp>()) {
            auto shifts = attrValuesAsVec<int8_t>(origShiftV);
            knownShift = *std::min_element(shifts.begin(), shifts.end());
        }
    }
    else if (auto intTy = mlir::dyn_cast<IntegerType>(shiftTy)) {
        commonShiftV = shift;
        if (APInt value; matchPattern(shift, m_ConstantInt(&value)))
            knownShift = value.getSExtValue();
    }
    else {
        // Unsupported shift type
        LLVM_DEBUG({ llvm::dbgs() << "modifyShiftValue: unsupported shift type\n"; });
        return failure();
    }

    auto modShiftV = tensor::EmptyOp::create(
                         builder, lastOp->getLoc(), ArrayRef<int64_t>{1}, builder.getIntegerType(8)
    )
                         .getResult();
    auto fillOp = linalg::FillOp::create(builder, lastOp->getLoc(), commonShiftV, modShiftV);
    if (knownShift) {
        scInfo.scaleShift = *knownShift;
        return fillOp.getResult(0);
    }
    // ComputeArithConst works only on tensor so getting the shift value from ReduceOp
    // result
    auto maybeShiftFactor = computeArithConst(fillOp.getResult(0), true, {});
    if (failed(maybeShiftFactor)) {
        LLVM_DEBUG({ llvm::dbgs() << "computeRescaleInfo: failed to compute shift factor\n"; });
        return failure();
    }
    // FIXME: ScaleShift is currently calculated. May need to change this to constant later
    // Also this is a side effect, probably better to change it later
    scInfo.scaleShift = returnDenseElementAttr(*maybeShiftFactor).getValues<int8_t>()[0];

    return fillOp.getResult(0);
}

/// Ops collected from the body of an int8 quantized rescale linalg.generic.
struct Int8RescaleBodyOps {
    tosa::ApplyScaleOp applyScaleOp;
    arith::AddIOp addOp;
    arith::MaxSIOp maxOp;
    arith::MinSIOp minOp;
    arith::TruncIOp truncOp;
};

/// Scan the linalg.generic body for the canonical int8 rescale ops and
/// populate ScaleClampInfo with clamp/zero-point constants.
/// Returns true iff an apply_scale op was found.
static bool extractInt8RescaleBodyOps(
    linalg::GenericOp rescaleOp, Int8RescaleBodyOps &out, ScaleClampInfo &scInfo
) {
    for (auto &op : rescaleOp.getRegion().getOps()) {
        if (auto o = dyn_cast<tosa::ApplyScaleOp>(op))
            out.applyScaleOp = o;
        else if (auto o = dyn_cast<arith::AddIOp>(op))
            out.addOp = o;
        else if (auto o = dyn_cast<arith::MaxSIOp>(op))
            out.maxOp = o;
        else if (auto o = dyn_cast<arith::MinSIOp>(op))
            out.minOp = o;
        else if (auto o = dyn_cast<arith::TruncIOp>(op))
            out.truncOp = o;
    }
    // minsi rhs is the upper clamp bound (confusingly stored in scInfo.max).
    if (out.minOp)
        if (auto c = dyn_cast<arith::ConstantOp>(out.minOp.getRhs().getDefiningOp()))
            scInfo.max = mlir::cast<IntegerAttr>(c.getValue()).getInt();
    // maxsi rhs is the lower clamp bound (stored in scInfo.min).
    if (out.maxOp)
        if (auto c = dyn_cast<arith::ConstantOp>(out.maxOp.getRhs().getDefiningOp()))
            scInfo.min = mlir::cast<IntegerAttr>(c.getValue()).getInt();
    if (out.addOp)
        if (auto c = dyn_cast<arith::ConstantOp>(out.addOp.getRhs().getDefiningOp()))
            scInfo.zp = mlir::cast<IntegerAttr>(c.getValue()).getInt();
    return !!out.applyScaleOp;
}

/// Returns true if op is the fused f32-clamp-then-truncf linalg.generic:
///   ins(%f32_tensor) outs(%bf16_tensor)
///   body: cmpf(ult) + select + cmpf(ugt) + select + truncf   (relu6)
///   body: cmpf(ugt) + select + truncf                        (simple ReLU)
static bool isFusedF32ClampTruncf(linalg::GenericOp op) {
    if (!op || op.getNumDpsInputs() != 1 || op.getNumDpsInits() != 1)
        return false;
    auto inputElemTy = dyn_cast<ShapedType>(op.getInputs()[0].getType()).getElementType();
    auto outputElemTy = dyn_cast<ShapedType>(op.getResultTypes()[0]).getElementType();
    if (!inputElemTy.isF32() || !outputElemTy.isBF16())
        return false;
    bool hasCmpfUgt = false, hasTruncf = false;
    for (auto &bodyOp : op.getRegion().front().without_terminator()) {
        if (auto cmp = dyn_cast<arith::CmpFOp>(bodyOp)) {
            if (cmp.getPredicate() == arith::CmpFPredicate::UGT)
                hasCmpfUgt = true;
        }
        else if (isa<arith::TruncFOp>(bodyOp)) {
            hasTruncf = true;
        }
    }
    // Accept relu6 (ULT + UGT + truncf) or simple ReLU (UGT + truncf).
    // We require at least one UGT because that's what both relu6 outer clamp
    // and simple ReLU use.  ULT alone (e.g. a pure min clamp) is not expected
    // in this fusion path.
    return hasTruncf && hasCmpfUgt;
}

/// Extract the f32 clamp bounds from the fused linalg.generic body and store
/// them as int32 values in ScaleClampInfo.min / ScaleClampInfo.max.
/// Returns true on success.
///
/// Handles both relu6 and simple ReLU.
/// For a cmpf+select pair the bound classification depends on the select:
///   ULT + select(true=rhs, false=lhs)  -> max(lhs,rhs) -> min bound
///   ULT + select(true=lhs, false=rhs)  -> min(lhs,rhs) -> max bound
///   UGT + select(true=lhs, false=rhs)  -> max(lhs,rhs) -> min bound
///   UGT + select(true=rhs, false=lhs)  -> min(lhs,rhs) -> max bound
static bool extractF32ClampTruncfInfo(linalg::GenericOp op, ScaleClampInfo &scInfo) {
    if (!isFusedF32ClampTruncf(op))
        return false;

    // Build a map from cmpf result to the select that consumes it.
    DenseMap<Value, arith::SelectOp> cmpToSelect;
    for (auto &bodyOp : op.getRegion().front().without_terminator()) {
        if (auto sel = dyn_cast<arith::SelectOp>(bodyOp)) {
            cmpToSelect[sel.getCondition()] = sel;
        }
    }

    for (auto &bodyOp : op.getRegion().front().without_terminator()) {
        auto cmp = dyn_cast<arith::CmpFOp>(bodyOp);
        if (!cmp)
            continue;
        auto boundConst = cmp.getRhs().getDefiningOp<arith::ConstantOp>();
        if (!boundConst)
            continue;
        auto floatAttr = dyn_cast<FloatAttr>(boundConst.getValue());
        if (!floatAttr)
            continue;
        // Store the IEEE 754 binary representation of the f32 value as int32.
        // bitcastToAPInt() gives the raw bit pattern without any numeric conversion.
        int32_t boundBits =
            static_cast<int32_t>(floatAttr.getValue().bitcastToAPInt().getZExtValue());

        auto it = cmpToSelect.find(cmp.getResult());
        if (it == cmpToSelect.end())
            continue;
        auto sel = it->second;

        auto pred = cmp.getPredicate();
        if (pred == arith::CmpFPredicate::ULT) {
            // ULT: lhs < rhs
            // select trueVal==rhs, falseVal==lhs -> max(lhs,rhs) -> min
            // select trueVal==lhs, falseVal==rhs -> min(lhs,rhs) -> max
            if (sel.getTrueValue() == cmp.getRhs())
                scInfo.min = boundBits;
            else if (sel.getTrueValue() == cmp.getLhs())
                scInfo.max = boundBits;
        }
        else if (pred == arith::CmpFPredicate::UGT) {
            // UGT: lhs > rhs
            // select trueVal==lhs, falseVal==rhs -> max(lhs,rhs) -> min
            // select trueVal==rhs, falseVal==lhs -> min(lhs,rhs) -> max
            if (sel.getTrueValue() == cmp.getLhs())
                scInfo.min = boundBits;
            else if (sel.getTrueValue() == cmp.getRhs())
                scInfo.max = boundBits;
        }
    }
    return true;
}

// Interleave [bias, scale] per channel into a single 1D i32 tensor:
// even indices <- bias, odd indices <- scale.
static Value interleaveBiasScale(OpBuilder &builder, Location loc, Value bias, Value scale) {
    int64_t channels = cast<RankedTensorType>(bias.getType()).getShape()[0];

    // HW expects biasScale tensor to be int32
    auto iTy = RankedTensorType::get({channels * 2}, builder.getIntegerType(32));

    auto init =
        tensor::EmptyOp::create(builder, loc, iTy.getShape(), iTy.getElementType()).getResult();

    auto iOp = tensor::InsertSliceOp::create(
                   builder, loc, bias, init, llvm::ArrayRef<OpFoldResult>{builder.getIndexAttr(0)},
                   llvm::ArrayRef<OpFoldResult>{builder.getIndexAttr(channels)},
                   llvm::ArrayRef<OpFoldResult>{builder.getIndexAttr(2)}
    )
                   .getResult();

    // Insert scales at odd offsets with stride=2 to complete interleaving.
    iOp = tensor::InsertSliceOp::create(
              builder, loc, scale, iOp, llvm::ArrayRef<OpFoldResult>{builder.getIndexAttr(1)},
              llvm::ArrayRef<OpFoldResult>{builder.getIndexAttr(channels)},
              llvm::ArrayRef<OpFoldResult>{builder.getIndexAttr(2)}
    )
              .getResult();

    IRRewriter irRewriter(builder.getContext());
    return createCompileTimeConstOp(iOp.getDefiningOp(), irRewriter).value_or(iOp);
}

FailureOr<Value>
computeRescaleInfo(FusionPlan &fusionPlan, Value biasScale, ScaleClampInfo &scInfo) {
    // Parse the terminal rescale generic and reconstruct explicit scale/clamp metadata.
    // The goal is to materialize per-channel scale values and interleave them with biasScale.
    if (fusionPlan.isFusable() == false) {
        return failure();
    }
    auto lastOp = fusionPlan.neededOps.back();
    if (!isRescale(lastOp)) {
        LLVM_DEBUG({ llvm::dbgs() << "computeRescaleInfo: last op is not a rescale op\n"; });
        return biasScale;
    }
    auto rescaleOp = dyn_cast<linalg::GenericOp>(lastOp);

    // Dispatch: fused f32 relu6-clamp+truncf path — extract float clamp bounds as int32
    // and return early (no quantized scale tensor to interleave).
    if (isFusedF32ClampTruncf(rescaleOp)) {
        LLVM_DEBUG({ llvm::dbgs() << "computeRescaleInfo: handling fused f32 clamp+truncf\n"; });
        if (!extractF32ClampTruncfInfo(rescaleOp, scInfo)) {
            LLVM_DEBUG({ llvm::dbgs() << "computeRescaleInfo: failed to extract clamp bounds\n"; });
        }
        return biasScale;
    }

    // --- int8 quantized rescale path ---
    // Rescale Op Ex:
    //  %21 = linalg.generic ... ins(%expanded, %cst_1, %cst_2 : tensor<...xi32>, tensor<24xi32>,
    //  tensor<24xi8>) outs(%extracted_slice_8 : tensor<...xi8>) {
    //  ^bb0(%in: i32, %in_9: i32, %in_10: i8, %out: i8):
    //    %22 = tosa.apply_scale %in, %in_9, %in_10 {double_round = true} : (i32,i32,i8) -> i32
    //    %23 = arith.addi %22, %c-3_i32 : i32
    //    %24 = arith.maxsi %23, %c-128_i32 : i32
    //    %25 = arith.minsi %24, %c127_i32 : i32
    //    %26 = arith.trunci %25 : i32 to i8
    //    linalg.yield %26 : i8
    //  } -> tensor<...xi8>
    Int8RescaleBodyOps bodyOps;
    if (!extractInt8RescaleBodyOps(rescaleOp, bodyOps, scInfo)) {
        LLVM_DEBUG({ llvm::dbgs() << "computeRescaleInfo: applyScaleOp not found in rescaleOp\n"; }
        );
        return biasScale;
    }

    OpBuilder builder(lastOp);

    // Lift apply_scale multiplier / shift block-arguments back to the enclosing operands.
    auto mul = bodyOps.applyScaleOp.getMultiplier();
    if (isa<BlockArgument>(mul)) {
        auto mulBArg = mlir::cast<BlockArgument>(mul);
        // Lift block argument back to the parent generic operand so we can reuse upstream tensors.
        Operation *parentOp = mulBArg.getOwner()->getParentOp();
        if (llvm::isa_and_nonnull<linalg::GenericOp>(parentOp))
            mul = parentOp->getOperand(mulBArg.getArgNumber());
    }

    auto shift = bodyOps.applyScaleOp.getShift();
    if (isa<BlockArgument>(shift)) {
        auto shiftBArg = mlir::cast<BlockArgument>(shift);
        // Same for shift: remap region arg to enclosing op operand.
        Operation *parentOp = shiftBArg.getOwner()->getParentOp();
        if (llvm::isa_and_nonnull<linalg::GenericOp>(parentOp))
            shift = parentOp->getOperand(shiftBArg.getArgNumber());
    }

    // Returns a value with single shift value of type tensor<i32>
    auto maybeShiftV =
        modifyShiftValue(shift, constCommonScaleShift(mul, shift), lastOp, scInfo, builder);
    if (failed(maybeShiftV)) {
        LLVM_DEBUG({ llvm::dbgs() << "computeRescaleInfo: failed to modify shift value\n"; });
        return failure();
    }
    auto modShiftV = *maybeShiftV;

    auto shiftTy = shift.getType();
    // Cache type casts to avoid redundant dyn_cast operations
    auto shiftShapedTy = mlir::dyn_cast<ShapedType>(shiftTy);
    auto shiftIntTy = mlir::dyn_cast<IntegerType>(shiftTy);

    auto maybeMulV = modifyMulValue(mul, biasScale, lastOp, builder);
    if (failed(maybeMulV)) {
        LLVM_DEBUG({ llvm::dbgs() << "computeRescaleInfo: failed to modify mul value\n"; });
        return failure();
    }
    auto mulV = *maybeMulV;
    auto mulTy = mlir::dyn_cast<ShapedType>(mulV.getType());

    Value finalScaleV;

    auto biasScaleTy = dyn_cast<ShapedType>(biasScale.getType());
    auto newScaleV =
        tensor::EmptyOp::create(
            builder, lastOp->getLoc(), biasScaleTy.getShape().back(), builder.getI32Type()
        )
            .getResult();

    llvm::SmallVector<AffineMap, 4> rescaleMap;
    AffineMap mulVMap = builder.getDimIdentityMap();
    AffineMap shiftVMap = builder.getDimIdentityMap();
    AffineMap modScaleVMap =
        AffineMap::get(/*dimCount=*/1, /*symbolCount=*/0, builder.getAffineConstantExpr(0));

    // Build indexing maps that support scalar or length-1 multiplier/shift via broadcast.
    if (mulTy.getShape()[0] == 1) {
        mulVMap =
            AffineMap::get(/*dimCount=*/1, /*symbolCount=*/0, builder.getAffineConstantExpr(0));
    }
    if (shiftShapedTy) {
        if (shiftShapedTy.getShape()[0] == 1) {
            shiftVMap = modScaleVMap;
        }
    }
    else if (shiftIntTy) {
        // Scalar integer shift is normalized to tensor form produced by modifyShiftValue.
        shift = modShiftV;
        shiftVMap = modScaleVMap;
    }
    rescaleMap.push_back(mulVMap);
    rescaleMap.push_back(shiftVMap);
    rescaleMap.push_back(modScaleVMap);
    rescaleMap.push_back(builder.getDimIdentityMap());

    auto rescaleLinalg = linalg::GenericOp::create(
        builder, lastOp->getLoc(), newScaleV.getType(),
        llvm::ArrayRef<Value>{mulV, shift, modShiftV}, llvm::ArrayRef<Value>{newScaleV}, rescaleMap,
        llvm::SmallVector<utils::IteratorType, 4>(1, utils::IteratorType::parallel),
        [&](OpBuilder &b, Location loc, ValueRange args) {
            // Effective multiplier := multiplier * 2^(normalized_shift - orig_shift).
            // This folds shift normalization into scale tensor generation.
            auto arg1I32 = arith::ExtSIOp::create(builder, loc, builder.getI32Type(), args[1]);
            auto arg2I32 = arith::ExtSIOp::create(builder, loc, builder.getI32Type(), args[2]);
            auto shift = arith::SubIOp::create(builder, loc, arg1I32, arg2I32);
            auto zero = arith::ConstantIntOp::create(b, loc, 0, 32);
            auto rightShift = arith::MaxSIOp::create(b, loc, shift, zero);
            auto leftShift =
                arith::MaxSIOp::create(b, loc, arith::SubIOp::create(b, loc, zero, shift), zero);
            auto widened = arith::ShLIOp::create(b, loc, args[0], leftShift);
            auto multiplier = arith::ShRSIOp::create(b, loc, widened, rightShift);
            linalg::YieldOp::create(b, loc, ArrayRef<Value>{multiplier});
        }
    );
    finalScaleV = rescaleLinalg.getResult(0);
    LLVM_DEBUG({
        llvm::dbgs() << "computeRescaleInfo: created rescaleLinalg:\n";
        rescaleLinalg.print(llvm::dbgs());
        llvm::dbgs() << "\n";
    });

    return interleaveBiasScale(builder, lastOp->getLoc(), biasScale, finalScaleV);
}

FailureOr<Value> computeBiasForMatmul(
    FusionPlan &fusionPlan, int biasChDim, std::optional<Value> &optionalWeightZp
) {
    return computeBias(fusionPlan, biasChDim, optionalWeightZp);
}

FailureOr<Value> computeBiasAndRescaleInfo(
    FusionPlan &fusionPlan, int biasChDim, std::optional<Value> &optionalWeightZp,
    ScaleClampInfo &scInfo
) {
    auto maybeBias = computeBias(fusionPlan, biasChDim, optionalWeightZp);
    if (failed(maybeBias)) {
        // No bias to fold (the caller uses a zero bias), but a trailing clamp such as the ReLU
        // after a bias-free conv is still fused away and must be applied.
        if (fusionPlan.isFusable())
            if (auto lastOp = dyn_cast<linalg::GenericOp>(fusionPlan.neededOps.back()))
                extractF32ClampTruncfInfo(lastOp, scInfo);
        return failure();
    }
    auto biasScale = computeRescaleInfo(fusionPlan, *maybeBias, scInfo);
    // An integer op whose plan has no rescale to fold (e.g. a raw i32 accumulator whose
    // epilogue stops at a runtime-data merge) gets its bias back unpaired, but still needs
    // [bias, scale] pairs: pair each bias with a unit scale, as getDefaultBiasScale does for a
    // zero bias.
    auto biasTy = cast<RankedTensorType>(maybeBias->getType());
    if (failed(biasScale) || *biasScale != *maybeBias || !biasTy.getElementType().isInteger())
        return biasScale;
    Operation *lastOp = fusionPlan.neededOps.back();
    OpBuilder builder(lastOp);
    auto scaleTy = RankedTensorType::get(biasTy.getShape(), builder.getI32Type());
    Value unitScale = arith::ConstantOp::create(
        builder, lastOp->getLoc(), DenseElementsAttr::get(scaleTy, builder.getI32IntegerAttr(1))
    );
    return interleaveBiasScale(builder, lastOp->getLoc(), *maybeBias, unitScale);
}

FailureOr<Value> buildWeightWithZp(Value weights, Value weightZp, PatternRewriter &rewriter) {
    // Convert quantized weights into zero-point-adjusted signed domain:
    //   adjusted_w = sext(weight_i8) - trunc(weight_zp)
    // Result is materialized as i16 to preserve headroom for downstream arithmetic.
    auto wTy = mlir::cast<RankedTensorType>(weights.getType());
    auto loc = weights.getLoc();
    auto rankedI16Type = RankedTensorType::get(wTy.getShape(), rewriter.getIntegerType(16));
    Value initTensor = tensor::EmptyOp::create(
                           rewriter, loc, rankedI16Type.getShape(), rankedI16Type.getElementType()
    )
                           .getResult();

    // linalg.generic inputs must be tensors. If weightZp is a scalar (the common
    // case for linalg.conv_2d_nchw_fchw_q), splat it into a 0-D tensor first.
    Value zpTensor = weightZp;
    if (!mlir::isa<ShapedType>(weightZp.getType())) {
        auto zpEmpty =
            tensor::EmptyOp::create(rewriter, loc, ArrayRef<int64_t>{}, weightZp.getType())
                .getResult();
        zpTensor = linalg::FillOp::create(rewriter, loc, ValueRange{weightZp}, ValueRange{zpEmpty})
                       .getResult(0);
    }

    SmallVector<utils::IteratorType> iterTypes(wTy.getRank(), utils::IteratorType::parallel);
    SmallVector<AffineMap> indexingMaps = {
        rewriter.getMultiDimIdentityMap(wTy.getRank()),
        // 0-D tensor input: maps from the iteration space to no indices.
        AffineMap::get(wTy.getRank(), 0, {}, rewriter.getContext()),
        rewriter.getMultiDimIdentityMap(wTy.getRank())
    };
    auto rescaledWeights =
        linalg::GenericOp::create(
            rewriter, loc, rankedI16Type, ValueRange{weights, zpTensor}, ValueRange{initTensor},
            indexingMaps, iterTypes,
            [](OpBuilder &b, Location loc, ValueRange args) {
                // Sign-extend weights to i16 first to avoid overflow/underflow on subtraction.
                auto w = arith::ExtSIOp::create(b, loc, b.getIntegerType(16), args[0]);
                // Zero-point is narrowed to i16 so both operands share arithmetic type.
                auto zp = arith::TruncIOp::create(b, loc, b.getIntegerType(16), args[1]);
                auto sub = arith::SubIOp::create(b, loc, w, zp);
                linalg::YieldOp::create(b, loc, ArrayRef<Value>{sub});
            }
        ).getResult(0);
    return rescaledWeights;
}

Attribute getConstantSplatAttr(mlir::Value val) {
    assert(llvm::isa<mlir::RankedTensorType>(val.getType()) && "expected RankedTensorType");

    // 1. Matches constant splat tensor
    mlir::Attribute attr;
    if (mlir::matchPattern(val, mlir::m_Constant(&attr))) {
        if (auto splatAttr = llvm::dyn_cast<mlir::SplatElementsAttr>(attr)) {
            return splatAttr.getSplatValue<Attribute>();
        }
    }

    // 2. linalg.fill: check if the filled scalar value is constant
    if (linalg::FillOp fillOp = val.getDefiningOp<mlir::linalg::FillOp>()) {
        mlir::Value fillValue = fillOp.getInputs().front();
        if (auto constOp = fillValue.getDefiningOp<arith::ConstantOp>()) {
            return constOp.getValue();
        }
    }

    // 2.1 torq_hl.fill
    if (torq_hl::FillOp fillOp = val.getDefiningOp<torq_hl::FillOp>()) {
        return IntegerAttr::get(IntegerType::get(val.getContext(), 32), fillOp.getValue());
    }

    // 3. tensor.extract_slice: recursively check if the source tensor is all constant
    if (auto sliceOp = val.getDefiningOp<mlir::tensor::ExtractSliceOp>()) {
        return getConstantSplatAttr(sliceOp.getSource());
    }

    // 4. tensor.cast: recursively check the source of the cast
    if (auto castOp = val.getDefiningOp<mlir::tensor::CastOp>()) {
        return getConstantSplatAttr(castOp.getSource());
    }

    return nullptr;
}

bool isAllZerosTensor(mlir::Value value) {
    assert(llvm::isa<mlir::RankedTensorType>(value.getType()) && "expected RankedTensorType");

    if (auto attr = getConstantSplatAttr(value)) {
        if (auto intAttr = llvm::dyn_cast<IntegerAttr>(attr)) {
            return intAttr.getValue().isZero();
        }
        if (auto floatAttr = llvm::dyn_cast<FloatAttr>(attr)) {
            return floatAttr.getValue().isZero();
        }
    }

    return false;
}

static FailureOr<Value> addInitToResultFloat(Value initVal, Value val, PatternRewriter &rewriter) {
    auto outputType = cast<RankedTensorType>(initVal.getType());

    assert(outputType.getElementType().isFloat() && "not a float type");

    if (!outputType.getElementType().isBF16())
        return failure();

    bool rhs_is_scalar = false;

    std::vector<llvm::APFloat> weightsFloat(2, llvm::APFloat(APFloat::BFloat(), "1.0"));
    std::vector<float> biasScale{0.0};

    Value rhsInput = initVal;

    Attribute constAttr = getConstantSplatAttr(initVal);
    if (constAttr) {
        auto data = llvm::dyn_cast<FloatAttr>(constAttr);
        if (!data)
            return failure();

        rhs_is_scalar = true;
        // When one operand is a scalar constant, we create a 1-element tensor for input1 to
        // preserve add op semantics. This scalar is incorporated into the bias term instead of
        // being used directly as a tensor input.
        RankedTensorType constType = RankedTensorType::get({1}, outputType.getElementType());
        DenseElementsAttr constValue = DenseElementsAttr::get(constType, data.getValue());
        rhsInput =
            arith::ConstantOp::create(rewriter, val.getLoc(), constType, constValue).getResult();

        biasScale[0] = data.getValue().convertToFloat();
    }

    // special handling for float min/max
    float min = std::numeric_limits<float>::lowest();
    int32_t outputMin = *reinterpret_cast<int32_t *>(&min);
    float max = std::numeric_limits<float>::max();
    int32_t outputMax = *reinterpret_cast<int32_t *>(&max);

    auto weights = createConst(weightsFloat, rewriter, val.getLoc());

    auto empty = tensor::EmptyOp::create(rewriter, val.getLoc(), outputType, {});

    auto addOp = torq_hl::AddOp::create(
        rewriter, val.getLoc(), outputType, empty, "add",
        /*input_zp*/ 0, /*output_zp*/ 0, outputMin, outputMax,
        /*shift_factor*/ 0, weights, createConst(biasScale, rewriter, val.getLoc()), val, rhsInput,
        /*segment_output*/ false, /*rhs_is_scalar*/ rhs_is_scalar
    );

    return addOp.getResult(0);
}

static FailureOr<Value> addInitToResultInt(Value initVal, Value val, PatternRewriter &rewriter) {
    auto outputType = cast<RankedTensorType>(initVal.getType());

    assert(outputType.getElementType().isInteger() && "not an integer type");

    if (outputType.getElementType().isInteger(64))
        return failure();

    std::vector<int32_t> bias = {0};
    std::vector<int32_t> scale = {1};
    int8_t sign = 1;

    bool rhs_is_scalar = false;

    Value rhsInput = initVal;

    if (outputType.getElementType().isInteger(16) || outputType.getElementType().isInteger(32)) {
        // one input (initVal) must be constant, the other is the input tensor
        // TODO(sflur): we could also check if the matMul is a compile time constant?

        Attribute constAttr = getConstantSplatAttr(initVal);
        if (!constAttr)
            return failure();

        auto intAttr = llvm::dyn_cast<IntegerAttr>(constAttr);
        if (!intAttr)
            return failure();

        int64_t data = intAttr.getInt();

        auto elemType = outputType.getElementType();
        RankedTensorType constType = RankedTensorType::get({1}, elemType);
        DenseElementsAttr value;
        if (elemType.isInteger(16)) {
            value = DenseIntElementsAttr::get(constType, static_cast<int16_t>(data));
        }
        else if (elemType.isInteger(32)) {
            value = DenseIntElementsAttr::get(constType, static_cast<int32_t>(data));
        }
        else {
            return failure();
        }

        rhsInput = arith::ConstantOp::create(rewriter, val.getLoc(), constType, value).getResult();

        bias = {static_cast<int32_t>(data)};
        rhs_is_scalar = true;
    }

    Value weights;
    if (outputType.getElementType().isInteger(32)) {
        auto type = RankedTensorType::get({2}, rewriter.getI8Type());
        auto elements = DenseIntElementsAttr::get(type, sign);
        weights = arith::ConstantOp::create(rewriter, val.getLoc(), elements);
    }
    else {
        auto type = RankedTensorType::get({2}, rewriter.getI16Type());
        auto elements = DenseIntElementsAttr::get(type, static_cast<int16_t>(sign));
        weights = arith::ConstantOp::create(rewriter, val.getLoc(), elements);
    }

    auto [outputMin, outputMax] = getDTypeRange(outputType.getElementType());

    auto empty = tensor::EmptyOp::create(rewriter, val.getLoc(), outputType, {});

    auto biasScale = arith::ConstantOp::create(
        rewriter, val.getLoc(), rewriter.getI32TensorAttr(interleave(bias, scale))
    );

    auto addOp = torq_hl::AddOp::create(
        rewriter, val.getLoc(), outputType, empty, "add",
        /*input_zp*/ 0, /*output_zp*/ 0, outputMin, outputMax,
        /*shift_factor*/ 0, weights, biasScale, val, rhsInput,
        /*segment_output*/ false, /*rhs_is_scalar*/ rhs_is_scalar
    );

    return addOp.getResult(0);
}

FailureOr<Value> addInitToResult(Value initVal, Value val, PatternRewriter &rewriter) {
    if (!isa<RankedTensorType>(initVal.getType()))
        return failure();

    if (isAllZerosTensor(initVal))
        return val;

    if (cast<RankedTensorType>(initVal.getType()).getElementType().isFloat())
        return addInitToResultFloat(initVal, val, rewriter);

    return addInitToResultInt(initVal, val, rewriter);
}

static Value getIntToFPInput(Value value) {
    if (auto sitofpOp = value.getDefiningOp<arith::SIToFPOp>()) {
        return sitofpOp.getIn();
    }
    if (auto uitofpOp = value.getDefiningOp<arith::UIToFPOp>()) {
        return uitofpOp.getIn();
    }
    return {};
}

static BlockArgument getWeightArgFromIntToFP(Value value) {
    Value intInput = getIntToFPInput(value);
    if (!intInput) {
        return {};
    }
    if (auto weightArg = dyn_cast<BlockArgument>(intInput)) {
        return weightArg;
    }
    auto weightExt = intInput.getDefiningOp<arith::ExtSIOp>();
    if (!weightExt) {
        return {};
    }
    return dyn_cast<BlockArgument>(weightExt.getIn());
}

static BlockArgument getIntegerBlockArg(Value value) {
    if (auto arg = dyn_cast<BlockArgument>(value)) {
        return arg;
    }
    if (auto extOp = value.getDefiningOp<arith::ExtSIOp>()) {
        return dyn_cast<BlockArgument>(extOp.getIn());
    }
    if (auto extOp = value.getDefiningOp<arith::ExtUIOp>()) {
        return dyn_cast<BlockArgument>(extOp.getIn());
    }
    return {};
}

bool dequantHasUnsignedZeroPoint(linalg::GenericOp genericOp) {
    auto yieldOp = dyn_cast<linalg::YieldOp>(genericOp.getBody()->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1) {
        return false;
    }

    auto mulfOp = yieldOp.getOperand(0).getDefiningOp<arith::MulFOp>();
    if (!mulfOp) {
        return false;
    }

    Value intToFPInput = getIntToFPInput(mulfOp.getLhs());
    auto subOp = intToFPInput ? intToFPInput.getDefiningOp<arith::SubIOp>() : arith::SubIOp();
    if (!subOp) {
        return false;
    }

    if (subOp.getRhs().getDefiningOp<arith::ExtUIOp>()) {
        return true;
    }

    return false;
}

bool matchMatmulRhsBlockQuantizedBody(linalg::GenericOp genericOp) {
    auto yieldOp = dyn_cast<linalg::YieldOp>(genericOp.getBody()->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1) {
        return false;
    }

    auto mulfOp = yieldOp.getOperand(0).getDefiningOp<arith::MulFOp>();
    if (!mulfOp) {
        return false;
    }
    auto scaleArg = dyn_cast<BlockArgument>(mulfOp.getRhs());
    if (!scaleArg || scaleArg.getArgNumber() != 1) {
        return false;
    }

    if (genericOp.getNumDpsInputs() == 2) {
        Value intToFPInput = getIntToFPInput(mulfOp.getLhs());
        if (!intToFPInput) {
            return false;
        }
        auto weightArg = getIntegerBlockArg(intToFPInput);
        return weightArg && weightArg.getArgNumber() == 0;
    }

    if (auto subfOp = mulfOp.getLhs().getDefiningOp<arith::SubFOp>()) {
        auto weightArg = getWeightArgFromIntToFP(subfOp.getLhs());
        auto zpArg = dyn_cast<BlockArgument>(subfOp.getRhs());
        return weightArg && zpArg && weightArg.getArgNumber() == 0 && zpArg.getArgNumber() == 2;
    }

    Value intToFPInput = getIntToFPInput(mulfOp.getLhs());
    if (!intToFPInput) {
        return false;
    }
    auto subOp = intToFPInput.getDefiningOp<arith::SubIOp>();
    if (!subOp) {
        return false;
    }
    auto weightArg = getIntegerBlockArg(subOp.getLhs());
    auto zpArg = getIntegerBlockArg(subOp.getRhs());
    return weightArg && zpArg && weightArg.getArgNumber() == 0 && zpArg.getArgNumber() == 2;
}
} // namespace mlir::syna::torq
