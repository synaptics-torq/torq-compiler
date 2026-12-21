// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"
#include "TilingUtils.h"

#include "torq/Dialect/TorqHL/EncodingRequirements.h"
#include "torq/Dialect/TorqHL/TorqHLDialect.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/ExecutorAssignment.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/MemoryUtils.h"
#include "torq/Utils/TorqHw.h"

#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"

#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Utils/ReshapeOpsUtils.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/LoopLikeInterface.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/LoopInvariantCodeMotionUtils.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-fold-convert"

// Budget for the residency guard in SwapExtractAndConvert, as a percentage of LRAM. It limits
// how much extra LRAM the swap keeps live. See the comment at that guard. 100 turns it off.
//
// We picked the default from measurement. It is above what a winning bf16 conv block needs, and
// well below the point where a full model runs out of LRAM. With this default, every full model
// we measured compiles and runs faster.
//
// The percentage is for the chip we tuned on. A smaller LRAM gets a smaller share. See
// kSwapExtractAndConvertTunedLramSize.
//
// Tuning: 12 is safe on every model we measured but not the best for all of them (yolo_pose was
// best at 24). Use --torq-swap-extract-convert-max-waste-percent to tune a specific model or to
// compare performance; it is kept as a flag (not a constant) for that reason.
static llvm::cl::opt<int64_t> clSwapExtractAndConvertMaxWastePercent(
    "torq-swap-extract-convert-max-waste-percent",
    llvm::cl::desc("Max extra LRAM residency the SwapExtractAndConvert pattern may add, as a "
                   "percentage of the LRAM size, on the chip the default was tuned on"),
    llvm::cl::init(12)
);

// The LRAM size of the chip we tuned the percentage on. A chip with less LRAM than this gets a
// smaller share. The residency guard says why.
static constexpr int64_t kSwapExtractAndConvertTunedLramSize = 512 * 1024;

namespace mlir::syna::torq {

namespace {

// The values that hold the same data as `value` and that `accept` takes: `value`, then the
// input of the convert that defines it, and so on. The earliest one is last.
static SmallVector<Value> convertChain(Value value, function_ref<bool(Value)> accept) {
    SmallVector<Value> chain;
    while (true) {
        if (accept(value)) {
            chain.push_back(value);
        }
        auto convertOp = value.getDefiningOp<torq_hl::ConvertOp>();
        if (!convertOp) {
            return chain;
        }
        value = convertOp.getInput();
    }
}

// The LRAM bytes of the slice program of `op` with each operand replaced by its earliest candidate:
// its code section and each distinct LRAM operand.
static int64_t sliceProgramLramBytes(Operation *op, ArrayRef<SmallVector<Value>> inputCandidates) {
    int64_t bytes = getSliceProgramCodeSize(op);
    llvm::SmallDenseSet<Value> counted;
    for (auto &candidates : inputCandidates) {
        auto type = cast<ShapedType>(candidates.back().getType());
        if (counted.insert(candidates.back()).second &&
            getEncodingMemorySpace(type) == torq_hl::MemorySpace::Lram)
            bytes += getEncodedTotalSizeBytes(type);
    }
    return bytes;
}

// Simplify any chain of kernel(convert(T1, convert(T2, ... convert(T3, x : T4)))) to kernel(x : T4)
// if T4 is compatible with the kernel input requirements (this includes cross operand constraints)
class FoldConvertChainWithKernel : public OpInterfaceRewritePattern<torq_hl::KernelInterface> {

  public:
    FoldConvertChainWithKernel(MLIRContext *ctx, int64_t lramSize)
        : OpInterfaceRewritePattern(ctx), lramSize_(lramSize) {}

    LogicalResult
    matchAndRewrite(torq_hl::KernelInterface op, PatternRewriter &rewriter) const override {

        // converts are a special case and they don't provide valid requirements
        if (isa<torq_hl::ConvertOp>(op.getOperation())) {
            return failure();
        }

        // FIXME: we cannot simplify these operations because the kernel requirements are currently
        // not correctly defined for them
        if (isa<torq_hl::AddOp, torq_hl::FMAOp, torq_hl::MixedQuantMatMulOp>(op.getOperation())) {
            return failure();
        }

        // get the requirements for this kernel
        auto kr = op.getKernelEncoding();

        // for each input find all the candiates substitutions, sorted by distance from the
        // operation (i.e. how many convert ops we need to go through to reach that candidate)
        SmallVector<SmallVector<Value>> inputCandidates(op->getNumOperands());
        for (auto &opOperand : op->getOpOperands()) {

            auto ktr = torq_hl::getOperandEncoding(kr, opOperand);
            auto reqAttr = torq_hl::toTensorEncodingRequirementsAttr(ktr).toAttr(op.getContext());
            auto &candidates = inputCandidates[opOperand.getOperandNumber()];

            candidates = convertChain(opOperand.get(), [&](Value candidate) {
                return checkValueMatchesEncodingRequirements(
                    cast<TypedValue<ShapedType>>(candidate), reqAttr
                );
            });

            // Dynamic or unencodable operands have no candidate. Skip folding.
            if (candidates.empty())
                return failure();
        }

        // the code below works only we have at most one equal encoding constraint
        assert(
            kr.equalEncodingOperands.size() < 2 &&
            "only a single equal enconding constraint is supported"
        );

        // for each input that must be the same of another input, remove all candidates for which
        // there is no candidate for the other input with the same encoding
        for (auto &eq : kr.equalEncodingOperands) {

            // best choices for lhs and rhs that removes as many converts as possible, intially we
            // use the original values
            Value bestLhs = inputCandidates[eq.first][0];
            Value bestRhs = inputCandidates[eq.second][0];

            // tracks how many converts can be removed by picking this candidate
            size_t benefit = 0;

            // for each pair of candidates, check if they have the same encoding and keep track the
            // pair that removes the most converts
            for (auto [lhsIdx, lhsCandidate] : llvm::enumerate(inputCandidates[eq.first])) {
                auto lhsEnc = getEncoding(cast<ShapedType>(lhsCandidate.getType()));

                for (auto [rhsIdx, rhsCandidate] : llvm::enumerate(inputCandidates[eq.second])) {
                    auto rhsEnc = getEncoding(cast<ShapedType>(rhsCandidate.getType()));

                    if (lhsIdx + rhsIdx > benefit && lhsEnc == rhsEnc) {
                        bestLhs = lhsCandidate;
                        bestRhs = rhsCandidate;
                        benefit = lhsIdx + rhsIdx;
                    }
                }
            }

            // keep only the best candidates for both sides
            inputCandidates[eq.first] = {bestLhs};
            inputCandidates[eq.second] = {bestRhs};
        }

        if (llvm::all_of(op->getOpOperands(), [&](OpOperand &opOperand) {
                return inputCandidates[opOperand.getOperandNumber()].back() == opOperand.get();
            })) {
            return failure();
        }

        // An earlier candidate can take more LRAM than the operand it replaces, e.g. a transpose
        // output with padded rows instead of the dense copy of it. The slice program needs all
        // its operands and its code in LRAM at once, so keep the converts if it would not fit.
        // This compares against the whole LRAM, not the tile budget of lramSizeFor that the other
        // guards use: it only refuses programs that could never be placed, so it does not change
        // programs that compile today.
        if (sliceProgramLramBytes(op, inputCandidates) > lramSize_) {
            return rewriter.notifyMatchFailure(op, "the program would not fit in LRAM");
        }

        // replace all the inputs with the earliest candidates
        for (auto &opOperand : op->getOpOperands()) {

            auto candidate = inputCandidates[opOperand.getOperandNumber()].back();

            if (candidate != opOperand.get()) {
                LLVM_DEBUG(
                    llvm::dbgs() << "FoldConvertChainWithKernel: " << op->getName() << " at "
                                 << op->getLoc() << ", operand #" << opOperand.getOperandNumber()
                                 << ": " << opOperand.get().getType() << " -> "
                                 << candidate.getType() << "\n"
                );
                rewriter.modifyOpInPlace(op, [&] { opOperand.set(candidate); });
            }
        }

        return success();
    }

  private:
    int64_t lramSize_;
};

// A convert whose input is a tensor.empty copies undefined data (e.g. the
// scratch operand of a kernel that is written on-device before being read);
// drop the copy and hand users the convert's own init, which already has the
// destination encoding. This turns a DMA of garbage bytes into a plain
// allocation.
class FoldConvertOfEmpty : public OpRewritePattern<torq_hl::ConvertOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(torq_hl::ConvertOp op, PatternRewriter &rewriter) const override {
        if (!op.getOutput())
            return failure(); // memref form: not a value-producing copy
        if (!op.getInput().getDefiningOp<tensor::EmptyOp>())
            return failure();
        // Only sound when the result is the init's buffer: the op is
        // dst-bufferizable (it copies its input into the init's buffer and
        // returns it), and the verifier pins the init's encoding to the
        // destination encoding, so users keep the intended memory space.
        // The copy's source is undefined (tensor.empty), so dropping it
        // loses no data regardless of the consumers' read/write order.
        if (op.getOutput().getType() != op.getInit().getType())
            return failure();
        rewriter.replaceOp(op, op.getInit());
        return success();
    }
};

// The LRAM type of a result of type `resultType` that aliases an LRAM source of type `srcType`,
// or failure when the encoding of the source does not describe the result.
//
// A result of the same shape has the same element size, since it is the same buffer, so the
// encoding of the source describes it. A result of another shape keeps the tail padding of the
// backing buffer, and only an encoding without counts and strides, which are of the source rank,
// describes it.
static FailureOr<RankedTensorType>
lramResultType(RankedTensorType srcType, RankedTensorType resultType) {
    auto srcEncoding = getEncoding(srcType);
    if (srcType.getShape() == resultType.getShape()) {
        return RankedTensorType::get(
            resultType.getShape(), resultType.getElementType(), srcEncoding
        );
    }
    if (!srcEncoding.getCounts().empty() || !srcEncoding.getStrides().empty())
        return failure();
    return createRankedTensorTypeWithEncoding(
        resultType,
        createDenseEncoding(resultType, torq_hl::MemorySpace::Lram, srcEncoding.getPadding())
    );
}

// Whether SwapAliasingOpAndConvert should apply the op that has the result `value` to the LRAM
// tensor: when `value`, a slice of it or a view of it is loaded to LRAM (the store and the load
// fold away), inserted into another tensor (the store writes it in place instead of a copy) or
// returned. A reader of XRAM, such as a CPU program, gains nothing from the swap: it only moves
// the store after the op, or into the loop that slices the result, and keeps the tensor in LRAM
// until then (torch MobileNetV2 lost 0.5% on SL2610 from the batch norm parameters).
static bool isWorthSwapping(Value value) {
    for (OpOperand &use : value.getUses()) {
        Operation *user = use.getOwner();
        if (isa<torq_hl::ConvertOp>(user)) {
            auto type = dyn_cast<RankedTensorType>(user->getResult(0).getType());
            if (type && getEncoding(type).getMemSpace() == torq_hl::MemorySpace::Lram)
                return true;
            continue;
        }
        if (isa<func::ReturnOp, mlir::iree_compiler::IREE::TensorExt::DispatchTensorStoreOp>(user))
            return true;
        if (auto insert = dyn_cast<tensor::InsertSliceOp>(user)) {
            if (&use == &insert.getSourceMutable())
                return true;
            continue;
        }
        if (auto insert = dyn_cast<tensor::ParallelInsertSliceOp>(user)) {
            if (&use == &insert.getSourceMutable())
                return true;
            continue;
        }
        if ((isa<tensor::ExtractSliceOp>(user) || getFullViewSource(user) == &use) &&
            isWorthSwapping(user->getResult(0)))
            return true;
    }
    return false;
}

// Apply an op to a dense LRAM tensor in place instead of moving the tensor to XRAM for it:
//   op(convert(xram, x: lram)) -> convert(xram, op(x: lram))
// for an op whose result is a view of its whole source (getFullViewSource), so applied to the
// LRAM value it moves no data. The "convert back to the original type" step of kernel
// encoding (see encodeKernelInputOutputs) stores every kernel output into XRAM for its external
// users; a consumer that loads the op's result back to LRAM then makes the data DMA the
// LRAM -> XRAM -> LRAM round trip per boundary. The swap leaves the op's result type unchanged
// (so no consumer sees a different encoding) and restores the round trip to a convert chain,
// which FoldRoundTripConversion folds: mid-chain the kernel's XRAM -> LRAM load and the new
// convert cancel, and the revert dies with the old op; output-boundary the result insert (a
// convert to LRAM) folds the same way and the dispatch store reads the LRAM result directly.
// Only done when the result is loaded back to LRAM, inserted or returned (isWorthSwapping).
class SwapAliasingOpAndConvert : public RewritePattern {
  public:
    SwapAliasingOpAndConvert(MLIRContext *ctx)
        : RewritePattern(MatchAnyOpTypeTag(), /*benefit=*/1, ctx) {}

    LogicalResult matchAndRewrite(Operation *op, PatternRewriter &rewriter) const override {
        OpOperand *source = getFullViewSource(op);
        if (!source)
            return failure();
        auto convertOp = source->get().getDefiningOp<torq_hl::ConvertOp>();
        if (!convertOp || !convertOp.getOutput() || !convertOp->hasOneUse())
            return failure();
        auto src = dyn_cast<TypedValue<RankedTensorType>>(convertOp.getInput());
        if (!src || getEncoding(src.getType()).getMemSpace() != torq_hl::MemorySpace::Lram)
            return failure();
        auto resultType = dyn_cast<RankedTensorType>(op->getResult(0).getType());
        if (!resultType || getEncoding(resultType).getMemSpace() == torq_hl::MemorySpace::Lram)
            return failure();
        if (!isWorthSwapping(op->getResult(0)))
            return failure();
        FailureOr<RankedTensorType> lramType = lramResultType(src.getType(), resultType);
        if (failed(lramType))
            return failure();

        IRMapping mapping;
        mapping.map(source->get(), src);
        Operation *lramOp = rewriter.clone(*op, mapping);
        rewriter.modifyOpInPlace(lramOp, [&] { lramOp->getResult(0).setType(*lramType); });
        rewriter.replaceOp(
            op, convertTensorToType(
                    rewriter, cast<TypedValue<RankedTensorType>>(lramOp->getResult(0)), resultType
                )
        );
        return success();
    }
};

// Load the XRAM data of a bitcast and view it in LRAM, instead of loading the bitcast:
//   convert(lram, extract_slice(bitcast(x)))  ->  bitcast(convert(lram, extract_slice(x)))
// The loads of x and of its bitcast then read the same value, so EliminateRedundantLramLoads
// can keep one of them. A lookup-table GELU reads its input tile as i16 for the tables and as
// bf16 for the rest.
class SwapInputBitcastAndConvert : public OpRewritePattern<torq_hl::ConvertOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(torq_hl::ConvertOp op, PatternRewriter &rewriter) const override {
        auto resultType = dyn_cast<RankedTensorType>(op.getResult(0).getType());
        if (!resultType || getEncoding(resultType).getMemSpace() != torq_hl::MemorySpace::Lram)
            return failure();
        auto slice = op.getInput().getDefiningOp<tensor::ExtractSliceOp>();
        auto bitcast = slice ? slice.getSource().getDefiningOp<torq_hl::BitcastOp>()
                             : op.getInput().getDefiningOp<torq_hl::BitcastOp>();
        if (!bitcast)
            return failure();
        auto source = dyn_cast<TypedValue<RankedTensorType>>(bitcast.getSource());
        if (!source || getEncoding(source.getType()).getMemSpace() == torq_hl::MemorySpace::Lram)
            return failure();

        TypedValue<RankedTensorType> data = source;
        if (slice) {
            auto sliceType = RankedTensorType::get(
                slice.getType().getShape(), source.getType().getElementType(),
                source.getType().getEncoding()
            );
            data = tensor::ExtractSliceOp::create(
                       rewriter, op.getLoc(), sliceType, source, slice.getMixedOffsets(),
                       slice.getMixedSizes(), slice.getMixedStrides()
            )
                       .getResult();
        }
        // Same shape and element width: the LRAM encoding of the load applies to the data
        auto lramType = RankedTensorType::get(
            resultType.getShape(), data.getType().getElementType(), resultType.getEncoding()
        );
        Value loaded = convertTensorToType(rewriter, data, lramType);
        rewriter.replaceOpWithNewOp<torq_hl::BitcastOp>(op, resultType, loaded);
        return success();
    }
};

// Fold a round trip conversion of the type
//   convert(T1, convert(T2, ... convert(T0, x: T1))) = x
// this pattern also simplifies the special case:
//   convert(T, x: T) = x
class FoldRoundTripConversion : public OpRewritePattern<torq_hl::ConvertOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(torq_hl::ConvertOp op, PatternRewriter &rewriter) const override {

        if (!op.getOutput()) {
            return failure();
        }

        auto inEncoding = getEncoding(op.getInput().getType());
        auto outEncoding = getEncoding(op.getOutput().getType());

        if (inEncoding.getMemSpace() == torq_hl::MemorySpace::Dtcm ||
            outEncoding.getMemSpace() == torq_hl::MemorySpace::Dtcm) {
            // since we don't support swap in/out of DTCM values we don't fold
            // to avoid running out of memory
            return failure();
        }

        if (inEncoding.getMemSpace() == torq_hl::MemorySpace::Itcm ||
            outEncoding.getMemSpace() == torq_hl::MemorySpace::Itcm) {
            // since we don't support swap in/out of ITCM values we don't fold
            // to avoid running out of memory
            return failure();
        }

        Type outType = op.getOutput().getType();
        SmallVector<Value> sameType =
            convertChain(op.getInput(), [&](Value value) { return value.getType() == outType; });

        if (sameType.empty()) {
            return failure();
        }

        rewriter.replaceOp(op, sameType.back());

        return success();
    }
};

// Fold a chain of convert ops into a single convert if the
// source and target destination are in LRAM, e.g. :
// convert(T2, convert(T1, (....convert(T0, x: T1)))) = convert(T2, x: T1)
class FoldLramToLramConversionChain : public OpRewritePattern<torq_hl::ConvertOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(torq_hl::ConvertOp op, PatternRewriter &rewriter) const override {

        if (!op.getOutput()) {
            return failure();
        }

        auto outEncoding = getEncoding(op.getOutput().getType());

        // we only apply this pattern to conversions that output in LRAM
        if (outEncoding.getMemSpace() != torq_hl::MemorySpace::Lram) {
            return failure();
        }

        SmallVector<Value> inLram = convertChain(op.getInput(), [](Value value) {
            return getEncoding(cast<ShapedType>(value.getType())).getMemSpace() ==
                   torq_hl::MemorySpace::Lram;
        });

        // we didn't find a better option
        if (inLram.empty() || inLram.back() == op.getInput()) {
            return failure();
        }

        rewriter.modifyOpInPlace(op, [&] { op.getInputMutable().set(inLram.back()); });

        return success();
    }
};

// True if every use of `value` is a DPS init that its op writes without reading.
static bool isOnlyOverwritten(Value value) {
    bufferization::AnalysisState state{bufferization::BufferizationOptions()};
    return !value.use_empty() && llvm::all_of(value.getUses(), [&](OpOperand &use) {
        auto dstOp = dyn_cast<DestinationStyleOpInterface>(use.getOwner());
        auto bufOp = dyn_cast<bufferization::BufferizableOpInterface>(use.getOwner());
        return dstOp && bufOp && dstOp.isDpsInit(&use) && !bufOp.bufferizesToMemoryRead(use, state);
    });
}

// A convert whose data is never used can be replaced by a tensor.empty of the target type. This is
// the case when the input is (a slice of) a tensor.empty, or when the result only feeds kernel
// inits, which kernels overwrite without reading (e.g. a slice of a loop iter_arg), e.g. :
//
// %0 = tensor.empty() : tensor<..., xram>        (or a loop iter_arg)
// %1 = tensor.extract_slice %0 ...
// %2 = convert(%1) : tensor<..., lram>
//
// becomes
//
// %2 = tensor.empty() : tensor<..., lram>
class FoldConvertOfUnusedData : public OpRewritePattern<torq_hl::ConvertOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(torq_hl::ConvertOp op, PatternRewriter &rewriter) const override {

        if (!op.getOutput()) {
            return failure();
        }

        auto outType = dyn_cast<RankedTensorType>(op.getOutput().getType());
        if (!outType || !outType.hasStaticShape()) {
            return failure();
        }

        if (!isOnlyOverwritten(op.getOutput())) {
            return failure();
        }

        rewriter.replaceOpWithNewOp<tensor::EmptyOp>(
            op, outType.getShape(), outType.getElementType(), outType.getEncoding()
        );

        return success();
    }
};

// When the output of a convert is only used by a tensor.extract_slice, then first perform
// the extract_slice and then the convert, e.g. :
//
// %1 = convert(%0)
// %2 = tensor.extract_slice(%1) {offsets = ..., sizes = ..., strides = ...}
//
// becomes
//
// %1 = tensor.extract_slice(%0) {offsets = ..., sizes = ..., strides = ...}
// %2 = convert(%1)
//
// A rank-reducing slice is swapped only when it crops a dispatch output (see
// getOutputCropCollapse): the slice and the convert keep the unit dims, and a collapse_shape
// drops them after the convert. A static output crop is swapped in place of the convert, without
// the residency check (see swapsAtConvert).

// The LRAM size to size `op` against. With the stream schedule, TileAndFuse sets the tile
// budget on each tile loop and, for the ops it does not tile, on the function: the nearest
// one is the budget the probe sized `op` with. Without it, `lramSize`.
static int64_t lramSizeFor(Operation *op, int64_t lramSize) {
    for (Operation *parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
        if (auto budget = parent->getAttrOfType<IntegerAttr>(kPrefetchTileBudgetAttr)) {
            return static_cast<int64_t>(TorqHw::get().getLramSize()) * budget.getInt() / 100 -
                   HwInfo::nss_max_program_size * 2;
        }
    }
    return lramSize;
}

// Whether `extractOp` is read only by stores to the dispatch output: the crop of an output, e.g.
// the rows a transposed conv computes past the end. Swapping such a slice with the convert before
// it lets the convert write the cropped part straight into the output, instead of storing the
// whole tensor to XRAM and copying the part to the output.
static bool isOutputCrop(tensor::ExtractSliceOp extractOp) {
    using mlir::iree_compiler::IREE::TensorExt::DispatchTensorStoreOp;
    return !extractOp->use_empty() &&
           llvm::all_of(extractOp->getUsers(), llvm::IsaPred<DispatchTensorStoreOp>);
}

// Whether the swap of `extractOp` takes the place of the convert: for an output crop whose
// offsets, sizes and strides are all static. The parent is then freed where the convert freed it,
// so the swap keeps no extra LRAM live and needs no residency check. Elsewhere the swap goes where
// the slice is, which may be later, after other kernels.
static bool swapsAtConvert(tensor::ExtractSliceOp extractOp) {
    return isOutputCrop(extractOp) && extractOp.getOffsets().empty() &&
           extractOp.getSizes().empty() && extractOp.getStrides().empty();
}

// For a static rank-reducing output crop (see isOutputCrop), the reassociation that collapses the
// same slice taken without the rank reduction into it; nothing for any other slice.
static std::optional<SmallVector<ReassociationIndices>>
getOutputCropCollapse(tensor::ExtractSliceOp extractOp) {
    if (!isOutputCrop(extractOp))
        return std::nullopt;
    ArrayRef<int64_t> sizes = extractOp.getStaticSizes();
    if (ShapedType::isDynamicShape(sizes) || !extractOp.getResultType().hasStaticShape())
        return std::nullopt;
    return getReassociationIndicesForCollapse(sizes, extractOp.getResultType().getShape());
}

class SwapExtractAndConvert : public OpRewritePattern<torq_hl::ConvertOp> {
  public:
    SwapExtractAndConvert(MLIRContext *ctx, int64_t lramSize)
        : OpRewritePattern(ctx), lramSize_(lramSize) {}

    LogicalResult matchAndRewrite(torq_hl::ConvertOp op, PatternRewriter &rewriter) const override {

        // only work on tensor converts
        if (!op.getOutput()) {
            return failure();
        }

        // if there is more than one use we cannot swap
        if (!op->hasOneUse()) {
            return failure();
        }

        // check that the user is a tensor.extract_slice
        auto extractOp = dyn_cast<tensor::ExtractSliceOp>(*op->user_begin());
        if (!extractOp) {
            return failure();
        }

        if (auto rejection = getRejection(op, extractOp)) {
            return reject(op, rewriter, *rejection);
        }

        // we insert the swapped operation at the location of the extract op
        // so that we are sure the operands of the extract op are available; a static output crop
        // goes at the location of the convert (see swapsAtConvert)
        rewriter.setInsertionPoint(
            swapsAtConvert(extractOp) ? op.getOperation() : extractOp.getOperation()
        );

        // create an extract slice on the input of the convert
        auto preExtract = tensor::ExtractSliceOp::create(
            rewriter, extractOp.getLoc(), op.getInput(), extractOp.getMixedOffsets(),
            extractOp.getMixedSizes(), extractOp.getMixedStrides()
        );

        // convert back the slice to the type of the original extract slice result; the slice of an
        // output crop is converted with its unit dims, which a collapse_shape then drops
        RankedTensorType resultType = extractOp.getResultType();
        auto fullRankType = RankedTensorType::get(
            preExtract.getResultType().getShape(), resultType.getElementType(),
            resultType.getEncoding()
        );
        Value postConvert = convertTensorToType(rewriter, preExtract.getResult(), fullRankType);
        if (fullRankType != resultType) {
            postConvert = tensor::CollapseShapeOp::create(
                rewriter, extractOp.getLoc(), resultType, postConvert,
                *getOutputCropCollapse(extractOp)
            );
        }

        // use the new converted tensor instead of the original extract_op
        rewriter.replaceOp(extractOp, postConvert);
        rewriter.eraseOp(op);

        LLVM_DEBUG(llvm::dbgs() << "SwapExtractAndConvert: applied\n");

        return success();
    }

    // Why a guard turned the swap down: a short tag for the debug log, and a reason for the
    // pattern driver. A guard returns nothing when it lets the swap through.
    struct Rejection {
        const char *tag;
        const char *reason;
    };

    // Why the swap of the convert `op` and its user `extractOp` is turned down, or nothing if the
    // swap applies. CopySliceInLram asks it too, so that it leaves these slices to the swap.
    std::optional<Rejection>
    getRejection(torq_hl::ConvertOp op, tensor::ExtractSliceOp extractOp) const {
        if (auto rejection = checkSliceAndConsumers(extractOp)) {
            return rejection;
        }
        if (swapsAtConvert(extractOp)) {
            return std::nullopt;
        }
        return checkResidency(op, extractOp);
    }

    // Why the swap would be turned down for `extractOp`, a slice of an LRAM tensor of
    // `parentBytes` that a convert stores to XRAM, as for a parent read in one copy.
    // SinkSliceOutputConvert asks it before it keeps such a tensor in LRAM: without the swap,
    // the slices would still go through XRAM.
    std::optional<Rejection>
    getRejectionForLramParent(tensor::ExtractSliceOp extractOp, int64_t parentBytes) const {
        if (auto rejection = checkSliceAndConsumers(extractOp)) {
            return rejection;
        }
        return checkExtraResidency(extractOp, parentBytes, /*copies=*/1);
    }

  private:
    static std::optional<Rejection> checkSliceAndConsumers(tensor::ExtractSliceOp extractOp) {
        // we support rank reducing extract operations only for an output crop
        if (extractOp.getSource().getType().getRank() !=
                extractOp.getResult().getType().getRank() &&
            !getOutputCropCollapse(extractOp)) {
            return Rejection{"rank reducing", "rank reducing slice"};
        }
        if (auto rejection = checkSliceIsOneBlock(extractOp)) {
            return rejection;
        }
        return checkConsumers(extractOp);
    }

    static LogicalResult
    reject(torq_hl::ConvertOp op, PatternRewriter &rewriter, Rejection rejection) {
        LLVM_DEBUG(llvm::dbgs() << "SwapExtractAndConvert: blocked (" << rejection.tag << ")\n");
        return rewriter.notifyMatchFailure(op, rejection.reason);
    }

    // Kernels join dimensions before they read a tensor. The conv, the depthwise conv and the max
    // pool kernel all join H with W. This works only when the inner one is taken whole. If it is
    // not, the rows do not sit next to each other in memory. Then torq::fuse gives up and stops
    // with "Could not fuse the requested number of dimensions".
    //
    // A slice is safe when it cuts one dimension and takes every inner dimension whole. A halo
    // slab does this. A channel cut does this too. Those are the shapes this pattern is for. A
    // slice that cuts H and W at the same time is not safe. It breaks the conv kernels
    // (test_keras_app.py, the nasnetmobile separable conv layers). We saw this only on a chip with
    // small LRAM, where the compiler tiles both directions.
    //
    // We look at the slice, not at the consumer. Blocking every conv would block the halo slabs
    // too, and those are the case this pattern wins on.
    static std::optional<Rejection> checkSliceIsOneBlock(tensor::ExtractSliceOp extractOp) {

        ArrayRef<int64_t> parentShape = extractOp.getSource().getType().getShape();
        SmallVector<OpFoldResult> sizes = extractOp.getMixedSizes();
        SmallVector<OpFoldResult> strides = extractOp.getMixedStrides();

        // true once we have passed a dimension that the slice cuts
        bool pastCut = false;

        for (auto [dim, parentExtent] : llvm::enumerate(parentShape)) {

            std::optional<int64_t> size = getConstantIntValue(sizes[dim]);
            std::optional<int64_t> stride = getConstantIntValue(strides[dim]);

            if (!size || !stride || ShapedType::isDynamic(parentExtent)) {
                return Rejection{"dynamic slice", "slice is not static"};
            }

            // a stride above one leaves holes inside the dimension
            if (*stride != 1) {
                return Rejection{"stride", "slice skips elements"};
            }

            bool whole = (*size == parentExtent);

            if (pastCut && !whole) {
                return Rejection{"not contiguous", "slice cuts more than one dimension"};
            }

            pastCut = pastCut || !whole;
        }

        return std::nullopt;
    }

    // After the swap the kernel reads a strided LRAM subview instead of a dense buffer. Three
    // kernels cannot do that, and one more gets too big from it.
    //
    // The kernel is not the direct user of the extract_slice. The chain is
    // convert ; extract_slice ; convert ; kernel, so the kernel is two or more hops away. So we
    // follow every torq_hl.convert and check every consumer, not only the first one. One buffer
    // can feed more than one kernel (measured: fma and then table).
    static std::optional<Rejection> checkConsumers(tensor::ExtractSliceOp extractOp) {

        SmallVector<Operation *> worklist(
            extractOp.getResult().getUsers().begin(), extractOp.getResult().getUsers().end()
        );
        SmallPtrSet<Operation *, 8> visited;

        while (!worklist.empty()) {
            Operation *consumer = worklist.pop_back_val();
            if (!visited.insert(consumer).second) {
                continue;
            }

            // torq_hl.elementwiseshift needs its two operands with the same layout (see
            // ElementWiseShiftPattern.cpp), which the swap of only one of them would break
            if (isa<torq_hl::ElementWiseShiftOp>(consumer)) {
                return Rejection{"elementwise", "consumer needs its operands to share strides"};
            }

            // torq_hl.call_program runs an outlined program, and its code lives in DTCM, which is
            // small. Handing it a subview instead of a dense buffer makes that code bigger. Two
            // keras_ops depthwise int8 cases went a few hundred bytes over the DTCM limit this way
            // (dw023_NNR_301..., dw025_NNR_301..., both reported as "Failed to allocate DTCM
            // addresses"). Those cases were hidden behind an xfail until it was lifted. The conv
            // blocks this pattern targets never feed a call_program, so skipping these costs
            // nothing there.
            if (isa<torq_hl::CallProgramOp>(consumer)) {
                return Rejection{"call_program", "consumer is a torq_hl.call_program"};
            }

            // A kernel that needs its innermost dims dense cannot read a slice that cuts
            // inside that block: after the swap the kernel would read the strided subview
            // directly (the round-trip fold removes the converts around the slice), and
            // torq::fuse stops with "Could not fuse the requested number of dimensions".
            if (auto kernel = dyn_cast<torq_hl::KernelInterface>(consumer)) {
                auto kernelEncoding = kernel.getKernelEncoding();
                int64_t denseInnerDims = kernelEncoding.outputEncoding.denseInnerDims;
                for (auto &input : kernelEncoding.inputEncodings) {
                    denseInnerDims = std::max(denseInnerDims, input.encoding.denseInnerDims);
                }
                if (denseInnerDims > 1 &&
                    !sliceKeepsInnerDimsDense(
                        extractOp, extractOp.getSourceType().getShape(), denseInnerDims
                    )) {
                    return Rejection{
                        "dense inner dims", "consumer kernel needs the sliced dims dense"
                    };
                }
            }

            // look through converts: the kernel is behind the convert back to LRAM
            if (isa<torq_hl::ConvertOp>(consumer)) {
                for (Value res : consumer->getResults()) {
                    worklist.append(res.getUsers().begin(), res.getUsers().end());
                }
            }
        }

        return std::nullopt;
    }

    // Without the swap the consumer reads a small dense buffer, the size of the slice, and the
    // parent can move to XRAM and be freed. With the swap the consumer reads a subview, so the
    // whole parent has to stay live while the kernel runs. The allocator counts an alias at the
    // size of its root. That is on purpose, and a comment in VirtualMemory.cpp explains why.
    //
    // So the swap trades DMA for `parent - slice` bytes of peak LRAM. This is a good trade for a
    // halo slab, where the parent is only a little bigger than the slice. It is a bad trade for a
    // channel cut, where the parent is several times bigger. With too many bad trades the
    // allocator runs out of room and fails with "unable to free enough space for results and
    // operands".
    //
    // In a forall that runs its iterations in parallel on the slices, the slices of the parent
    // that the iterations read are all live at the same time without the swap too. So for a
    // broadcast that the forall reads right after it, the waste is the part of the parent that
    // no iteration reads: `parent - copies * slice`, with `copies` from forallSliceCopies. For
    // the halves of a broadcast that two slices read, it is zero.
    std::optional<Rejection>
    checkResidency(torq_hl::ConvertOp op, tensor::ExtractSliceOp extractOp) const {

        auto srcTy = dyn_cast<RankedTensorType>(op.getInput().getType());
        if (!srcTy || !srcTy.hasStaticShape()) {
            return Rejection{"dynamic shape", "dynamic shape, cannot size the residency"};
        }
        int64_t parentBytes =
            srcTy.getNumElements() * llvm::divideCeil(srcTy.getElementTypeBitWidth(), 8);
        return checkExtraResidency(extractOp, parentBytes, forallSliceCopies(op, extractOp));
    }

    // The residency check of checkResidency for a parent of `parentBytes` that the iterations
    // around `extractOp` read in `copies` disjoint slices.
    std::optional<Rejection> checkExtraResidency(
        tensor::ExtractSliceOp extractOp, int64_t parentBytes, int64_t copies
    ) const {
        auto sliceTy = dyn_cast<RankedTensorType>(extractOp.getResult().getType());
        if (!sliceTy || !sliceTy.hasStaticShape()) {
            return Rejection{"dynamic shape", "dynamic shape, cannot size the residency"};
        }
        int64_t sliceBytes =
            sliceTy.getNumElements() * llvm::divideCeil(sliceTy.getElementTypeBitWidth(), 8);
        int64_t extraBytes = std::max<int64_t>(parentBytes - copies * sliceBytes, 0);
        int64_t lramSize = lramSizeFor(extractOp, lramSize_);
        int64_t budget = residencyBudget(lramSize);

        LLVM_DEBUG(
            llvm::dbgs() << "SwapExtractAndConvert: residency parent=" << parentBytes
                         << " slice=" << sliceBytes << " copies=" << copies
                         << " extra=" << extraBytes << " budget=" << budget << " lram=" << lramSize
                         << " type=" << extractOp.getSourceType() << "\n"
        );

        if (extraBytes > budget) {
            return Rejection{"residency", "parent would pin too much extra LRAM"};
        }

        return std::nullopt;
    }

    // How many disjoint slices of the parent the iterations of the foralls around `extractOp`
    // read together, when `op` (the parent) is defined outside them; 1 otherwise.
    //
    // A dimension the slice cuts must be indexed by its own induction variable of such a forall,
    // with a lower bound of 0 and a step equal to the slice size, so that the iterations read
    // side by side slices and never the same element twice. Every other dimension must be taken
    // at a constant offset. E.g. a forall (0) to (128) step (64) around
    // `extract_slice %p[0, 0, %iv] [4, 256, 64]` of a 4x256x128 parent reads 2 copies.
    //
    // Only for a parent that a torq_hl.broadcast produces for this convert alone, and when no
    // kernel runs between `op` and the outermost of these foralls. Without the swap each slice
    // loads its copy while the forall runs and the parent waits in XRAM; with it every swapped
    // parent stays in LRAM at its full size. One broadcast in front of a sliced matmul is worth
    // it, but granting the copies to every channel-split read of a conv chain pinned too many
    // parents at once (xception: LRAM allocation failed with 444560 of 523008 bytes pinned).
    static int64_t forallSliceCopies(torq_hl::ConvertOp op, tensor::ExtractSliceOp extractOp) {

        if (!op.getInput().getDefiningOp<torq_hl::BroadcastOp>() || !op.getInput().hasOneUse())
            return 1;

        Operation *outerForall = op->getBlock()->findAncestorOpInBlock(*extractOp);
        if (!outerForall || !isa<scf::ForallOp>(outerForall) || !op->isBeforeInBlock(outerForall))
            return 1;
        for (Operation *it = op->getNextNode(); it != outerForall; it = it->getNextNode()) {
            bool runsKernel = it->walk([](Operation *nested) {
                                    return isa<torq_hl::KernelInterface>(nested) &&
                                                   !isa<torq_hl::ConvertOp>(nested)
                                               ? WalkResult::interrupt()
                                               : WalkResult::advance();
                                }).wasInterrupted();
            if (runsKernel)
                return 1;
        }

        // the induction variables of the enclosing foralls that do not contain `op`, with their
        // number of iterations
        DenseMap<Value, int64_t> tripCounts;
        DenseMap<Value, int64_t> steps;
        for (auto forallOp = extractOp->getParentOfType<scf::ForallOp>();
             forallOp && !forallOp->isAncestor(op);
             forallOp = forallOp->getParentOfType<scf::ForallOp>()) {
            for (auto [iv, lb, ub, step] : llvm::zip(
                     forallOp.getInductionVars(), forallOp.getMixedLowerBound(),
                     forallOp.getMixedUpperBound(), forallOp.getMixedStep()
                 )) {
                std::optional<int64_t> lbValue = getConstantIntValue(lb);
                std::optional<int64_t> ubValue = getConstantIntValue(ub);
                std::optional<int64_t> stepValue = getConstantIntValue(step);
                if (!lbValue || !ubValue || !stepValue || *lbValue != 0 || *stepValue <= 0) {
                    continue;
                }
                tripCounts[iv] = llvm::divideCeil(*ubValue, *stepValue);
                steps[iv] = *stepValue;
            }
        }
        if (tripCounts.empty()) {
            return 1;
        }

        ArrayRef<int64_t> parentShape = extractOp.getSourceType().getShape();
        int64_t copies = 1;
        SmallPtrSet<Value, 4> usedIvs;
        for (auto [dim, offset, size] :
             llvm::enumerate(extractOp.getMixedOffsets(), extractOp.getMixedSizes())) {
            std::optional<int64_t> sizeValue = getConstantIntValue(size);
            if (!sizeValue) {
                return 1;
            }
            if (getConstantIntValue(offset)) {
                continue;
            }
            auto iv = dyn_cast<Value>(offset);
            if (!iv || !tripCounts.contains(iv) || !usedIvs.insert(iv).second ||
                steps[iv] != *sizeValue || tripCounts[iv] * *sizeValue > parentShape[dim]) {
                return 1;
            }
            copies *= tripCounts[iv];
        }
        return copies;
    }

    // How many bytes of extra LRAM one swap may pin.
    //
    // The budget is a share of LRAM. A chip with less LRAM gets a smaller share.
    //
    // A model does not get smaller when the memory does. It runs the same layers in half the room.
    // So it already sits closer to the ceiling. It has less room to give away. The same share is
    // too much there. Two int8 layer models ran out of LRAM on a 256 KB chip. Both were fine on a
    // 512 KB chip.
    //
    // So we scale the share by this LRAM size over the tuned one, squared. One factor was not
    // enough. Half the LRAM then gets a quarter of the share. The budget itself drops to an
    // eighth, because that quarter is a share of an LRAM that is half as big. On the two chips we
    // have that is 12% of 512 KB and 3% of 256 KB, so 62 KB against 8 KB.
    //
    // A chip with the tuned size or more keeps the plain percentage.
    int64_t residencyBudget(int64_t lramSize) const {

        int64_t budget = (lramSize * clSwapExtractAndConvertMaxWastePercent) / 100;

        // The ratio is at most one here, so this cannot grow the budget. It also cannot overflow:
        // the guard keeps lramSize under the tuned size, and the tuned size cubed still fits in
        // an int64_t.
        if (lramSize < kSwapExtractAndConvertTunedLramSize) {
            budget = (budget * lramSize * lramSize) /
                     (kSwapExtractAndConvertTunedLramSize * kSwapExtractAndConvertTunedLramSize);
        }

        return budget;
    }

    int64_t lramSize_;
};

// Copy a slice of a kernel output in LRAM when the kernel output would otherwise go to XRAM and
// come back as the slice:
//
//   %s = convert(xram, %x : lram)            // store, staged through a dense copy of %x
//   %e = tensor.extract_slice %s[...]
//   %l = convert(lram, %e)                   // load
//
// becomes
//
//   %e = tensor.extract_slice %x[...]        // strided view of %x in LRAM
//   %l = convert(lram, %e)                   // LRAM to LRAM copy of the slice
//
// For the slices that SwapExtractAndConvert turns down, because the consumer kernel cannot read
// the strided view (e.g. the crop of a max pool computed padded, which cuts H and W). The consumer
// still reads a dense LRAM buffer, the same as the load gave it.
//
// The data of %x is not dense (its rows are padded for the kernel that wrote it), so the store
// copies it to a dense LRAM buffer before the DMA. The rewrite replaces that copy, the store and
// the load with one copy of the slice: it saves the two DMAs and never needs more LRAM. A dense
// %x is left alone: the store reads it in place, and keeping it live until the copy would cost
// the size of the slice.
//
// Only when no kernel runs between the store and the load: otherwise %x would stay live in LRAM
// while that kernel runs, instead of waiting in XRAM. And only when SwapExtractAndConvert turns
// the slice down: where it applies, the consumer reads the view and there is no copy at all.
class CopySliceInLram : public OpRewritePattern<torq_hl::ConvertOp> {
  public:
    CopySliceInLram(MLIRContext *ctx, int64_t lramSize)
        : OpRewritePattern(ctx), swap_(ctx, lramSize) {}

    LogicalResult matchAndRewrite(torq_hl::ConvertOp op, PatternRewriter &rewriter) const override {

        if (!op.getOutput() ||
            getEncodingMemorySpace(op.getOutput().getType()) != torq_hl::MemorySpace::Lram) {
            return failure();
        }

        auto extractOp = op.getInput().getDefiningOp<tensor::ExtractSliceOp>();
        if (!extractOp || extractOp.getSourceType().getRank() != extractOp.getType().getRank() ||
            !extractOp.hasUnitStride()) {
            return failure();
        }

        auto storeOp = extractOp.getSource().getDefiningOp<torq_hl::ConvertOp>();
        if (!storeOp || !storeOp.getOutput() ||
            getEncodingMemorySpace(storeOp.getOutput().getType()) == torq_hl::MemorySpace::Lram) {
            return failure();
        }

        auto source = dyn_cast<TypedValue<RankedTensorType>>(storeOp.getInput());
        if (!source || getEncodingMemorySpace(source.getType()) != torq_hl::MemorySpace::Lram) {
            return failure();
        }
        if (isDenseInMemory(source.getType())) {
            return rewriter.notifyMatchFailure(op, "the store reads a dense source in place");
        }
        if (storeOp->hasOneUse() && !swap_.getRejection(storeOp, extractOp)) {
            return rewriter.notifyMatchFailure(op, "left to SwapExtractAndConvert");
        }

        if (storeOp->getBlock() != op->getBlock() || !storeOp->isBeforeInBlock(op)) {
            return rewriter.notifyMatchFailure(op, "store and load are not in the same block");
        }
        for (Operation *it = storeOp->getNextNode(); it != op.getOperation();
             it = it->getNextNode()) {
            if (isa<torq_hl::KernelInterface>(it) && !isa<torq_hl::ConvertOp>(it)) {
                return rewriter.notifyMatchFailure(op, "a kernel runs between store and load");
            }
        }

        rewriter.setInsertionPoint(op);
        auto lramSlice = tensor::ExtractSliceOp::create(
            rewriter, extractOp.getLoc(), source, extractOp.getMixedOffsets(),
            extractOp.getMixedSizes(), extractOp.getMixedStrides()
        );
        rewriter.modifyOpInPlace(op, [&] { op.getInputMutable().set(lramSlice.getResult()); });

        LLVM_DEBUG(llvm::dbgs() << "CopySliceInLram: applied\n");

        return success();
    }

  private:
    SwapExtractAndConvert swap_;
};

//
// Finds a concat operation in XRAM that has been expanded to two tensor.insert_slice
// operations and ensures it is done in LRAM if it is sufficiently small
//
// The IR matches looks like this:
//
//  %empty = tensor.empty(...) in XRAM
//  %insert1 = tensor.insert_slice(%input1, %empty, ...)
//  %insert2 = tensor.insert_slice(%input2, %insert1, ...)
//  %insert3 = tensor.insert_slice(%input3, %insert2, ...)
//  ...
//  %insertN = tensor.insert_slice(%inputN, %insertN-1, ...)
//
//  And substitutes it with:
//
//  %empty_lram = tensor.empty(...) in LRAM
//  %input1_lram = convert(%input1) to LRAM
//  %insert1_lram = tensor.insert_slice(%input1_lram, %empty_lram, ...)
//  %input2_lram = convert(%input2) to LRAM
//  %insert2_lram = tensor.insert_slice(%input2_lram, %insert1_lram, ...)
//  %insert2 = convert(%insert2_lram) back to XRAM
//  ...
//  %insertN = convert(%insertN_lram) to XRAM
//
class KeepConcatInLram : public OpRewritePattern<tensor::InsertSliceOp> {
  public:
    using OpRewritePattern::OpRewritePattern;
    KeepConcatInLram(MLIRContext *ctx, int64_t lramSize)
        : OpRewritePattern(ctx), lramSize_(lramSize) {}

    LogicalResult
    matchAndRewrite(tensor::InsertSliceOp rootOp, PatternRewriter &rewriter) const override {

        // we only work on tensor.insert_slice ops that insert into XRAM tensors
        auto destType = rootOp.getDest().getType();

        if (getEncodingMemorySpace(destType) != torq_hl::MemorySpace::Xram) {
            return failure();
        }

        // the LRAM size of a dynamic shape is unknown
        if (!destType.hasStaticShape()) {
            return failure();
        }

        // do not match if the rootOp source is a compile time constant
        if (isCompileTimeConst(rootOp)) {
            return failure();
        }

        // Only match the last insert_slice of a chain.
        for (auto &use : rootOp.getResult().getUses()) {
            if (isa<tensor::InsertSliceOp>(use.getOwner())) {
                return failure();
            }
        }

        // keep track of the types the chain of insert slice ops
        SmallVector<tensor::InsertSliceOp> insertOps;

        // keep track of the total size of the inputs
        int totalSize = getEncodedTotalSizeBytes(destType);

        auto currentInsert = rootOp;

        // find the whole chain of insert slice ops
        do {
            insertOps.push_back(currentInsert);

            // check we can fit the concat in LRAM
            if (!currentInsert.getSource().getType().hasStaticShape()) {
                return failure();
            }
            totalSize += getEncodedTotalSizeBytes(currentInsert.getSource().getType());

            // Do not pull into LRAM if the source is already LRAM-encoded or
            // comes from a ConvertOp that decodes from LRAM; the kernel
            // already manages its own LRAM allocation for the tile.
            if (getEncodingMemorySpace(currentInsert.getSource().getType()) !=
                torq_hl::MemorySpace::Xram) {
                return failure();
            }
            if (auto convertOp = currentInsert.getSource().getDefiningOp<torq_hl::ConvertOp>()) {
                if (getEncodingMemorySpace(convertOp.getInput().getType()) ==
                    torq_hl::MemorySpace::Lram) {
                    return failure();
                }
            }

            // we cannot fit the whole contact in LRAM so we won't apply this pattern
            if (totalSize > lramSizeFor(rootOp, lramSize_)) {
                return failure();
            }

            currentInsert = currentInsert.getDest().getDefiningOp<tensor::InsertSliceOp>();

            // Every insert before rootOp must only feed the next insert. When a partial result is
            // also read, e.g. for the init of the next tile, the XRAM chain stays live for that
            // user. The LRAM concat then only loads the parts again and stores the whole tensor.
            if (currentInsert && !currentInsert->hasOneUse()) {
                return failure();
            }

        } while (currentInsert);

        // check that we start from an empty op
        auto emptyOp = insertOps.back().getDest().getDefiningOp<tensor::EmptyOp>();

        if (!emptyOp) {
            return failure();
        }

        // When a user writes the other parts, e.g. the tile loop after a peeled first tile, the
        // LRAM concat only loads this part and stores the whole tensor, with rows that no part
        // wrote yet.
        if (!writesWholeDest(insertOps, destType) && isWrittenByUser(rootOp.getResult())) {
            return failure();
        }

        auto newDestEncoding = createDenseEncoding(destType, torq_hl::MemorySpace::Lram);

        auto newDestValue = tensor::EmptyOp::create(
                                rewriter, rootOp.getLoc(), destType.getShape(),
                                destType.getElementType(), newDestEncoding
        )
                                .getResult();

        for (auto insertOp : llvm::reverse(insertOps)) {

            // convert the source to LRAM
            auto sourceType = insertOp.getSource().getType();
            auto lramEncoding = createDenseEncoding(sourceType, torq_hl::MemorySpace::Lram);
            auto newSource = convertTensorToEncoding(rewriter, insertOp.getSource(), lramEncoding);

            // create a new insert slice op that works in LRAM
            auto newInsertOp = tensor::InsertSliceOp::create(
                rewriter, insertOp.getLoc(), newSource, newDestValue, insertOp.getMixedOffsets(),
                insertOp.getMixedSizes(), insertOp.getMixedStrides()
            );

            newDestValue = newInsertOp.getResult();
        }

        // convert back the result to XRAM
        auto finalResult =
            convertTensorToType(rewriter, newDestValue, rootOp.getResult().getType());

        // replace the original insert_slice op result with the final result
        rewriter.replaceOp(rootOp, finalResult);

        return success();
    }

  private:
    // Return true if the sources of `insertOps` have as many elements as `destType`. The parts of
    // a concat or of a tile chain do not overlap, so then the chain writes the whole destination.
    static bool
    writesWholeDest(ArrayRef<tensor::InsertSliceOp> insertOps, RankedTensorType destType) {
        int64_t written = 0;
        for (auto insertOp : insertOps) {
            auto sourceType = insertOp.getSourceType();
            if (!sourceType.hasStaticShape())
                return false;
            written += sourceType.getNumElements();
        }
        return destType.hasStaticShape() && written == destType.getNumElements();
    }

    // Return true if a user of `value` can write into it: a loop that takes it as an init (scf.for,
    // scf.forall, scf.while), or a destination-style op that takes it as an init.
    static bool isWrittenByUser(Value value) {
        for (OpOperand &use : value.getUses()) {
            Operation *owner = use.getOwner();
            if (isa<LoopLikeOpInterface>(owner))
                return true;
            auto dstOp = dyn_cast<DestinationStyleOpInterface>(owner);
            if (dstOp && dstOp.isDpsInit(&use))
                return true;
        }
        return false;
    }

    int64_t lramSize_;
};

// Insert an LRAM tensor into another LRAM tensor in LRAM, when both are stored to XRAM only for
// the insert:
//
//   %xs = convert(xram, %x : lram)                   // store
//   %ds = convert(xram, %d : lram)                   // store
//   %r  = tensor.insert_slice %xs into %ds[...]      // in XRAM
//
// becomes
//
//   %s  = tensor.extract_slice %d[...]               // strided view of %d in LRAM
//   %c  = convert(%s, %x)                            // LRAM to LRAM copy of %x into %d
//   %rl = tensor.insert_slice %c into %d[...]        // in place, no copy
//   %r  = convert(xram, %rl)
//
// E.g. the pad of a max pool or depthwise conv input: %d is the fill, %x the input. When %r is
// only loaded back to LRAM, FoldRoundTripConversion then removes the last store and the load, so
// the two stores, the copy in XRAM and the load become one copy in LRAM.
//
// %x may also be in XRAM already, without a store, e.g. the channels of a pool input that an
// earlier loop wrote. The convert then loads %x into its place in %d, and the store of %d, the copy
// in XRAM and the load of %r go away.
//
// Only for a dense %d: the users that read the load of %r then read %d, and the load gave them a
// dense buffer.
//
// %x and %d are live together until the copy, so their sum must fit in LRAM. And no kernel other
// than the producers of %x and %d may run between the first store and the insert: that kernel
// would run with %x or %d live in LRAM, where it used to wait in XRAM.
class InsertSliceInLram : public OpRewritePattern<tensor::InsertSliceOp> {
  public:
    InsertSliceInLram(MLIRContext *ctx, int64_t lramSize)
        : OpRewritePattern(ctx), lramSize_(lramSize) {}

    LogicalResult
    matchAndRewrite(tensor::InsertSliceOp op, PatternRewriter &rewriter) const override {

        if (getEncodingMemorySpace(op.getDest().getType()) != torq_hl::MemorySpace::Xram ||
            !op.hasUnitStride() || op.getSourceType().getRank() != op.getDestType().getRank()) {
            return failure();
        }

        auto sourceStore = getStoreOfLram(op.getSource());
        auto destStore = getStoreOfLram(op.getDest());
        if (!destStore || (!sourceStore && getEncodingMemorySpace(op.getSourceType()) !=
                                               torq_hl::MemorySpace::Xram)) {
            return failure();
        }

        auto source = cast<TypedValue<RankedTensorType>>(
            sourceStore ? sourceStore.getInput() : op.getSource()
        );
        auto dest = cast<TypedValue<RankedTensorType>>(destStore.getInput());
        if (!source.getType().hasStaticShape() || !dest.getType().hasStaticShape()) {
            return failure();
        }
        // The users of the insert then read %d, where they used to read a load of %r. The load
        // gave them a dense buffer, so %d must be dense too.
        if (!isDenseInMemory(dest.getType())) {
            return rewriter.notifyMatchFailure(op, "dest is not dense");
        }

        // A source in XRAM is first loaded to a dense LRAM buffer, live with %d during the copy.
        int64_t bytes =
            getEncodedTotalSizeBytes(source.getType()) + getEncodedTotalSizeBytes(dest.getType());
        if (bytes > lramSizeFor(op, lramSize_)) {
            return rewriter.notifyMatchFailure(op, "source and dest do not fit in LRAM together");
        }

        if ((sourceStore && sourceStore->getBlock() != op->getBlock()) ||
            destStore->getBlock() != op->getBlock()) {
            return rewriter.notifyMatchFailure(op, "stores and insert are not in the same block");
        }
        Operation *first = sourceStore && sourceStore->isBeforeInBlock(destStore)
                               ? sourceStore.getOperation()
                               : destStore.getOperation();
        for (Operation *it = first->getNextNode(); it != op.getOperation();
             it = it->getNextNode()) {
            if (isa<torq_hl::KernelInterface>(it) && !isa<torq_hl::ConvertOp>(it) &&
                it != source.getDefiningOp() && it != dest.getDefiningOp()) {
                return rewriter.notifyMatchFailure(op, "a kernel runs between store and insert");
            }
        }

        // Copy %x into its place in %d with an explicit convert. Without it, the bufferization
        // makes the producer of %x write in place into %d, at the strides of %d, which a kernel
        // may not support (a max pool output must have dense rows) or run much slower with (a
        // transpose). %s gets the strides of %d in its type: with the same type as %x, the
        // convert would fold away as a no-op.
        auto loc = op.getLoc();
        auto slotEncoding = torq_hl::TensorEncodingAttr::get(
            rewriter.getContext(), torq_hl::MemorySpace::Lram, op.getSourceType().getShape(),
            getEncodedStridesElements(dest.getType()), /* padding = */ 0
        );
        auto slotType = RankedTensorType::get(
            op.getSourceType().getShape(), op.getSourceType().getElementType(), slotEncoding
        );
        auto slot = tensor::ExtractSliceOp::create(
            rewriter, loc, slotType, dest, op.getMixedOffsets(), op.getMixedSizes(),
            op.getMixedStrides()
        );
        auto copy = torq_hl::ConvertOp::create(
            rewriter, loc, slot.getType(), slot.getResult(), source,
            /* requirements = */ nullptr, /* encoding = */ getEncoding(slot.getType())
        );
        auto lramInsert = tensor::InsertSliceOp::create(
            rewriter, loc, copy.getResult(0), dest, op.getMixedOffsets(), op.getMixedSizes(),
            op.getMixedStrides()
        );
        rewriter.replaceOp(op, convertTensorToType(rewriter, lramInsert.getResult(), op.getType()));

        LLVM_DEBUG(llvm::dbgs() << "InsertSliceInLram: applied\n");

        return success();
    }

  private:
    // The convert that stores an LRAM tensor to `value`, if `value` has no other user.
    static torq_hl::ConvertOp getStoreOfLram(Value value) {
        auto convertOp = value.getDefiningOp<torq_hl::ConvertOp>();
        if (!convertOp || !convertOp->hasOneUse() || !convertOp.getOutput() ||
            getEncodingMemorySpace(convertOp.getInput().getType()) != torq_hl::MemorySpace::Lram ||
            getEncodingMemorySpace(convertOp.getOutput().getType()) != torq_hl::MemorySpace::Xram) {
            return {};
        }
        return convertOp;
    }

    int64_t lramSize_;
};

// Fold duplicate conversions where two convert ops convert the same input tensor
// %extracted_slice_38 = tensor.extract_slice
// %123 = torq_hl.convert out(%122 : tensor<1x1x89928xbf16, #torq_hl<enc mem_space = lram>>)
// in(%extracted_slice_38 : tensor<1x1x89928xbf16>) %125 = torq_hl.convert out(%124 :
// tensor<1x1x89928xbf16, #torq_hl<enc mem_space = lram>>) in(%extracted_slice_38 :
// tensor<1x1x89928xbf16>) %126 = "torq_hl.mul"(%119, %121, %123, %125)
// --> fold to %126 = "torq_hl.mul"(%119, %121, %123, %123)
// to reduce lram usage

class FoldDuplicateConversion : public OpRewritePattern<torq_hl::ConvertOp> {
  public:
    using OpRewritePattern::OpRewritePattern;

    LogicalResult matchAndRewrite(torq_hl::ConvertOp op, PatternRewriter &rewriter) const override {

        Value currentOutput = op.getOutput();

        auto inEncoding = getEncoding(op.getInput().getType());
        auto outEncoding = getEncoding(op.getOutput().getType());

        if (inEncoding.getMemSpace() != torq_hl::MemorySpace::Xram ||
            outEncoding.getMemSpace() != torq_hl::MemorySpace::Lram) {
            return failure();
        }

        for (auto use : currentOutput.getUsers()) {

            Value lhs, rhs;

            if (isa<torq_hl::MulOp>(use)) {
                lhs = dyn_cast<torq_hl::MulOp>(use).getInput1();
                rhs = dyn_cast<torq_hl::MulOp>(use).getInput2();
            }
            else if (isa<torq_hl::AddOp>(use)) {
                lhs = dyn_cast<torq_hl::AddOp>(use).getInput1();
                rhs = dyn_cast<torq_hl::AddOp>(use).getInput2();
            }
            else if (isa<torq_hl::ElementWiseBinaryOp>(use)) {
                lhs = dyn_cast<torq_hl::ElementWiseBinaryOp>(use).getInput1();
                rhs = dyn_cast<torq_hl::ElementWiseBinaryOp>(use).getInput2();
            }
            else {
                continue;
            }

            // if both lhs and rhs defining Op are convertOp
            // check if two convertOp input is the same tensor
            // if so, we can replace one of the convertOp output with the other
            auto lhsConvertOp = lhs.getDefiningOp<torq_hl::ConvertOp>();
            auto rhsConvertOp = rhs.getDefiningOp<torq_hl::ConvertOp>();

            if (lhsConvertOp && rhsConvertOp) {
                if (lhsConvertOp == rhsConvertOp) {
                    return failure();
                }

                Value lhsInput = lhsConvertOp.getInput();
                Value rhsInput = rhsConvertOp.getInput();

                // the kept output must be usable in place of the dropped one
                if (lhsInput == rhsInput &&
                    lhsConvertOp.getOutput().getType() == rhsConvertOp.getOutput().getType()) {

                    if (lhsConvertOp == op) {
                        rewriter.replaceAllUsesWith(
                            rhsConvertOp.getOutput(), lhsConvertOp.getOutput()
                        );
                    }
                    else {
                        rewriter.replaceAllUsesWith(
                            lhsConvertOp.getOutput(), rhsConvertOp.getOutput()
                        );
                    }

                    return success();
                }
            }
        }
        return failure();
    }
};

// A load of slice-invariant data that every slice of `forallOp` would make: its input comes from
// outside the forall, it has a private init and only kernels read it.
static bool isSliceInvariantLoad(torq_hl::ConvertOp op, scf::ForallOp forallOp) {
    if (!op.getOutput() ||
        getEncodingMemorySpace(op.getOutput().getType()) != torq_hl::MemorySpace::Lram ||
        !forallOp.isDefinedOutsideOfLoop(op.getInput())) {
        return false;
    }

    auto emptyOp = op.getInit().getDefiningOp<tensor::EmptyOp>();
    if (!emptyOp || !emptyOp->hasOneUse() || emptyOp->getNumOperands() != 0) {
        return false;
    }

    return llvm::all_of(op.getOutput().getUses(), [](OpOperand &use) {
        auto kernel = dyn_cast<torq_hl::KernelInterface>(use.getOwner());
        return kernel && kernel.isDpsInput(&use);
    });
}

// Move a load to LRAM whose input does not depend on the slice out of the scf.forall that
// LinalgSlicing builds. Inside the forall every slice loads its own copy of the same data. The
// slices share LRAM, so after the move they read one buffer: one DMA instead of one per slice,
// and one copy's worth of LRAM. It also puts the load next to its producer, where
// FoldRoundTripConversion can drop an LRAM -> XRAM -> LRAM round trip.
//
// Only loads nobody writes to move. A kernel that took the converted value as its init would
// write the shared buffer from every slice at once.
//
// Only a forall whose slices run one kernel, not counting the table lookups after it, or one
// table lookup alone qualifies. In a chain of kernels (a coalesced elementwise chain, say) the
// per-slice load lives only around the kernel that reads it, while the shared one stays resident
// across the whole chain, and the extra residency makes the LRAM planner spill. A lookup after the
// kernel (the SiLU in the fuse group of a conv) only reads the slice output, and its LUT is in the
// slice configuration, not in LRAM: keeping the shared load resident across it costs less than one
// copy of the load per slice. A lookup alone shares only its small scale and bias loads.
//
// The default LICM (moveLoopInvariantCode on the loop interface) would also move every pure op,
// including the tensor.empty output inits of the kernels, and all slices would then write one
// buffer. So only these loads and their inits move.
static size_t hoistSliceInvariantLoads(Operation *root) {
    size_t numMoved = 0;

    root->walk([&](scf::ForallOp forallOp) {
        size_t kernels = 0;
        size_t lookups = 0;
        for (Operation &op : forallOp.getBody()->without_terminator()) {
            if (isa<torq_hl::TableOp>(op))
                ++lookups;
            else if (isa<torq_hl::KernelInterface>(op) && !isa<torq_hl::ConvertOp>(op))
                ++kernels;
        }
        if (kernels != 1 && !(kernels == 0 && lookups == 1)) {
            return;
        }

        // The init of such a load has no operands, so it moves first, and the load follows.
        auto shouldMove = [&](Operation *op, Region *) {
            if (auto load = dyn_cast<torq_hl::ConvertOp>(op)) {
                return isSliceInvariantLoad(load, forallOp);
            }
            auto emptyOp = dyn_cast<tensor::EmptyOp>(op);
            if (!emptyOp || !emptyOp->hasOneUse()) {
                return false;
            }
            auto load = dyn_cast<torq_hl::ConvertOp>(*emptyOp->user_begin());
            return load && load.getInit() == emptyOp.getResult() &&
                   isSliceInvariantLoad(load, forallOp);
        };
        numMoved += moveLoopInvariantCode(
            forallOp.getLoopRegions(),
            [&](Value value, Region *) { return forallOp.isDefinedOutsideOfLoop(value); },
            shouldMove, [&](Operation *op, Region *) { forallOp.moveOutOfLoop(op); }
        );
    });
    return numMoved;
}

// True when no kernel or loop runs between `first` and `second`, in this order in one block.
static bool runsRightAfter(Operation *first, Operation *second) {
    for (Operation *op = first->getNextNode(); op != second; op = op->getNextNode()) {
        if (!op || isa<scf::ForallOp, scf::ForOp>(op) ||
            (isa<torq_hl::KernelInterface>(op) && !isa<torq_hl::ConvertOp>(op)))
            return false;
    }
    return true;
}

// The loads of `result`, the XRAM result of the slice forall `forallOp`: its users, the users of
// a view of it (getFullViewSource), and the users of the slices of it that the slices of the next
// forall take. Fails when such a slice would still go through XRAM with the result in LRAM
// (`swap` turns down reading it in place), when a kernel runs between the two foralls, which would
// keep the whole result live in LRAM, or when the result has more than one view.
static FailureOr<SmallVector<Operation *>>
collectResultLoads(OpResult result, scf::ForallOp forallOp, const SwapExtractAndConvert &swap) {
    auto type = cast<RankedTensorType>(result.getType());
    if (!type.hasStaticShape())
        return failure();
    int64_t bytes = type.getNumElements() * llvm::divideCeil(type.getElementTypeBitWidth(), 8);
    SmallVector<Operation *> loads;
    bool hasView = false;
    for (OpOperand &use : result.getUses()) {
        Operation *user = use.getOwner();
        // SwapAliasingOpAndConvert applies a view to the LRAM result only when the view is the
        // only user of the store after the forall. The loads and slices of the result fold away,
        // so one view gets there, but two never do.
        if (getFullViewSource(user) == &use) {
            if (hasView)
                return failure();
            hasView = true;
            llvm::append_range(loads, user->getResult(0).getUsers());
            continue;
        }
        auto extract = dyn_cast<tensor::ExtractSliceOp>(user);
        if (!extract) {
            loads.push_back(user);
            continue;
        }
        auto reader = dyn_cast<scf::ForallOp>(extract->getParentOp());
        if (!reader || reader->getBlock() != forallOp->getBlock() ||
            !runsRightAfter(forallOp, reader) || swap.getRejectionForLramParent(extract, bytes))
            return failure();
        llvm::append_range(loads, extract->getUsers());
    }
    return loads;
}

// The other end of hoistSliceInvariantLoads. Inside the scf.forall that LinalgSlicing builds,
// every slice stores its LRAM result to XRAM, and the ops after the forall load the whole result
// back to LRAM, or the slices of the next forall load their parts of it. When every user of the
// forall result is such a load feeding a kernel, collect the slices' results in an LRAM tensor
// instead and store it once after the forall. FoldRoundTripConversion then drops that store
// against the loads (after SwapExtractAndConvert for the parts), so the result stays in LRAM
// like it does without slicing.
class SinkSliceOutputConvert : public OpRewritePattern<torq_hl::ConvertOp> {
  public:
    SinkSliceOutputConvert(MLIRContext *ctx, int64_t lramSize)
        : OpRewritePattern(ctx), swap_(ctx, lramSize) {}

    LogicalResult matchAndRewrite(torq_hl::ConvertOp op, PatternRewriter &rewriter) const override {

        auto forallOp = dyn_cast<scf::ForallOp>(op->getParentOp());
        if (!forallOp || !op.getOutput() || !op->hasOneUse()) {
            return failure();
        }

        if (getEncodingMemorySpace(op.getInput().getType()) != torq_hl::MemorySpace::Lram ||
            getEncodingMemorySpace(op.getOutput().getType()) != torq_hl::MemorySpace::Xram) {
            return failure();
        }

        auto insertOp = dyn_cast<tensor::ParallelInsertSliceOp>(*op->user_begin());
        if (!insertOp) {
            return failure();
        }

        // the shared output must only collect the slices, not be read inside the forall
        auto sharedOut = cast<BlockArgument>(insertOp.getDest());
        if (!sharedOut.hasOneUse()) {
            return failure();
        }

        OpResult result = forallOp.getTiedOpResult(forallOp.getTiedOpOperand(sharedOut));
        if (result.use_empty()) {
            return failure();
        }
        // Each load must feed kernels directly. A load that feeds an insert_slice (a concat
        // KeepConcatInLram moved to LRAM) would make the slices write into the whole concat,
        // which then stays pinned in LRAM while they run.
        FailureOr<SmallVector<Operation *>> loads = collectResultLoads(result, forallOp, swap_);
        if (failed(loads)) {
            return failure();
        }
        bool readBySlices = llvm::any_of(result.getUsers(), [](Operation *user) {
            return isa<tensor::ExtractSliceOp>(user);
        });
        for (Operation *user : *loads) {
            auto load = dyn_cast<torq_hl::ConvertOp>(user);
            if (!load || !load.getOutput() ||
                getEncodingMemorySpace(load.getOutput().getType()) != torq_hl::MemorySpace::Lram) {
                return failure();
            }
            for (OpOperand &use : load.getOutput().getUses()) {
                auto consumer = dyn_cast<torq_hl::KernelInterface>(use.getOwner());
                if (!consumer || isa<torq_hl::ConvertOp>(use.getOwner()) ||
                    !consumer.isDpsInput(&use)) {
                    return failure();
                }
            }
        }

        auto xramType = cast<RankedTensorType>(result.getType());
        if (!xramType.hasStaticShape()) {
            return failure();
        }
        auto lramType = createRankedTensorTypeWithEncoding(
            xramType, createDenseEncoding(xramType, torq_hl::MemorySpace::Lram)
        );

        // The kernel will write straight into its part of the shared tensor, so the subview
        // must meet its output encoding. A part that needs padding would spill into the next
        // slice's part.
        auto kernel = op.getInput().getDefiningOp<torq_hl::KernelInterface>();
        if (!kernel) {
            return failure();
        }
        torq_hl::KernelTensorEncoding outEncoding = kernel.getKernelEncoding().outputEncoding;
        auto partType = cast<RankedTensorType>(op.getInput().getType());
        bool partNeedsPadding = outEncoding.paddingAlign != 0 &&
                                (!partType.hasStaticShape() ||
                                 partType.getNumElements() % outEncoding.paddingAlign != 0);
        auto outRequirements = torq_hl::toTensorEncodingRequirementsAttr(outEncoding);
        if (partNeedsPadding || !checkTypeMatchesEncodingRequirements(lramType, outRequirements)) {
            return failure();
        }
        // The kernel writes its part densely, so the part must be one contiguous block of the
        // shared tensor: every dim inside the outermost non-unit one taken whole, unit strides.
        // A cut inner dim (batch matmul slices the innermost one) would interleave the slices.
        ArrayRef<int64_t> sharedShape = lramType.getShape();
        ArrayRef<int64_t> sizes = insertOp.getStaticSizes();
        bool insideBlock = false;
        for (auto [dim, size] : llvm::enumerate(sizes)) {
            if (insertOp.getStaticStrides()[dim] != 1 ||
                (insideBlock && size != sharedShape[dim])) {
                return failure();
            }
            insideBlock |= size != 1;
        }
        if (!sliceKeepsInnerDimsDense(insertOp, sharedShape, outEncoding.denseInnerDims)) {
            return failure();
        }

        rewriter.setInsertionPoint(forallOp);
        Value lramInit = tensor::EmptyOp::create(
            rewriter, forallOp.getLoc(), lramType.getShape(), lramType.getElementType(),
            lramType.getEncoding()
        );

        rewriter.modifyOpInPlace(forallOp, [&] {
            forallOp.getTiedOpOperand(sharedOut)->set(lramInit);
            sharedOut.setType(lramType);
            result.setType(lramType);
        });
        rewriter.modifyOpInPlace(insertOp, [&] { insertOp.getSourceMutable().set(op.getInput()); });
        rewriter.eraseOp(op);

        rewriter.setInsertionPointAfter(forallOp);
        Value stored =
            convertTensorToType(rewriter, cast<TypedValue<RankedTensorType>>(result), xramType);
        rewriter.replaceAllUsesExcept(result, stored, stored.getDefiningOp());

        LLVM_DEBUG(
            llvm::dbgs() << "SinkSliceOutputConvert: applied"
                         << (readBySlices ? ", read in place by the next forall" : "") << "\n"
        );
        return success();
    }

  private:
    // Asked whether the slices of the next forall can read the result in place
    SwapExtractAndConvert swap_;
};

class FoldConvertPass : public impl::FoldConvertBase<FoldConvertPass> {
  public:
    using FoldConvertBase<FoldConvertPass>::FoldConvertBase;
    FoldConvertPass(const FoldConvertPass &pass) {
        this->lramSize = pass.lramSize;
        this->shareSliceInputs = pass.shareSliceInputs;
        this->shareSliceOutputs = pass.shareSliceOutputs;
    }
    void runOnOperation() override;
};

void FoldConvertPass::runOnOperation() {
    assert(this->lramSize > 0 && "LRAM size must be greater than 0");
    MLIRContext *ctx = getOperation().getContext();

    RewritePatternSet patterns(ctx);
    patterns.add<FoldConvertChainWithKernel>(ctx, this->lramSize);
    patterns.add<FoldConvertOfEmpty>(ctx);
    patterns.add<FoldRoundTripConversion>(ctx);
    patterns.add<SwapAliasingOpAndConvert>(ctx);
    patterns.add<SwapInputBitcastAndConvert>(ctx);
    patterns.add<FoldLramToLramConversionChain>(ctx);
    // KeepConcatInLram and SwapExtractAndConvert size each op against the tile budget of its
    // tile loop (see lramSizeFor), or the real pipeline would keep more data in LRAM than the
    // probe that sized the tiles.
    patterns.add<KeepConcatInLram>(ctx, this->lramSize);
    patterns.add<InsertSliceInLram>(ctx, this->lramSize);
    patterns.add<FoldDuplicateConversion>(ctx);
    if (this->shareSliceOutputs) {
        patterns.add<SinkSliceOutputConvert>(ctx, this->lramSize);
    }

    // This pattern used to be disabled here with `#if 0`. The reason given at that time was:
    //
    //   This pattern creates a situation where elementwise ops have inputs with different
    //   encodings (strides), which is not supported yet.
    //
    // Three kernels need matching strides: a two-tensor torq_hl.add, torq_hl.elementwisebinary
    // and torq_hl.elementwiseshift. The pattern now skips the rewrite when one of them consumes
    // the slice. A second guard limits the extra LRAM the swap keeps live, which is what broke
    // efficientnetb0. Both guards are inside the pattern, each with its own comment.
    patterns.add<SwapExtractAndConvert>(ctx, this->lramSize);
    patterns.add<CopySliceInLram>(ctx, this->lramSize);

    FrozenRewritePatternSet frozenPatterns(std::move(patterns));
    if (failed(applyPatternsGreedily(getOperation(), frozenPatterns))) {
        return signalPassFailure();
    }

    // Hoist after the patterns, so the LRAM output buffers SinkSliceOutputConvert creates in front
    // of a forall come before the loads moved there: the LRAM planner is sensitive to that order
    // (hoisting first makes xception block2_sepconv1 22% slower). Then run the patterns again
    // for the round trips the hoist exposes.
    if (this->shareSliceInputs && hoistSliceInvariantLoads(getOperation()) > 0 &&
        failed(applyPatternsGreedily(getOperation(), frozenPatterns))) {
        return signalPassFailure();
    }

    // Run last so the patterns above still see the original memory spaces of the converts.
    RewritePatternSet unusedDataPatterns(ctx);
    unusedDataPatterns.add<FoldConvertOfUnusedData>(ctx);
    if (failed(applyPatternsGreedily(getOperation(), std::move(unusedDataPatterns)))) {
        return signalPassFailure();
    }
}

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createFoldConvertPass(int64_t lramSize, SliceBufferSharing sliceBufferSharing) {
    return std::make_unique<FoldConvertPass>(FoldConvertOptions{
        lramSize, sliceBufferSharing != SliceBufferSharing::None,
        sliceBufferSharing == SliceBufferSharing::InputsAndOutputs ||
            sliceBufferSharing == SliceBufferSharing::InputsAndOutputsAcrossLoops
    });
}

} // namespace mlir::syna::torq
