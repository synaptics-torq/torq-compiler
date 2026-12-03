// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "torq/Codegen/OutlineUtils.h"
#include "torq/Dialect/TorqHL/TorqHLDialect.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/ExecutorAssignment.h"
#include "torq/Utils/MemoryUtils.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"

#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"
#include "llvm/Support/LogicalResult.h"

#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Dialect/Flow/IR/FlowDialect.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"

#define DEBUG_TYPE "torq-assign-operations-to-cpu-programs"

using namespace ::mlir::iree_compiler;

namespace mlir::syna::torq {

namespace {

struct OutliningGroup {
    Operation *root;
    SmallVector<Operation *> toOutline;
    torq_hl::Executor executor;
    std::string name;
    int programId;

    InFlightDiagnostic emitError(Location loc, const Twine &message) {
        auto diag = mlir::emitError(loc, message);

        diag.attachNote(root->getLoc())
            .append("Program root operation")
            .appendOp(*root, OpPrintingFlags());

        diag.attachNote(std::nullopt).append("Operations included in outlined program:");

        for (auto op : toOutline) {
            diag.attachNote(std::nullopt).appendOp(*op, OpPrintingFlags());
        }

        return diag;
    }
};

class AssignOperationsToCpuProgramsPass
    : public impl::AssignOperationsToCpuProgramsBase<AssignOperationsToCpuProgramsPass> {
  public:
    AssignOperationsToCpuProgramsPass(const AssignOperationsToCpuProgramsOptions &options) {
        this->disableCSS.setValue(options.disableCSS);
        this->disableHost.setValue(options.disableHost);
    }

    void runOnOperation() override;

  private:
    FailureOr<SmallVector<OutliningGroup>>
    createOutliningGroups(Region *region, int nextProgramId = 0);
};

FailureOr<SmallVector<OutliningGroup>>
AssignOperationsToCpuProgramsPass::createOutliningGroups(Region *region, int nextProgramId) {

    // find all the operation that we don't want to outline
    DenseSet<Operation *> noOutlineOps;

    for (auto &op : region->getOps()) {

        if (isa<IREE::TensorExt::DispatchTensorLoadOp>(op)) {

            noOutlineOps.insert(&op);

            // exclude all operations that are used perform the load
            SetVector<Operation *> upstreamOps;
            if (failed(getBackwardSlice(&op, &upstreamOps))) {
                return failure();
            }
            noOutlineOps.insert(upstreamOps.begin(), upstreamOps.end());
        }
        else if (auto storeOp = dyn_cast<IREE::TensorExt::DispatchTensorStoreOp>(op)) {

            noOutlineOps.insert(&op);

            // exclude all operations use the resulting value of the store
            SetVector<Operation *> downstreamOps;
            getForwardSlice(&op, &downstreamOps);
            noOutlineOps.insert(downstreamOps.begin(), downstreamOps.end());

            // exclude all the operations that are used to compute the target of the store
            if (auto targetOp = storeOp.getTarget().getDefiningOp()) {
                SetVector<Operation *> upstreamOps;
                if (failed(getBackwardSlice(targetOp, &upstreamOps))) {
                    return failure();
                }
                noOutlineOps.insert(upstreamOps.begin(), upstreamOps.end());
                noOutlineOps.insert(targetOp);
            }
        }
        // these operations do not need to be executed on CSS (they are no-op or can be done with
        // the DMA engine or will be folded away when we unroll loops)
        else if (isa<arith::ConstantOp, tensor::EmptyOp, tensor::InsertSliceOp,
                     tensor::ExtractSliceOp, func::ReturnOp, tensor::ParallelInsertSliceOp,
                     tensor::CollapseShapeOp, tensor::ExpandShapeOp, tensor::ReshapeOp,
                     affine::AffineApplyOp, affine::AffineMaxOp, affine::AffineMinOp>(op)) {
            noOutlineOps.insert(&op);
        }
        // Leave concat on the default Slice/NSS path unless it was explicitly
        // reassigned to CSS/Host. The later NSS lowering can handle these ops,
        // while outlining them here forces an unnecessary CSS fallback.
        else if (isa<tensor::ConcatOp>(op) && getTargetExecutor(&op) == torq_hl::Executor::Slice) {
            noOutlineOps.insert(&op);
        }
        else if (op.getDialect()->getNamespace() == torq_hl::TorqHLDialect::getDialectNamespace() &&
                 !isa<torq_hl::ExternalCallOp>(op)) {
            noOutlineOps.insert(&op);
        }
        else if (op.getDialect()->getNamespace() ==
                 bufferization::BufferizationDialect::getDialectNamespace()) {
            noOutlineOps.insert(&op);
        }
        else if (auto applyOp = dyn_cast<affine::AffineApplyOp>(op)) {

            // if the operands of the applyOp are not iteration variables of an SCF, then
            // consider this operation for outlining, otherwise do not consider it as when
            // we will unroll the loop to run it on NSS we will be able to constant fold
            // this operation
            for (auto operand : applyOp->getOperands()) {
                if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
                    if (blockArg.getOwner()->getParentOp()->getDialect()->getNamespace() !=
                        scf::SCFDialect::getDialectNamespace()) {
                        continue;
                    }
                }
            }

            noOutlineOps.insert(&op);
        }
    }

    LLVM_DEBUG({
        llvm::dbgs() << "Ops that can't be outlined:\n";
        for (auto op : noOutlineOps) {
            op->dump();
        }
        llvm::dbgs() << "\n";
    });

    // create an outlining group for each operator that we can outline
    SmallVector<OutliningGroup> groups;

    for (auto &op : region->getOps()) {

        if (noOutlineOps.contains(&op)) {
            continue;
        }
        else if (op.getDialect()->getNamespace() == scf::SCFDialect::getDialectNamespace()) {

            for (auto &nestedRegion : op.getRegions()) {
                auto maybeGroups = createOutliningGroups(&nestedRegion, nextProgramId);
                if (failed(maybeGroups)) {
                    return failure();
                }
                groups.append(maybeGroups->begin(), maybeGroups->end());
                nextProgramId += maybeGroups->size();
            }
        }
        else {

            torq_hl::Executor executor;

            if (isa<torq_hl::ExternalCallOp>(op)) {
                if (disableCSS)
                    return op.emitError("external functions require CSS execution");
                executor = torq_hl::Executor::CSS;
            }
            else if (!disableCSS) {
                executor = getTargetExecutor(&op, torq_hl::Executor::CSS);
            }
            else if (!disableHost) {
                executor = getTargetExecutor(&op, torq_hl::Executor::Host);
            }
            else {
                return op.emitError("Unable to find executor for op");
            }

            // Skip outlining for non-CPU executors (Slice/NSS have their own lowering)
            if (executor != torq_hl::Executor::CSS && executor != torq_hl::Executor::Host) {
                continue;
            }

            std::string executableName = llvm::formatv(
                "{0}_{1}_{2}", torq_hl::stringifyExecutor(executor), op.getName(), nextProgramId
            );

            groups.push_back({&op, {&op}, executor, executableName, nextProgramId});

            nextProgramId++;
        }
    }

    LLVM_DEBUG({
        llvm::dbgs() << "Ops to outline:\n";
        for (auto group : groups) {
            group.root->dump();
        }
        llvm::dbgs() << "\n";
    });

    return groups;
}

static void fuseScalarConstantsInGroups(SmallVector<OutliningGroup> &groups) {

    for (auto &group : groups) {
        // copy all the scalar constant used in the operation in the program (this is an
        // optimization to reduce arguments)
        group.root->walk([&](Operation *nestedOp) {
            for (auto &opOperand : nestedOp->getOpOperands()) {
                auto operand = opOperand.get();

                // skip tensors, we don't want to bake them into the program
                // TODO: maybe small tensors we could copy them
                if (isa<RankedTensorType>(operand.getType())) {
                    continue;
                }

                auto constOp = operand.getDefiningOp<arith::ConstantOp>();

                // skip non-constant operands and constants defined within the operation
                if (constOp && !group.root->isAncestor(constOp)) {

                    // clone the constant so that we can outline it without
                    // having to return its value
                    if (!constOp.getResult().hasOneUse()) {
                        IRRewriter rewriter(constOp);
                        rewriter.setInsertionPoint(constOp);
                        constOp = cast<arith::ConstantOp>(rewriter.clone(*constOp));
                        opOperand.set(constOp.getResult());
                    }

                    group.toOutline.insert(group.toOutline.begin(), constOp);
                }
            }
        });
    }
}

// Return the source tensor when `op` is a non-slice view op in noOutlineOps, or a null Value.
static Value getNonSliceViewSource(Operation *op) {
    if (auto collapseOp = dyn_cast_or_null<tensor::CollapseShapeOp>(op)) {
        return collapseOp.getSrc();
    }
    if (auto expandOp = dyn_cast_or_null<tensor::ExpandShapeOp>(op)) {
        return expandOp.getSrc();
    }
    if (auto reshapeOp = dyn_cast_or_null<tensor::ReshapeOp>(op)) {
        return reshapeOp.getSource();
    }
    if (auto bitcastOp = dyn_cast_or_null<torq_hl::BitcastOp>(op)) {
        return bitcastOp.getSource();
    }
    return {};
}

// True when `value` (walking through tensor views and torq_hl.convert) originates from a constant
// or an LRAM tensor.
static bool isConstantOrLramOrigin(Value value) {
    while (true) {
        if (auto shaped = dyn_cast<ShapedType>(value.getType());
            shaped && getEncodingMemorySpace(shaped) == torq_hl::MemorySpace::Lram) {
            return true;
        }
        Operation *defOp = value.getDefiningOp();
        if (isa_and_nonnull<arith::ConstantOp, torq_hl::ConstOp>(defOp)) {
            return true;
        }
        if (auto convertOp = dyn_cast_or_null<torq_hl::ConvertOp>(defOp)) {
            value = convertOp.getInput();
            continue;
        }
        if (auto sliceOp = dyn_cast_or_null<tensor::ExtractSliceOp>(defOp)) {
            value = sliceOp.getSource();
            continue;
        }
        if (Value viewSrc = getNonSliceViewSource(defOp)) {
            value = viewSrc;
            continue;
        }
        return false;
    }
}

// True when `value` is consumed exclusively by `consumer` within the same block and can be reused
// in-place as a CSS init without triggering extra LRAM copies. Rejects constants and every view
// whose origin is a constant or an LRAM tensor (even single-use LRAM views, which may be strided
// or alias a parent buffer). Walks through torq_hl.convert and non-slice views (collapse_shape,
// expand_shape, reshape, torq_hl.bitcast) with full one-use/same-block checks so a shared
// unoutlined CSS producer is not reused. Allows a single-use tensor.extract_slice of a
// non-constant XRAM source because outlineGroup copies each tile slice into a fresh, exclusive
// LRAM buffer.
static bool isExclusiveCssInput(Value value, Operation *consumer) {
    while (true) {
        if (!value.hasOneUse() || value.getParentBlock() != consumer->getBlock()) {
            return false;
        }
        Operation *defOp = value.getDefiningOp();
        if (isa_and_nonnull<arith::ConstantOp, torq_hl::ConstOp>(defOp)) {
            return false;
        }
        if (auto sliceOp = dyn_cast_or_null<tensor::ExtractSliceOp>(defOp)) {
            return !isConstantOrLramOrigin(sliceOp.getSource());
        }
        if (Value viewSrc = getNonSliceViewSource(defOp)) {
            if (isConstantOrLramOrigin(viewSrc)) {
                return false;
            }
            consumer = defOp;
            value = viewSrc;
            continue;
        }
        auto convertOp = dyn_cast_or_null<torq_hl::ConvertOp>(defOp);
        if (!convertOp) {
            return true;
        }
        consumer = convertOp;
        value = convertOp.getInput();
    }
}

// Find a DPS input index of `op` that can safely serve as the in-place init for output `outIdx`.
// Returns std::nullopt when no exclusive, same-type, same-map input exists.
static std::optional<unsigned> findReusableElementwiseInput(
    linalg::GenericOp op, unsigned outIdx, const llvm::SmallBitVector &claimedInputs
) {
    OpOperand *initOperand = op.getDpsInitOperand(outIdx);
    if (op.payloadUsesValueFromOperand(initOperand)) {
        return std::nullopt;
    }

    auto outType = dyn_cast<RankedTensorType>(initOperand->get().getType());
    if (!outType || !outType.hasStaticShape()) {
        return std::nullopt;
    }

    // Do not replace an init that already lives in LRAM unless it is an empty tensor.
    if (!initOperand->get().getDefiningOp<tensor::EmptyOp>() &&
        getEncodingMemorySpace(outType) == torq_hl::MemorySpace::Lram) {
        return std::nullopt;
    }

    AffineMap outMap = op.getMatchingIndexingMap(initOperand);
    if (!outMap.isPermutation()) {
        return std::nullopt;
    }

    for (unsigned inIdx = 0, e = op.getNumDpsInputs(); inIdx < e; ++inIdx) {
        if (claimedInputs.test(inIdx)) {
            continue;
        }
        OpOperand *inOperand = op.getDpsInputOperand(inIdx);
        if (!op.payloadUsesValueFromOperand(inOperand)) {
            continue;
        }
        Value inputVal = inOperand->get();
        if (inputVal.getType() != outType || op.getMatchingIndexingMap(inOperand) != outMap) {
            continue;
        }
        if (!isExclusiveCssInput(inputVal, op)) {
            continue;
        }
        return inIdx;
    }

    return std::nullopt;
}

// Build the inputs, inits, indexing maps, and deduplicated replaced inits for an in-place
// linalg.generic copy.
static void buildInPlaceGenericOperands(
    linalg::GenericOp op, ArrayRef<std::optional<unsigned>> outToIn,
    const llvm::SmallBitVector &claimedInputs, SmallVectorImpl<Value> &newInputs,
    SmallVectorImpl<Value> &newInits, SmallVectorImpl<AffineMap> &newMaps,
    llvm::SmallSetVector<Value, 4> &replacedInits
) {
    unsigned numInputs = op.getNumDpsInputs();
    unsigned numInits = op.getNumDpsInits();
    SmallVector<AffineMap> oldMaps = op.getIndexingMapsArray();

    for (unsigned inIdx = 0; inIdx < numInputs; ++inIdx) {
        if (claimedInputs.test(inIdx)) {
            continue;
        }
        newInputs.push_back(op.getDpsInputOperand(inIdx)->get());
        newMaps.push_back(oldMaps[inIdx]);
    }

    for (unsigned outIdx = 0; outIdx < numInits; ++outIdx) {
        if (outToIn[outIdx]) {
            replacedInits.insert(op.getDpsInitOperand(outIdx)->get());
            newInits.push_back(op.getDpsInputOperand(*outToIn[outIdx])->get());
        }
        else {
            newInits.push_back(op.getDpsInitOperand(outIdx)->get());
        }
        newMaps.push_back(oldMaps[numInputs + outIdx]);
    }
}

// Clone the body of `oldOp` into `newOp`, remapping each claimed input arg to its init arg.
static void cloneBodyWithInPlaceInits(
    IRRewriter &rewriter, linalg::GenericOp oldOp, linalg::GenericOp newOp,
    ArrayRef<std::optional<unsigned>> outToIn, const llvm::SmallBitVector &claimedInputs
) {
    unsigned numInputs = oldOp.getNumDpsInputs();
    unsigned numInits = oldOp.getNumDpsInits();
    Block &oldBody = oldOp.getRegion().front();
    Block *newBody = rewriter.createBlock(&newOp.getRegion());
    IRMapping bodyMap;

    for (unsigned inIdx = 0; inIdx < numInputs; ++inIdx) {
        if (claimedInputs.test(inIdx)) {
            continue;
        }
        BlockArgument oldArg = oldBody.getArgument(inIdx);
        bodyMap.map(oldArg, newBody->addArgument(oldArg.getType(), oldArg.getLoc()));
    }

    for (unsigned outIdx = 0; outIdx < numInits; ++outIdx) {
        BlockArgument oldOutArg = oldBody.getArgument(numInputs + outIdx);
        BlockArgument newOutArg = newBody->addArgument(oldOutArg.getType(), oldOutArg.getLoc());
        bodyMap.map(oldOutArg, newOutArg);
        if (outToIn[outIdx]) {
            bodyMap.map(oldBody.getArgument(*outToIn[outIdx]), newOutArg);
        }
    }

    rewriter.setInsertionPointToEnd(newBody);
    for (Operation &bodyOp : oldBody) {
        rewriter.clone(bodyOp, bodyMap);
    }
}

// Erase dead tensor.empty or tensor.extract_slice ops whose values were replaced as inits.
static void eraseDeadReplacedInits(IRRewriter &rewriter, ArrayRef<Value> replacedInits) {
    for (Value oldInit : replacedInits) {
        if (!oldInit.use_empty()) {
            continue;
        }
        if (Operation *defOp = oldInit.getDefiningOp();
            defOp && isa<tensor::EmptyOp, tensor::ExtractSliceOp>(defOp)) {
            rewriter.eraseOp(defOp);
        }
    }
}

// Rewrite `op` so each output in `outToIn` reuses that DPS input as its init operand in-place.
static linalg::GenericOp rewriteElementwiseOpInPlace(
    linalg::GenericOp op, ArrayRef<std::optional<unsigned>> outToIn,
    const llvm::SmallBitVector &claimedInputs
) {
    IRRewriter rewriter(op);

    SmallVector<Value> newInputs;
    SmallVector<Value> newInits;
    SmallVector<AffineMap> newMaps;
    llvm::SmallSetVector<Value, 4> replacedInits;
    buildInPlaceGenericOperands(
        op, outToIn, claimedInputs, newInputs, newInits, newMaps, replacedInits
    );

    auto newOp = linalg::GenericOp::create(
        rewriter, op.getLoc(), op.getResultTypes(), newInputs, newInits, newMaps,
        op.getIteratorTypesArray()
    );
    if (auto doc = op.getDocAttr()) {
        newOp.setDocAttr(doc);
    }
    if (auto libCall = op.getLibraryCallAttr()) {
        newOp.setLibraryCallAttr(libCall);
    }
    newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());

    cloneBodyWithInPlaceInits(rewriter, op, newOp, outToIn, claimedInputs);

    rewriter.replaceOp(op, newOp.getResults());
    eraseDeadReplacedInits(rewriter, replacedInits.getArrayRef());
    return newOp;
}

// For single-op elementwise CSS groups, fold an exclusive same-type input into the unused init so
// outlineProgram maps that input to the call_program init and both LRAM and DTCM reuse one buffer.
static void reuseElementwiseInputsAsInits(SmallVector<OutliningGroup> &groups) {
    for (auto &group : groups) {
        if (group.executor != torq_hl::Executor::CSS) {
            continue;
        }
        auto genericOp = dyn_cast<linalg::GenericOp>(group.root);
        if (!genericOp || genericOp.getNumParallelLoops() != genericOp.getNumLoops()) {
            continue;
        }

        unsigned numInputs = genericOp.getNumDpsInputs();
        unsigned numInits = genericOp.getNumDpsInits();
        llvm::SmallBitVector claimedInputs(numInputs, false);
        SmallVector<std::optional<unsigned>> outToIn(numInits, std::nullopt);

        for (unsigned outIdx = 0; outIdx < numInits; ++outIdx) {
            auto maybeIn = findReusableElementwiseInput(genericOp, outIdx, claimedInputs);
            if (maybeIn) {
                claimedInputs.set(*maybeIn);
                outToIn[outIdx] = *maybeIn;
            }
        }

        if (!claimedInputs.any()) {
            continue;
        }

        assert(group.toOutline.size() == 1 && group.toOutline[0] == genericOp);
        linalg::GenericOp newOp = rewriteElementwiseOpInPlace(genericOp, outToIn, claimedInputs);
        group.root = newOp;
        group.toOutline[0] = newOp;
    }
}

static void fuseVectorEmptyInGroups(SmallVector<OutliningGroup> &groups) {

    for (auto &group : groups) {
        // move any tensor empty operator inside the group, this way when
        // we compile the program we can do an in-place operation on the
        // outputs
        group.root->walk([&](Operation *nestedOp) {
            for (auto &opOperand : nestedOp->getOpOperands()) {
                auto emptyOp = opOperand.get().getDefiningOp<tensor::EmptyOp>();

                if (!emptyOp) {
                    continue;
                }

                // skip empty op defined within the operation
                if (!group.root->isAncestor(emptyOp)) {

                    // clone the empty op so that we can outline it without
                    // having to return its value
                    if (!emptyOp.getResult().hasOneUse()) {
                        IRRewriter rewriter(emptyOp);
                        rewriter.setInsertionPoint(emptyOp);
                        emptyOp = cast<tensor::EmptyOp>(rewriter.clone(*emptyOp));
                        opOperand.set(emptyOp.getResult());
                    }

                    group.toOutline.insert(group.toOutline.begin(), emptyOp);
                }
            }
        });
    }
}

static void convertScalarInOutsToTensors(SmallVector<OutliningGroup> &groups) {
    for (auto &group : groups) {

        DenseSet<Operation *> outlinedOps;
        for (auto op : group.toOutline) {
            op->walk([&](Operation *nestedOp) { outlinedOps.insert(nestedOp); });
        }

        DenseSet<Value> scalarInputs;
        DenseSet<Value> scalarOutputs;

        for (auto toOutlineOp : group.toOutline) {

            // walk over the operation and its nested operations
            toOutlineOp->walk([&](Operation *op) {
                // find all the scalar inputs
                for (auto operand : op->getOperands()) {

                    // skip non-scalar operands
                    if (!isa<IntegerType, FloatType, IndexType>(operand.getType())) {
                        continue;
                    }

                    // skip all block arguments of operations in the same group
                    if (auto blockArg = dyn_cast<BlockArgument>(operand)) {
                        if (outlinedOps.contains(blockArg.getOwner()->getParentOp())) {
                            continue;
                        }
                    }

                    // skip all scalars produced by operations in the same group
                    if (outlinedOps.contains(operand.getDefiningOp())) {
                        continue;
                    }

                    scalarInputs.insert(operand);
                }

                // find all the scalar outputs
                for (auto result : op->getResults()) {

                    // skip non-scalar results
                    if (!isa<IntegerType, FloatType, IndexType>(result.getType())) {
                        continue;
                    }

                    // skip all scalars consumed only by operations in the same group
                    bool allUsesInGroup = true;
                    for (auto &use : result.getUses()) {
                        if (!outlinedOps.contains(use.getOwner())) {
                            allUsesInGroup = false;
                            break;
                        }
                    }
                    if (allUsesInGroup) {
                        continue;
                    }

                    scalarOutputs.insert(result);
                }
            });
        }

        for (auto scalarInput : scalarInputs) {

            OpBuilder rewriter(scalarInput.getContext());
            rewriter.setInsertionPointAfterValue(scalarInput);

            Value insertionValue = scalarInput;

            Type scalarInputType = scalarInput.getType();
            bool isIndex = isa<IndexType>(scalarInputType);
            if (isIndex) {
                scalarInputType = rewriter.getI32Type();
                insertionValue = arith::IndexCastOp::create(
                                     rewriter, scalarInput.getLoc(), scalarInputType, scalarInput
                )
                                     .getResult();
            }

            auto tensorType = RankedTensorType::get({}, scalarInputType);

            // we use tensor.insert to be symmetric with the output conversion
            auto emptyOp =
                tensor::EmptyOp::create(rewriter, scalarInput.getLoc(), tensorType, ValueRange{});

            tensor::InsertOp toTensorOp = tensor::InsertOp::create(
                rewriter, scalarInput.getLoc(), tensorType, insertionValue, emptyOp.getResult(),
                ValueRange{}
            );

            Operation *toScalarOp = tensor::ExtractOp::create(
                rewriter, scalarInput.getLoc(), scalarInputType, toTensorOp.getResult(),
                ValueRange{}
            );

            // insert at the beginning of the group so that it is outlined before
            // their users
            group.toOutline.insert(group.toOutline.begin(), toScalarOp);

            if (isIndex) {
                toScalarOp = arith::IndexCastUIOp::create(
                    rewriter, scalarInput.getLoc(), rewriter.getIndexType(),
                    toScalarOp->getResult(0)
                );

                group.toOutline.insert(group.toOutline.begin() + 1, toScalarOp);
            }

            scalarInput.replaceUsesWithIf(toScalarOp->getResult(0), [&](OpOperand &operand) {
                return outlinedOps.contains(operand.getOwner());
            });

            if (isIndex)
                outlinedOps.insert(insertionValue.getDefiningOp());
            else
                outlinedOps.insert(toTensorOp);
        }

        for (auto scalarOutput : scalarOutputs) {

            OpBuilder rewriter(scalarOutput.getContext());
            rewriter.setInsertionPointAfterValue(scalarOutput);

            Value insertionValue = scalarOutput;

            Type scalarOutputType = scalarOutput.getType();
            bool isIndex = isa<IndexType>(scalarOutputType);
            if (isIndex) {
                scalarOutputType = rewriter.getI32Type();

                auto indexCastOp = arith::IndexCastOp::create(
                    rewriter, scalarOutput.getLoc(), scalarOutputType, scalarOutput
                );

                // This will make sure we don't replace the input when we do scalarOutput.replace...
                // below.
                outlinedOps.insert(indexCastOp);

                insertionValue = indexCastOp.getResult();

                group.toOutline.push_back(indexCastOp);
            }

            auto tensorType = RankedTensorType::get({}, scalarOutputType);

            auto emptyTensor =
                tensor::EmptyOp::create(rewriter, scalarOutput.getLoc(), tensorType, ValueRange{});

            // here we use insert op instead of from_elements to avoid
            // an error during compilation with LLVMCPU backend
            auto toTensorOp = tensor::InsertOp::create(
                rewriter, scalarOutput.getLoc(), tensorType, insertionValue,
                emptyTensor.getResult(), ValueRange{}
            );
            // This will make sure we don't replace the input when we do scalarOutput.replace...
            // below.
            if (insertionValue == scalarOutput)
                outlinedOps.insert(toTensorOp);

            Operation *toScalarOp = tensor::ExtractOp::create(
                rewriter, scalarOutput.getLoc(), scalarOutputType, toTensorOp.getResult(),
                ValueRange{}
            );

            if (isIndex) {
                toScalarOp = arith::IndexCastUIOp::create(
                    rewriter, scalarOutput.getLoc(), rewriter.getIndexType(),
                    toScalarOp->getResult(0)
                );
            }

            // insert at the end of the group so that it is outlined after their producer
            group.toOutline.push_back(emptyTensor);
            group.toOutline.push_back(toTensorOp);

            scalarOutput.replaceUsesWithIf(toScalarOp->getResult(0), [&](OpOperand &operand) {
                return !outlinedOps.contains(operand.getOwner());
            });
        }
    }
}

static LogicalResult outlineGroup(OutliningGroup &group) {

    torq_hl::MemorySpace executorMemorySpace;

    // A CSS program gets its arguments in LRAM. It copies the data of each tile to and from its
    // stack in DTCM with the CDMA (see LowerDispatchLoadStoreToCdmaCopyPass).
    if (group.executor == torq_hl::Executor::CSS) {
        executorMemorySpace = torq_hl::MemorySpace::Lram;
    }
    else if (group.executor == torq_hl::Executor::Host) {
        executorMemorySpace = torq_hl::MemorySpace::Xram;
    }
    else {
        llvm::report_fatal_error("Unsupported executor for outlining");
    }

    // create an program with all the operations we want to outline (this copies the operations)
    IRRewriter rewriter(group.root);

    auto maybeOutlineResult = outlineProgram(
        rewriter, group.name, group.executor, group.toOutline, /*destinationStyle=*/true
    );

    if (failed(maybeOutlineResult)) {
        return failure();
    }

    // find the list of all the inputs that are take from the inits
    DenseSet<Value> initInputs;
    for (auto it : maybeOutlineResult->outputToInput) {
        initInputs.insert(it.second);
    }

    // convert all the inputs to a format suitable for the executor if necessary
    SmallVector<Value> executorInputs;
    DenseMap<Value, Value> inputToExecutorInput;
    for (auto input : maybeOutlineResult->inputs) {

        auto tensorInput = dyn_cast<TypedValue<RankedTensorType>>(input);

        if (!tensorInput) {
            return group.emitError(
                input.getLoc(), "Failed to outline program due to non tensor input value"
            );
        }

        // we need to convert the input to a *dense* encoding with the correct memory space so
        // that the executor can use it
        auto executorEncoding = createDenseEncoding(tensorInput.getType(), executorMemorySpace);
        Value executorInput = convertTensorToEncoding(rewriter, tensorInput, executorEncoding);

        // add the converted input to the list of inputs that we will use in the call
        // we skip inputs that are remapped to inits
        if (!initInputs.contains(input)) {
            executorInputs.push_back(executorInput);
        }

        // add the converted input to the map input -> converted input that will be
        // used to populate the inits
        inputToExecutorInput.try_emplace(input, executorInput);
    }

    SmallVector<Value> executorInits;
    SmallVector<Type> executorOutputTypes;

    // Create init tensors in executor memory space for the program outputs. An output remapped
    // from an input reuses that input's buffer (read-modify-write); otherwise it gets an empty
    // tensor.
    for (auto output : maybeOutlineResult->outputs) {

        // TODO: handle non-tensor inputs
        auto rankedTensorType = dyn_cast<RankedTensorType>(output.getType());

        if (!rankedTensorType) {
            return group.emitError(
                output.getLoc(), "Failed to outline program due to non tensor output value"
            );
        }

        Value initTensor;

        auto maybeInput = maybeOutlineResult->outputToInput.find(output);

        // if there is an input that can be used as init for this output, use it
        if (maybeInput != maybeOutlineResult->outputToInput.end()) {
            initTensor = inputToExecutorInput[maybeInput->second];
        }

        // otherwise create an empty tensor suitable for the executor
        else {
            auto initEncoding = createDenseEncoding(rankedTensorType, executorMemorySpace);
            auto initType = createRankedTensorTypeWithEncoding(rankedTensorType, initEncoding);
            initTensor =
                tensor::EmptyOp::create(rewriter, group.root->getLoc(), initType, ValueRange{});
        }

        executorInits.push_back(initTensor);
        executorOutputTypes.push_back(initTensor.getType());
    }

    // call the program
    auto callOp = torq_hl::CallProgramOp::create(
        rewriter, group.root->getLoc(), executorOutputTypes, maybeOutlineResult->program,
        executorInits, executorInputs
    );

    // we need to convert back the outputs to the original encoding
    for (auto [idx, output] : llvm::enumerate(maybeOutlineResult->outputs)) {
        auto rankedTensorType = dyn_cast<RankedTensorType>(output.getType());

        if (!rankedTensorType) {
            return group.emitError(
                output.getLoc(), "Failed to convert back non-ranked tensor value"
            );
        }

        Value origEncodingOutputValue = convertTensorToType(
            rewriter, cast<TypedValue<RankedTensorType>>(callOp.getResult(idx)), rankedTensorType
        );

        output.replaceAllUsesWith(origEncodingOutputValue);
    }

    // delete all operations that were outlined and are no longer used
    // we delete in reverse order to ensure any use within the group is
    // deleted before the operation that produces it
    for (auto op : llvm::reverse(group.toOutline)) {
        if (op->use_empty()) {
            rewriter.eraseOp(op);
        }
    }

    return success();
}

static void fallbackGroupToExecutor(SmallVector<OutliningGroup> &groups, bool disableHost) {

    for (auto &group : groups) {

        // if the group contains any operation that uses floating point
        // we fall back to Host as CSS does not support floating point
        for (auto op : group.toOutline) {
            auto ret = op->walk([&](Operation *nestedOp) {
                for (auto operand : nestedOp->getOperands()) {
                    if (isa<FloatType>(operand.getType())) {
                        return WalkResult::interrupt();
                    }
                }

                for (auto result : nestedOp->getResults()) {
                    if (isa<FloatType>(result.getType())) {
                        return WalkResult::interrupt();
                    }
                }

                return WalkResult::advance();
            });

            if (ret.wasInterrupted() && group.executor != torq_hl::Executor::Host) {

                if (disableHost) {
                    group.emitError(
                        group.root->getLoc(),
                        "Group requires floating point operations but Host execution is disabled"
                    );
                    return;
                }

                group.executor = torq_hl::Executor::Host;

                group.name = llvm::formatv(
                    "{0}_{1}_{2}_fallback", torq_hl::stringifyExecutor(group.executor),
                    group.root->getName(), group.programId
                );

                break;
            }
        }
    }
}

void AssignOperationsToCpuProgramsPass::runOnOperation() {

    for (auto funcOp : getOperation().getOps<func::FuncOp>()) {

        // we create groups of operations that will be outlined in a single program
        auto maybeGroups = createOutliningGroups(&funcOp.getFunctionBody());

        if (failed(maybeGroups)) {
            return signalPassFailure();
        }

        // For elementwise CSS ops, reuse an exclusive same-type input as the init before fusing
        // constants or empty tensors so the CSS program updates the LRAM buffer in-place.
        reuseElementwiseInputsAsInits(*maybeGroups);

        // we add to each program all the scalar constant parameters so that we dont
        // need to passe them as arguments
        fuseScalarConstantsInGroups(*maybeGroups);

        // we add to each program all the empty op so that when bufferizing the
        // operations we know which values are actually empty and we try to re-use
        // the output buffers
        fuseVectorEmptyInGroups(*maybeGroups);

        // transform any remaining scalar input / output to/from tensors
        // so that all program arguments are tensors
        convertScalarInOutsToTensors(*maybeGroups);

        // change executor based on operations in the group
        // fallbackGroupToExecutor(*maybeGroups, disableHost);

        // we do the actual outlining of each group
        for (auto &group : *maybeGroups) {

            if (group.executor == torq_hl::Executor::CSS && disableCSS) {
                group.root->emitError(
                    "Cannot execute operation on CSS as disabled by command line option"
                );
                return signalPassFailure();
            }
            else if (group.executor == torq_hl::Executor::Host && disableHost) {
                group.root->emitError(
                    "Cannot execute operation on Host as disabled by command line option"
                );
                return signalPassFailure();
            }

            if (failed(outlineGroup(group))) {
                return signalPassFailure();
            }
        }
    }
}

} // namespace

std::unique_ptr<OperationPass<ModuleOp>>
createAssignOperationsToCpuProgramsPass(bool disableCss, bool disableHost) {
    return std::make_unique<AssignOperationsToCpuProgramsPass>(
        AssignOperationsToCpuProgramsOptions{disableCss, disableHost}
    );
}

} // namespace mlir::syna::torq
