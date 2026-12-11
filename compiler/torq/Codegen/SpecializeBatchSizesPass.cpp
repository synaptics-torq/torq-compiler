// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Per-size specialization of dispatches with a dynamic batched dim (ADR0011).
// torq-annotate-batch-sizes runs before iree-codegen-specialize-exports and
// torq-finalize-batch-sizes after it. torq-reflect-batch-sizes records the
// sizes on the entry points for the runtime.

#include "PassesDetail.h"

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"

namespace mlir::syna::torq {

using namespace mlir::iree_compiler;

llvm::cl::list<int64_t> clBatchSizes(
    "torq-batch-sizes",
    llvm::cl::desc(
        "Sizes of the dynamic batched dim to compile; each dispatch with a dynamic workload "
        "gets one static export per size and calls with another size fail"
    ),
    llvm::cl::CommaSeparated
);

namespace {

using IREE::TensorExt::DispatchTensorLoadOp;
using IREE::TensorExt::DispatchTensorStoreOp;
using IREE::TensorExt::DispatchWorkloadOrdinalOp;

/// The workload ordinal that `dim` is, or std::nullopt.
std::optional<int64_t> getWorkloadOrdinal(Value dim) {
    if (auto ordinalOp = dim.getDefiningOp<DispatchWorkloadOrdinalOp>()) {
        return ordinalOp.getOrdinal().getZExtValue();
    }
    return std::nullopt;
}

class AnnotateBatchSizesPass : public impl::AnnotateBatchSizesBase<AnnotateBatchSizesPass> {
  public:
    using AnnotateBatchSizesBase::AnnotateBatchSizesBase;

    void runOnOperation() override {
        if (clBatchSizes.empty()) {
            return;
        }
        llvm::SmallDenseSet<int64_t> seen;
        for (int64_t size : clBatchSizes) {
            if (size <= 0 || !seen.insert(size).second) {
                getOperation().emitError("--torq-batch-sizes must list distinct positive sizes");
                return signalPassFailure();
            }
        }
        auto walkResult = getOperation().getInnerModule().walk([&](func::FuncOp funcOp) {
            return succeeded(annotate(funcOp)) ? WalkResult::advance() : WalkResult::interrupt();
        });
        if (walkResult.wasInterrupted()) {
            signalPassFailure();
        }
    }

  private:
    /// The batched dim is the one dynamic input size: the ordinal that sizes
    /// the loads. Every other ordinal must follow from it (ADR0011).
    LogicalResult annotate(func::FuncOp funcOp) {
        llvm::SmallSetVector<int64_t, 2> loadOrdinals;
        funcOp.walk([&](DispatchTensorLoadOp loadOp) {
            for (Value dim : loadOp.getSourceDims()) {
                if (std::optional<int64_t> ordinal = getWorkloadOrdinal(dim)) {
                    loadOrdinals.insert(*ordinal);
                }
            }
        });
        if (loadOrdinals.empty()) {
            return success();
        }
        if (loadOrdinals.size() > 1) {
            return funcOp.emitError("dispatch inputs have ")
                   << loadOrdinals.size()
                   << " dynamic sizes; --torq-batch-sizes supports one dynamic dim, the batched "
                      "dim, and every other dynamic size must be derived from it";
        }
        int64_t batchOrdinal = loadOrdinals.front();

        // iree-codegen-specialize-exports maps the iteration dims of the
        // annotated op back to workload ordinals with IREE::Util::findDim, which
        // only sees through loads, so few ops of a real dispatch qualify. Annotate
        // a dead linalg.fill on a load sized by the batched dim instead: the
        // ranges only select the ordinal to pin, and canonicalization erases the
        // fill afterwards.
        DispatchTensorLoadOp anchor;
        funcOp.walk([&](DispatchTensorLoadOp loadOp) {
            if (!loadOp.getType().hasStaticShape() &&
                llvm::all_of(loadOp.getMixedSizes(), [&](OpFoldResult size) {
                    auto value = dyn_cast<Value>(size);
                    return !value || getWorkloadOrdinal(value) == batchOrdinal;
                })) {
                anchor = loadOp;
                return WalkResult::interrupt();
            }
            return WalkResult::advance();
        });
        if (!anchor) {
            return funcOp.emitError("no input of the dispatch is sized by the batched dim alone");
        }
        MLIRContext *context = funcOp.getContext();
        OpBuilder builder(context);
        builder.setInsertionPointAfter(anchor);
        auto type = anchor.getType();
        Value zero = arith::ConstantOp::create(
            builder, anchor.getLoc(), cast<TypedAttr>(builder.getZeroAttr(type.getElementType()))
        );
        auto root = linalg::FillOp::create(builder, anchor.getLoc(), zero, anchor.getResult());

        SmallVector<IREE::Util::IntAssumptionArrayAttr> ranges;
        for (int64_t size : clBatchSizes) {
            SmallVector<IREE::Util::IntAssumptionAttr> dims;
            for (int64_t i = 0; i < type.getRank(); ++i) {
                dims.push_back(
                    type.isDynamicDim(i)
                        ? IREE::Util::IntAssumptionAttr::get(context, size, size, std::nullopt)
                        : IREE::Util::IntAssumptionAttr::get(
                              context, std::nullopt, std::nullopt, std::nullopt
                          )
                );
            }
            ranges.push_back(IREE::Util::IntAssumptionArrayAttr::get(context, dims));
        }
        root->setAttr(
            "iree_codegen.specialization_ranges",
            IREE::Util::MultiIntAssumptionArrayAttr::get(context, ranges)
        );
        return success();
    }
};

/// Makes the dynamic binding types of a specialized export static.
/// Canonicalization has already folded the pinned batched dim to constants; a
/// binding fully written by a store of a static value takes the value's shape,
/// which resolves output sizes derived from the batched dim (S + 64, ...).
/// Fails if a binding is still dynamic: its size is not derived from the
/// batched dim.
LogicalResult makeBindingsStatic(func::FuncOp funcOp) {
    IRRewriter rewriter(funcOp.getContext());
    rewriter.setInsertionPointToStart(&funcOp.front());
    funcOp.walk([&](DispatchTensorStoreOp storeOp) {
        // Canonicalization leaves a cast from the static value to the dynamic
        // type; the canonicalization after this pass folds it.
        Value value = storeOp.getValue();
        if (auto castOp = value.getDefiningOp<tensor::CastOp>()) {
            value = castOp.getSource();
        }
        auto valueType = cast<RankedTensorType>(value.getType());
        auto targetType = storeOp.getTargetType();
        SmallVector<OpFoldResult> targetSizes =
            getMixedValues(targetType.getShape(), storeOp.getTargetDims(), rewriter);
        bool coversTarget =
            llvm::all_of(storeOp.getMixedOffsets(), isZeroInteger) &&
            llvm::all_of_zip(targetSizes, storeOp.getMixedSizes(), isEqualConstantIntOrValue);
        if (!valueType.hasStaticShape() || !coversTarget) {
            return;
        }
        // Map each dynamic target dim to the value's static size.
        ValueRange targetDims = storeOp.getTargetDims();
        unsigned dynamicIndex = 0;
        for (auto [i, size] : llvm::enumerate(targetType.getShape())) {
            if (!ShapedType::isDynamic(size)) {
                continue;
            }
            Value dim = targetDims[dynamicIndex++];
            if (!getConstantIntValue(dim)) {
                rewriter.replaceAllUsesWith(
                    dim,
                    arith::ConstantIndexOp::create(rewriter, dim.getLoc(), valueType.getDimSize(i))
                );
            }
        }
    });

    WalkResult result = funcOp.walk([&](IREE::HAL::InterfaceBindingSubspanOp subspanOp) {
        auto type = dyn_cast<IREE::TensorExt::DispatchTensorType>(subspanOp.getType());
        if (!type || type.hasStaticShape()) {
            return WalkResult::advance();
        }
        std::optional<SmallVector<int64_t>> dims =
            getConstantIntValues(getAsOpFoldResult(subspanOp.getDynamicDims()));
        if (!dims) {
            subspanOp.emitError("binding size of a specialized dispatch is not derived from the "
                                "batched dim");
            return WalkResult::interrupt();
        }
        SmallVector<int64_t> shape(type.getShape());
        auto dim = dims->begin();
        for (int64_t &size : shape) {
            if (ShapedType::isDynamic(size)) {
                size = *dim++;
            }
        }
        auto staticType = IREE::TensorExt::DispatchTensorType::get(
            type.getAccess(), shape, type.getBoundElementType()
        );
        for (Operation *user : subspanOp->getUsers()) {
            if (!isa<DispatchTensorLoadOp, DispatchTensorStoreOp>(user)) {
                user->emitError("unexpected user of a dynamic binding");
                return WalkResult::interrupt();
            }
        }
        rewriter.modifyOpInPlace(subspanOp, [&] {
            subspanOp.getResult().setType(staticType);
            subspanOp.getDynamicDimsMutable().clear();
        });
        for (Operation *user : subspanOp->getUsers()) {
            rewriter.modifyOpInPlace(user, [&] {
                if (auto loadOp = dyn_cast<DispatchTensorLoadOp>(user)) {
                    loadOp.getSourceDimsMutable().clear();
                }
                else {
                    cast<DispatchTensorStoreOp>(user).getTargetDimsMutable().clear();
                }
            });
        }
        return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
}

/// After specialization, canonicalization makes loads static and casts them
/// back to the dynamic type for users that cannot change their operand types.
/// tensor.concat has no pattern that absorbs such a cast, so the dynamic type
/// would survive into codegen. Concat the static source instead; the concat
/// canonicalization then infers a static result.
struct FoldStaticCastIntoConcat : OpRewritePattern<tensor::ConcatOp> {
    using OpRewritePattern::OpRewritePattern;

    LogicalResult
    matchAndRewrite(tensor::ConcatOp concatOp, PatternRewriter &rewriter) const override {
        bool changed = false;
        for (OpOperand &operand : concatOp->getOpOperands()) {
            auto castOp = operand.get().getDefiningOp<tensor::CastOp>();
            if (castOp && tensor::preservesStaticInformation(
                              castOp.getType(), castOp.getSource().getType()
                          )) {
                rewriter.modifyOpInPlace(concatOp, [&] { operand.set(castOp.getSource()); });
                changed = true;
            }
        }
        return success(changed);
    }
};

/// Canonicalizes a specialized export, with the concat cast folding.
LogicalResult canonicalize(func::FuncOp funcOp) {
    MLIRContext *context = funcOp.getContext();
    RewritePatternSet patterns(context);
    patterns.add<FoldStaticCastIntoConcat>(context);
    for (Dialect *dialect : context->getLoadedDialects()) {
        dialect->getCanonicalizationPatterns(patterns);
    }
    for (RegisteredOperationName op : context->getRegisteredOperations()) {
        op.getCanonicalizationPatterns(patterns, context);
    }
    if (failed(applyPatternsGreedily(funcOp, std::move(patterns)))) {
        return funcOp.emitError("canonicalization of the specialized export did not converge");
    }
    return success();
}

/// Fails if a tensor of a specialized export is still dynamic: its size is not
/// derived from the batched dim, or an op kept a dynamic type that
/// canonicalization cannot refine.
LogicalResult checkStatic(func::FuncOp funcOp) {
    WalkResult result = funcOp.walk([&](Operation *op) {
        for (Type type : op->getResultTypes()) {
            auto shaped = dyn_cast<RankedTensorType>(type);
            if (shaped && !shaped.hasStaticShape()) {
                op->emitError("result of a specialized dispatch is still dynamic; its size is not "
                              "derived from the batched dim");
                return WalkResult::interrupt();
            }
        }
        return WalkResult::advance();
    });
    return failure(result.wasInterrupted());
}

/// Replaces the dynamic fallback export, reached only for an unsupported size,
/// with one that fails the call in host code before dispatching and has an
/// empty body.
void makeFallbackFail(
    IREE::HAL::ExecutableExportOp exportOp, func::FuncOp funcOp, StringRef dispatchName
) {
    funcOp.getBody().front().clear();
    OpBuilder builder = OpBuilder::atBlockEnd(&funcOp.getBody().front());
    func::ReturnOp::create(builder, funcOp.getLoc());

    Block *countBody = exportOp.getWorkgroupCountBody();
    builder.setInsertionPoint(countBody->getTerminator());
    // IREE_STATUS_INVALID_ARGUMENT
    Value status = arith::ConstantIntOp::create(builder, exportOp.getLoc(), 3, 32);
    std::string message;
    llvm::raw_string_ostream os(message);
    os << "dynamic dim of '" << dispatchName
       << "' is not one of the compiled sizes (--torq-batch-sizes=";
    llvm::interleave(clBatchSizes, os, ",");
    os << ")";
    IREE::Util::StatusCheckOkOp::create(builder, exportOp.getLoc(), status, message);
}

class FinalizeBatchSizesPass : public impl::FinalizeBatchSizesBase<FinalizeBatchSizesPass> {
  public:
    using FinalizeBatchSizesBase::FinalizeBatchSizesBase;

    void runOnOperation() override {
        IREE::HAL::ExecutableVariantOp variantOp = getOperation();
        if (clBatchSizes.empty()) {
            return;
        }
        // specialize-exports ends each chain with the original dynamic export:
        // the one that is a fallback and has none itself.
        // Maps each fallback to the export that falls back to it.
        DenseMap<StringRef, StringRef> fallbackOf;
        for (auto exportOp : variantOp.getExportOps()) {
            if (auto fallback = exportOp.getConditionFallbackAttr()) {
                fallbackOf[fallback.getValue()] = exportOp.getSymName();
            }
        }
        ModuleOp innerModule = variantOp.getInnerModule();
        for (auto exportOp : variantOp.getExportOps()) {
            auto funcOp = innerModule.lookupSymbol<func::FuncOp>(exportOp.getSymName());
            if (!funcOp) {
                continue;
            }
            if (fallbackOf.contains(exportOp.getSymName()) &&
                !exportOp.getConditionFallbackAttr()) {
                // Name the error after the head of the chain, the original dispatch.
                StringRef head = exportOp.getSymName();
                while (fallbackOf.contains(head)) {
                    head = fallbackOf.lookup(head);
                }
                makeFallbackFail(exportOp, funcOp, head);
            }
            // Only the specialized clones; exports specialize-exports didn't touch are left as is.
            else if (exportOp.getConditionFallbackAttr() &&
                     (failed(canonicalize(funcOp)) || failed(makeBindingsStatic(funcOp)) ||
                      failed(canonicalize(funcOp)) || failed(checkStatic(funcOp)))) {
                return signalPassFailure();
            }
        }
    }
};

class ReflectBatchSizesPass : public impl::ReflectBatchSizesBase<ReflectBatchSizesPass> {
  public:
    using ReflectBatchSizesBase::ReflectBatchSizesBase;

    void runOnOperation() override {
        if (clBatchSizes.empty()) {
            return;
        }
        std::string sizes;
        llvm::raw_string_ostream os(sizes);
        llvm::interleave(clBatchSizes, os, ",");
        for (auto funcOp : getOperation().getOps<FunctionOpInterface>()) {
            auto reflection = funcOp->getAttrOfType<DictionaryAttr>("iree.reflection");
            // ABI wrappers are the only functions with a declaration.
            if (!reflection || !reflection.contains("iree.abi.declaration")) {
                continue;
            }
            NamedAttrList attrs(reflection);
            attrs.set("torq.batch_sizes", StringAttr::get(&getContext(), sizes));
            funcOp->setAttr("iree.reflection", attrs.getDictionary(&getContext()));
        }
    }
};

} // namespace

std::unique_ptr<OperationPass<IREE::HAL::ExecutableVariantOp>> createAnnotateBatchSizesPass() {
    return std::make_unique<AnnotateBatchSizesPass>();
}

std::unique_ptr<OperationPass<IREE::HAL::ExecutableVariantOp>> createFinalizeBatchSizesPass() {
    return std::make_unique<FinalizeBatchSizesPass>();
}

std::unique_ptr<OperationPass<ModuleOp>> createReflectBatchSizesPass() {
    return std::make_unique<ReflectBatchSizesPass>();
}

} // namespace mlir::syna::torq
