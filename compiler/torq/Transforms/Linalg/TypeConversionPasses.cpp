// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"
#include "torq/Utils/ExecutorAssignment.h"

#include "iree/compiler/Dialect/Util/IR/UtilOps.h"
#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"
#include "iree/compiler/Utils/ConversionUtils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/IR/LinalgInterfaces.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypeInterfaces.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Support/LLVM.h"
#include "mlir/Support/LogicalResult.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/APInt.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/CommandLine.h"
#include <algorithm>
#include <cmath>
#include <functional>
#include <type_traits>

namespace mlir::syna::torq {
namespace {

static llvm::cl::opt<bool> clConvertDtypes(
    "torq-convert-dtypes",
    llvm::cl::desc("Narrow Torq dtypes, preserving operations mapped to CSS or Host"),
    llvm::cl::init(false)
);

static llvm::cl::opt<bool> clConvertIODType(
    "torq-convert-io-dtype",
    llvm::cl::desc("Convert model I/O dtypes instead of inserting boundary casts"),
    llvm::cl::init(false)
);

static llvm::cl::opt<bool> clReportDtypeConversion(
    "torq-dtype-report",
    llvm::cl::desc("Report the rounding error each narrowed float constant contributes"),
    llvm::cl::init(false)
);

static llvm::cl::opt<double> clDtypeReportMaxFloat(
    "torq-dtype-max-float",
    llvm::cl::desc("Flag narrowed float constants above this magnitude with --torq-dtype-report"),
    llvm::cl::init(1e9)
);

/// Rebuilds shaped types with a new element type while preserving their shape and encoding.
Type cloneTypeWithElementType(Type type, Type elementType) {
    if (auto rankedType = dyn_cast<RankedTensorType>(type)) {
        return RankedTensorType::get(rankedType.getShape(), elementType, rankedType.getEncoding());
    }
    if (auto unrankedType = dyn_cast<UnrankedTensorType>(type)) {
        return UnrankedTensorType::get(elementType);
    }
    if (auto vectorType = dyn_cast<VectorType>(type)) {
        return VectorType::get(vectorType.getShape(), elementType);
    }
    return elementType;
}

/// Creates a constant of `type` (a scalar or a statically shaped tensor) holding `value`, or
/// returns null when `type` has a dynamic shape.
template <typename ValueTy>
Value createSplatConstant(OpBuilder &builder, Location loc, Type type, ValueTy value) {
    Type elementType = getElementTypeOrSelf(type);
    TypedAttr attr;
    if (auto shaped = dyn_cast<ShapedType>(type)) {
        if (!shaped.hasStaticShape()) {
            return nullptr;
        }
        attr = DenseElementsAttr::get(shaped, ArrayRef<ValueTy>(value));
    }
    else if constexpr (std::is_same_v<ValueTy, APFloat>) {
        attr = FloatAttr::get(elementType, value);
    }
    else {
        attr = IntegerAttr::get(elementType, value);
    }
    return arith::ConstantOp::create(builder, loc, attr);
}

/// Clamps a value cast from `sourceType` to the largest finite magnitude of its float type, so
/// values that overflowed to infinity saturate, like narrowed constants. NaN stays NaN. Clamping
/// after the cast keeps the extra ops in the narrow type. Values that cannot overflow (from f16 to
/// bf16, say) and values with a dynamic shape are left as they are.
Value clampToLargestFinite(OpBuilder &builder, Location loc, Value value, FloatType sourceType) {
    Type type = value.getType();
    const auto &semantics = cast<FloatType>(getElementTypeOrSelf(type)).getFloatSemantics();
    APFloat sourceLargest = APFloat::getLargest(sourceType.getFloatSemantics());
    bool losesInfo = false;
    if (!(sourceLargest.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo) &
          APFloat::opOverflow)) {
        return value;
    }
    Value upper = createSplatConstant(builder, loc, type, APFloat::getLargest(semantics, false));
    Value lower = createSplatConstant(builder, loc, type, APFloat::getLargest(semantics, true));
    if (!upper || !lower) {
        return value;
    }
    Value clamped = arith::MinimumFOp::create(builder, loc, value, upper);
    return arith::MaximumFOp::create(builder, loc, clamped, lower);
}

/// Clamps an integer value to the signed range of `width` bits, so that truncating it to that
/// width saturates, like narrowed constants. Values with a dynamic shape are left as they are.
Value saturateToSignedWidth(OpBuilder &builder, Location loc, Value value, unsigned width) {
    Type type = value.getType();
    unsigned sourceWidth = getElementTypeOrSelf(type).getIntOrFloatBitWidth();
    APInt max = APInt::getSignedMaxValue(width).sext(sourceWidth);
    APInt min = APInt::getSignedMinValue(width).sext(sourceWidth);
    Value upper = createSplatConstant(builder, loc, type, max);
    Value lower = createSplatConstant(builder, loc, type, min);
    if (!upper || !lower) {
        return value;
    }
    Value clamped = arith::MinSIOp::create(builder, loc, value, upper);
    return arith::MaxSIOp::create(builder, loc, clamped, lower);
}

/// Shared materialization helper for float conversions. With `saturate`, a narrowing cast clamps
/// its result to the largest finite magnitude of the target type.
Value convertRankedFloat(
    OpBuilder &builder, Type type, ValueRange inputs, Location loc, bool saturate = false
) {
    Type elementType = getElementTypeOrSelf(type);
    Type inputElementType = getElementTypeOrSelf(inputs[0].getType());
    if (!isa<FloatType>(elementType) || !isa<FloatType>(inputElementType)) {
        return nullptr;
    }

    if (inputElementType == elementType) {
        return nullptr;
    }

    if (inputElementType.getIntOrFloatBitWidth() > elementType.getIntOrFloatBitWidth()) {
        Value narrowed = arith::TruncFOp::create(builder, loc, type, inputs[0]);
        auto sourceType = cast<FloatType>(inputElementType);
        return saturate ? clampToLargestFinite(builder, loc, narrowed, sourceType) : narrowed;
    }

    if (inputElementType.getIntOrFloatBitWidth() < elementType.getIntOrFloatBitWidth()) {
        return arith::ExtFOp::create(builder, loc, type, inputs[0], nullptr);
    }

    /// MLIR does not have a direct way to cast f16 <-> bf16 so we use an f32 bridge
    if ((isa<Float16Type>(inputElementType) && isa<BFloat16Type>(elementType)) ||
        (isa<BFloat16Type>(inputElementType) && isa<Float16Type>(elementType))) {
        Type f32ElementType = Float32Type::get(builder.getContext());
        Type f32Type = cloneTypeWithElementType(type, f32ElementType);
        Value extended = arith::ExtFOp::create(builder, loc, f32Type, inputs[0], nullptr);
        Value narrowed = arith::TruncFOp::create(builder, loc, type, extended);
        auto sourceType = cast<FloatType>(inputElementType);
        return saturate ? clampToLargestFinite(builder, loc, narrowed, sourceType) : narrowed;
    }

    return nullptr;
}

/// Shared materialization helper for integer conversions. With `saturate`, a narrowing cast
/// saturates to the signed range of the target type instead of wrapping.
Value convertRankedInteger(
    OpBuilder &builder, Type type, ValueRange inputs, Location loc, bool saturate = false
) {
    Type elementType = getElementTypeOrSelf(type);
    Type inputElementType = getElementTypeOrSelf(inputs[0].getType());
    if (!isa<IntegerType>(elementType) || !isa<IntegerType>(inputElementType)) {
        return nullptr;
    }

    bool isUnsigned = elementType.isUnsignedInteger();
    int64_t inWidth = cast<IntegerType>(inputElementType).getWidth();
    int64_t outWidth = cast<IntegerType>(elementType).getWidth();
    if (inWidth > outWidth) {
        Value input =
            saturate ? saturateToSignedWidth(builder, loc, inputs[0], outWidth) : inputs[0];
        return arith::TruncIOp::create(builder, loc, type, input);
    }
    if (inWidth < outWidth) {
        if (isUnsigned)
            return arith::ExtUIOp::create(builder, loc, type, inputs[0]);
        else
            return arith::ExtSIOp::create(builder, loc, type, inputs[0]);
    }

    return nullptr;
}

/// Declares an op legal iff all observable types (operands, results, regions, signatures) are
/// legal.
void markAllTypesLegal(
    ConversionTarget &target, TypeConverter &tc, const DenseSet<Operation *> &keepTypes
) {
    target.markUnknownOpDynamicallyLegal([&](Operation *op) {
        if (keepTypes.contains(op)) {
            return true;
        }
        if (auto g = dyn_cast<iree_compiler::IREE::Util::GlobalOpInterface>(op)) {
            return tc.isLegal(g.getGlobalType());
        }
        if (auto f = dyn_cast<FunctionOpInterface>(op)) {
            for (Type t : f.getArgumentTypes()) {
                if (!tc.isLegal(t))
                    return false;
            }
            for (Type t : f.getResultTypes()) {
                if (!tc.isLegal(t))
                    return false;
            }
        }
        for (Type t : op->getResultTypes()) {
            if (!tc.isLegal(t))
                return false;
        }
        for (Type t : op->getOperandTypes()) {
            if (!tc.isLegal(t))
                return false;
        }
        for (auto &region : op->getRegions()) {
            if (!tc.isLegal(&region))
                return false;
        }
        return true;
    });
}

struct PreservedIOFuncInfo {
    StringAttr name;
    FunctionType originalType;
};

bool isTopLevelFunc(func::FuncOp funcOp, Operation *rootOp) {
    return isa_and_nonnull<ModuleOp>(rootOp) && funcOp->getParentOp() == rootOp;
}

void collectPreservedIO(Operation *op, SmallVectorImpl<PreservedIOFuncInfo> &preservedIO) {
    ModuleOp module = dyn_cast<ModuleOp>(op);
    if (!module) {
        return;
    }

    for (auto funcOp : module.getOps<func::FuncOp>()) {
        if (!isTopLevelFunc(funcOp, op))
            continue;
        // Only entry points (public funcs) get I/O preservation. Private helpers are converted
        // end-to-end; their internal call sites are rewritten to the converted dtypes, so
        // restoring a callee's original signature would leave those calls type-mismatched.
        if (!funcOp.isPublic())
            continue;
        // Defensive: a public function that is also called internally cannot have its signature
        // restored without breaking those (already-converted) call sites. Warn and let it convert
        // fully rather than emit invalid IR.
        auto uses = SymbolTable::getSymbolUses(funcOp.getOperation(), module);
        if (uses && !uses->empty()) {
            funcOp.emitWarning("I/O dtype not preserved: public function is also called internally"
            );
            continue;
        }
        preservedIO.push_back({funcOp.getSymNameAttr(), funcOp.getFunctionType()});
    }
}

/// Inserts casts on entry/exit to keep the function signature unchanged while
/// the body operates on the converted element types.
LogicalResult addBoundaryCasts(func::FuncOp funcOp, FunctionType originalType, TypeConverter &tc) {
    FunctionType convertedType = funcOp.getFunctionType();
    if (convertedType == originalType || funcOp.isExternal()) {
        return success();
    }

    if (convertedType.getNumInputs() != originalType.getNumInputs() ||
        convertedType.getNumResults() != originalType.getNumResults()) {
        funcOp.emitOpError("cannot preserve I/O dtype when the signature shape changes");
        return failure();
    }

    Block &oldEntry = funcOp.front();
    Block *newEntry = new Block();
    for (auto [idx, argType] : llvm::enumerate(originalType.getInputs())) {
        newEntry->addArgument(argType, oldEntry.getArgument(idx).getLoc());
    }

    funcOp.getBody().getBlocks().insert(funcOp.getBody().begin(), newEntry);
    OpBuilder builder(newEntry, newEntry->begin());

    SmallVector<Value> remappedArgs;
    remappedArgs.reserve(convertedType.getNumInputs());
    // Maps each materialized input-cast result back to its original (untouched-dtype) argument so
    // a value that flows unchanged to an output can bypass the lossy convert-and-convert-back
    // round-trip (e.g. an identity/passthrough tensor).
    DenseMap<Value, Value> inputCastToOriginal;
    for (auto [idx, arg] : llvm::enumerate(newEntry->getArguments())) {
        Type expectedType = convertedType.getInput(idx);
        Value mapped = arg;
        if (mapped.getType() != expectedType) {
            mapped = tc.materializeTargetConversion(builder, arg.getLoc(), expectedType, arg);
            if (!mapped) {
                funcOp.emitOpError("failed to materialize input boundary cast at index ") << idx;
                return failure();
            }
            inputCastToOriginal[mapped] = arg;
        }
        remappedArgs.push_back(mapped);
    }

    newEntry->getOperations().splice(newEntry->end(), oldEntry.getOperations());
    for (auto [idx, mapped] : llvm::enumerate(remappedArgs)) {
        Value oldArg = oldEntry.getArgument(idx);
        if (oldArg != mapped) {
            oldArg.replaceAllUsesWith(mapped);
        }
    }
    oldEntry.erase();

    SmallVector<Type> originalResults(originalType.getResults());
    LogicalResult returnStatus = success();
    funcOp.walk([&](func::ReturnOp returnOp) -> WalkResult {
        OpBuilder retBuilder(returnOp);
        SmallVector<Value> newOperands;
        newOperands.reserve(returnOp.getNumOperands());
        for (auto [idx, operand] : llvm::enumerate(returnOp.getOperands())) {
            Type expectedType = originalResults[idx];
            Value updated = operand;
            if (operand.getType() != expectedType) {
                // If the returned value is exactly a converted input we still hold in its original
                // dtype, route that original through directly instead of casting it back (avoids a
                // precision-losing round-trip).
                if (auto it = inputCastToOriginal.find(operand);
                    it != inputCastToOriginal.end() && it->second.getType() == expectedType) {
                    newOperands.push_back(it->second);
                    continue;
                }
                updated = tc.materializeSourceConversion(
                    retBuilder, returnOp.getLoc(), expectedType, operand
                );
                if (!updated) {
                    returnOp.emitError("failed to materialize output boundary cast at index ")
                        << idx;
                    returnStatus = failure();
                    return WalkResult::interrupt();
                }
            }
            newOperands.push_back(updated);
        }
        returnOp.getOperandsMutable().assign(newOperands);
        return WalkResult::advance();
    });

    if (failed(returnStatus)) {
        return failure();
    }

    funcOp.setType(originalType);
    return success();
}

/// Check the result of each actual conversion and optionally collect finite rounding metrics.
struct FloatNarrowingReport {
    double maxAbs = 0, sumAbs = 0, sumSquared = 0, maxRel = 0, maxMagnitude = 0;
    size_t values = 0, sourceNonFinite = 0, clamped = 0;

    APFloat narrow(const APFloat &source, FloatType target, size_t count) {
        const auto &semantics = target.getFloatSemantics();
        APFloat result = source;
        bool losesInfo = false;
        auto status = result.convert(semantics, APFloat::rmNearestTiesToEven, &losesInfo);

        values += count;
        if (!source.isFinite()) {
            sourceNonFinite += count;
            return result;
        }
        if (status & APFloat::opOverflow) {
            clamped += count;
            result = APFloat::getLargest(semantics, source.isNegative());
        }
        if (clReportDtypeConversion) {
            double original = source.convertToDouble();
            double error = std::abs(original - result.convertToDouble());
            maxMagnitude = std::max(maxMagnitude, std::abs(original));
            maxAbs = std::max(maxAbs, error);
            sumAbs += count * error;
            sumSquared += count * error * error;
            if (original != 0) {
                maxRel = std::max(maxRel, error / std::abs(original));
            }
        }
        return result;
    }

    void emit(Location loc, FloatType target) const {
        // NaN and infinities are kept as they are (a max reduction starts from -inf, for
        // example), so only clamping is worth a warning. The report counts them.
        if (clamped) {
            emitWarning(loc) << "narrowing floating-point constant to " << target
                             << " clamps overflow to the largest finite magnitude: "
                             << "non-finite source values=" << sourceNonFinite
                             << ", clamped finite values=" << clamped;
        }
        if (!clReportDtypeConversion) {
            return;
        }
        size_t finite = values - sourceNonFinite;
        emitRemark(loc) << "constant " << target << ": values=" << values
                        << " max_abs_error=" << maxAbs
                        << " mean_abs_error=" << (finite ? sumAbs / finite : 0)
                        << " rmse=" << (finite ? std::sqrt(sumSquared / finite) : 0)
                        << " max_rel_error=" << maxRel << " non_finite=" << sourceNonFinite;
        if (clDtypeReportMaxFloat.getValue() > 0 &&
            maxMagnitude > clDtypeReportMaxFloat.getValue()) {
            emitWarning(loc) << "constant magnitude " << maxMagnitude << " exceeds "
                             << "--torq-dtype-max-float=" << clDtypeReportMaxFloat.getValue();
        }
    }
};

/// True for the source width's INT_MIN, INT_MAX and -INT_MAX, which exported graphs use to mean
/// "the most" in either direction.
bool isIntegerSentinel(const APInt &v) {
    APInt max = APInt::getSignedMaxValue(v.getBitWidth());
    return v == max || v == -max || v.isMinSignedValue();
}

/// Returns true when some value does not fit the signed range of `newIntTy`. Then emits a remark
/// when only sentinels overflow, and a warning when other values overflow, since saturating those
/// loses information.
template <typename ValueRange>
bool diagnoseIntegerOverflow(Location loc, ValueRange values, IntegerType newIntTy) {
    unsigned width = newIntTy.getWidth();
    auto fits = [&](const APInt &v) { return v.isSignedIntN(width); };
    auto overflow = llvm::find_if_not(values, fits);
    if (overflow == values.end()) {
        return false;
    }
    bool onlySentinels =
        llvm::all_of(llvm::make_range(overflow, values.end()), [&](const APInt &v) {
            return fits(v) || isIntegerSentinel(v);
        });
    if (onlySentinels) {
        emitRemark(loc) << "saturated integer sentinels to " << newIntTy;
    }
    else {
        emitWarning(loc) << "narrowing integer constant to " << newIntTy
                         << " saturates out-of-range values";
    }
    return true;
}

/// Saturates integer constants that do not fit the target width, returning null when every value
/// fits the signed range and IREE's truncation should apply.
///
/// IREE's convertAttribute narrows integers with a modular truncation, which turns an out-of-range
/// value into garbage of either sign. Exported graphs routinely carry such values as sentinels:
/// ONNX ``Slice`` uses INT64_MAX in ``ends`` to mean "to the end of the axis", and -INT64_MAX for
/// negative-step slices, which truncate to -1 and 1 and silently reshape the graph. Saturating
/// keeps them meaning "the most" in either direction. Signed saturation: the Torq conversions
/// narrow signless and signed integers only.
Attribute saturateIntegerConstant(Location loc, TypedAttr attr, Type newType) {
    auto newShaped = dyn_cast<ShapedType>(newType);
    auto newIntTy = dyn_cast<IntegerType>(newShaped ? newShaped.getElementType() : newType);
    if (!newIntTy) {
        return nullptr;
    }
    unsigned width = newIntTy.getWidth();

    if (auto intAttr = dyn_cast<IntegerAttr>(attr)) {
        APInt value = intAttr.getValue();
        if (diagnoseIntegerOverflow(loc, ArrayRef(value), newIntTy)) {
            return IntegerAttr::get(newType, value.truncSSat(width));
        }
    }
    else if (auto denseAttr = dyn_cast<DenseIntElementsAttr>(attr)) {
        auto values = denseAttr.getValues<APInt>();
        // A splat holds one value: check it once, not once per element.
        auto checked = llvm::make_range(
            values.begin(), denseAttr.isSplat() ? std::next(values.begin()) : values.end()
        );
        if (diagnoseIntegerOverflow(loc, checked, newIntTy)) {
            return denseAttr.mapValues(newIntTy, [&](const APInt &v) {
                return v.truncSSat(width);
            });
        }
    }
    return nullptr;
}

/// Torq-local replacement for iree_compiler::convertAttribute.
///
/// Deviates from IREE in two intentional, Torq-specific ways; everything else falls back to
/// iree_compiler::convertAttribute unchanged:
///   1. Floating-point literals round to the target type with round-to-nearest-even, matching
///      arith.truncf and runtime behavior. IREE rounds toward zero, which biases converted
///      weights and diverges from the value a runtime truncf would produce. Clamp finite
///      values that overflow so attention masks do not acquire infinities.
///   2. Integer constants that do not fit the target width saturate instead of wrapping, so a
///      sentinel such as INT64_MAX keeps meaning "the most" instead of becoming -1.
Attribute convertConstantAttribute(Location loc, Attribute oldAttr, const TypeConverter &tc) {
    if (auto typedAttr = dyn_cast<TypedAttr>(oldAttr)) {
        Type newType = tc.convertType(typedAttr.getType());
        if (newType && newType != typedAttr.getType()) {
            if (auto saturated = saturateIntegerConstant(loc, typedAttr, newType)) {
                return saturated;
            }

            if (auto floatAttr = dyn_cast<FloatAttr>(typedAttr)) {
                auto newFloatTy = cast<FloatType>(newType);
                FloatNarrowingReport report;
                APFloat value = report.narrow(floatAttr.getValue(), newFloatTy, 1);
                report.emit(loc, newFloatTy);
                return FloatAttr::get(newFloatTy, value);
            }
            if (auto denseAttr = dyn_cast<DenseFPElementsAttr>(typedAttr)) {
                auto newElemTy = cast<FloatType>(cast<ShapedType>(newType).getElementType());
                FloatNarrowingReport report;
                size_t count = denseAttr.isSplat() ? denseAttr.getNumElements() : 1;
                auto converted = denseAttr.mapValues(newElemTy, [&](const APFloat &source) {
                    return report.narrow(source, newElemTy, count).bitcastToAPInt();
                });
                report.emit(loc, newElemTy);
                return converted;
            }
        }
    }
    return iree_compiler::convertAttribute(loc, oldAttr, tc);
}

/// Generic op cloner that rewrites types, attributes, and regions.
///
/// Constants and globals rewrite attributes to avoid silently changing literal meaning;
/// all other ops keep attributes verbatim and only adjust types and region signatures.
struct GenericTypeConversionPattern : public ConversionPattern {
    GenericTypeConversionPattern(MLIRContext *context, TypeConverter &typeConverter)
        : ConversionPattern(typeConverter, MatchAnyOpTypeTag(), 0, context) {}

    LogicalResult matchAndRewrite(
        Operation *op, ArrayRef<Value> operands, ConversionPatternRewriter &rewriter
    ) const override {
        if (isa<arith::ExtFOp, arith::TruncFOp, arith::ExtSIOp, arith::ExtUIOp, arith::TruncIOp>(op
            )) {
            return failure();
        }

        SmallVector<NamedAttribute> newAttrs;
        if (op->hasTrait<OpTrait::ConstantLike>() ||
            isa<iree_compiler::IREE::Util::GlobalOpInterface>(op)) {
            for (auto attr : op->getAttrs()) {
                auto newAttr =
                    convertConstantAttribute(op->getLoc(), attr.getValue(), *getTypeConverter());
                newAttrs.emplace_back(attr.getName(), newAttr);
            }
        }
        else {
            newAttrs.append(op->getAttrs().begin(), op->getAttrs().end());
        }

        SmallVector<Type> newResults;
        (void)getTypeConverter()->convertTypes(op->getResultTypes(), newResults);

        OperationState state(
            op->getLoc(), op->getName().getStringRef(), operands, newResults, newAttrs,
            op->getSuccessors()
        );

        for (Region &region : op->getRegions()) {
            Region *newRegion = state.addRegion();
            rewriter.inlineRegionBefore(region, *newRegion, newRegion->begin());
            TypeConverter::SignatureConversion signature(newRegion->getNumArguments());
            (void)getTypeConverter()->convertSignatureArgs(
                newRegion->getArgumentTypes(), signature
            );
            rewriter.applySignatureConversion(&newRegion->front(), signature);
        }

        Operation *newOp = rewriter.create(state);
        rewriter.replaceOp(op, newOp->getResults());
        return success();
    }
};

/// Normalizes arithmetic cast ops after type conversion.
///
/// Removes redundant casts created by type normalization and rematerializes float
/// casts whose operation kind changes after conversion.
template <typename OpTy> struct ConvertFloatArithCastOp : public OpConversionPattern<OpTy> {
    using OpConversionPattern<OpTy>::OpConversionPattern;
    LogicalResult matchAndRewrite(
        OpTy op, typename OpTy::Adaptor adaptor, ConversionPatternRewriter &rewriter
    ) const override {
        Type resultType = this->getTypeConverter()->convertType(op.getResult().getType());
        Value operand = adaptor.getOperands()[0];

        if (resultType == operand.getType()) {
            rewriter.replaceOp(op, operand);
            return success();
        }

        Value converted = convertRankedFloat(rewriter, resultType, operand, op.getLoc());
        if (!converted) {
            return rewriter.notifyMatchFailure(op, "invalid float cast after conversion");
        }
        rewriter.replaceOp(op, converted);
        return success();
    }
};

/// Normalizes arithmetic integer cast ops after type conversion.
///
/// Removes redundant casts created by type normalization and rejects integer
/// casts whose width relationship becomes invalid under the new element types.
template <typename OpTy, typename TypeTy, typename OperandToResultWidthLegalityRelation>
struct ConvertTypeSensitiveArithCastOp : public OpConversionPattern<OpTy> {
    using OpConversionPattern<OpTy>::OpConversionPattern;
    LogicalResult matchAndRewrite(
        OpTy op, typename OpTy::Adaptor adaptor, ConversionPatternRewriter &rewriter
    ) const override {
        auto resultType = this->getTypeConverter()->convertType(op.getResult().getType());
        auto operandType = this->getTypeConverter()->convertType(op.getOperand().getType());

        auto resultEType = cast<TypeTy>(getElementTypeOrSelf(resultType));
        auto operandEType = cast<TypeTy>(getElementTypeOrSelf(operandType));
        if (resultEType == operandEType) {
            rewriter.replaceOp(op, adaptor.getOperands()[0]);
            return success();
        }

        if (!OperandToResultWidthLegalityRelation()(
                operandEType.getWidth(), resultEType.getWidth()
            )) {
            return rewriter.notifyMatchFailure(op, "invalid width combination after conversion");
        }
        if constexpr (std::is_same_v<OpTy, arith::ExtFOp>)
            rewriter.replaceOpWithNewOp<OpTy>(op, resultType, adaptor.getOperands()[0], nullptr);
        else
            rewriter.replaceOpWithNewOp<OpTy>(op, resultType, adaptor.getOperands()[0]);
        return success();
    }
};

/// Converts primitive element types, including casts, signatures, and region arguments.
LogicalResult
runTypeConversion(Operation *op, TypeConverter &tc, const DenseSet<Operation *> &keepTypes) {
    MLIRContext *ctx = op->getContext();
    RewritePatternSet patterns(ctx);
    patterns.insert<GenericTypeConversionPattern>(ctx, tc);
    patterns
        .insert<ConvertFloatArithCastOp<arith::TruncFOp>, ConvertFloatArithCastOp<arith::ExtFOp>>(
            tc, ctx
        );
    patterns.insert<
        ConvertTypeSensitiveArithCastOp<arith::TruncIOp, IntegerType, std::greater<unsigned>>>(
        tc, ctx
    );
    patterns
        .insert<ConvertTypeSensitiveArithCastOp<arith::ExtUIOp, IntegerType, std::less<unsigned>>>(
            tc, ctx
        );
    patterns
        .insert<ConvertTypeSensitiveArithCastOp<arith::ExtSIOp, IntegerType, std::less<unsigned>>>(
            tc, ctx
        );
    populateFunctionOpInterfaceTypeConversionPattern<func::FuncOp>(patterns, tc);
    populateFunctionOpInterfaceTypeConversionPattern<iree_compiler::IREE::Util::InitializerOp>(
        patterns, tc
    );
    populateFunctionOpInterfaceTypeConversionPattern<iree_compiler::IREE::Util::FuncOp>(
        patterns, tc
    );
    ConversionTarget target(*ctx);
    markAllTypesLegal(target, tc, keepTypes);
    return applyFullConversion(op, target, std::move(patterns));
}

struct ConvertDTypesConverter : public TypeConverter {
    explicit ConvertDTypesConverter(bool mixedPrecision) {
        addConversion([](Type type) { return type; });
        addConversion([](Float16Type type) -> Type {
            return BFloat16Type::get(type.getContext());
        });
        addConversion([](Float32Type type) -> Type {
            return BFloat16Type::get(type.getContext());
        });
        addConversion([](IntegerType type) -> Type {
            // Only signless integers are converted: the arith cast ops used to materialize
            // conversions (trunci/extsi/extui) require signless operands, so signed/unsigned
            // i64 must pass through untouched to avoid emitting invalid IR.
            if (!type.isSignlessInteger(64)) {
                return type;
            }
            return IntegerType::get(type.getContext(), 32);
        });
        addConversion([&](ComplexType type) {
            return ComplexType::get(convertType(type.getElementType()));
        });
        addConversion([&](RankedTensorType type) {
            return RankedTensorType::get(
                type.getShape(), convertType(type.getElementType()), type.getEncoding()
            );
        });
        addConversion([&](VectorType type) {
            return VectorType::get(type.getShape(), convertType(type.getElementType()));
        });
        addConversion([&](iree_compiler::IREE::Util::PtrType ptrType) {
            return iree_compiler::IREE::Util::PtrType::get(convertType(ptrType.getTargetType()));
        });
        auto boundaryLocation = [mixedPrecision](Location loc) -> Location {
            // Location-based assignments apply to the original operations.
            if (mixedPrecision) {
                return NameLoc::get(StringAttr::get(loc.getContext(), kDtypeBoundaryLocName), loc);
            }
            return loc;
        };
        // A computed value that is narrowed between kept and converted ops saturates, like a
        // narrowed constant: a -FLT_MAX mask must not become -inf, nor INT64_MAX become -1.
        // Public inputs are cast as without an executor map.
        auto saturates = [mixedPrecision](ValueRange v) {
            return mixedPrecision && v[0].getDefiningOp();
        };
        auto floatCast = [=](OpBuilder &b, Type t, ValueRange v, Location loc) {
            return convertRankedFloat(b, t, v, boundaryLocation(loc), saturates(v));
        };
        auto intCast = [=](OpBuilder &b, Type t, ValueRange v, Location loc) {
            return convertRankedInteger(b, t, v, boundaryLocation(loc), saturates(v));
        };
        addSourceMaterialization(floatCast);
        addTargetMaterialization(floatCast);
        addSourceMaterialization(intCast);
        addTargetMaterialization(intCast);
    }
};

/// True for constants and for ops that only create, fill, reshape or slice a tensor. Helpers are
/// not matched by location: CSE merges identical helpers of different source ops, so the location
/// of a helper does not tell which executor uses it. A helper stays wide when a kept op uses it.
bool isTensorHelperOp(Operation *op) {
    return op->hasTrait<OpTrait::ConstantLike>() ||
           isa<tensor::EmptyOp, linalg::FillOp, tensor::CastOp, tensor::CollapseShapeOp,
               tensor::ExpandShapeOp, tensor::ExtractSliceOp, tensor::ReshapeOp>(op);
}

bool hasComplexValues(Operation *op) {
    auto isComplex = [](Type type) { return isa<ComplexType>(getElementTypeOrSelf(type)); };
    return llvm::any_of(op->getOperandTypes(), isComplex) ||
           llvm::any_of(op->getResultTypes(), isComplex);
}

bool hasRankedTensorValues(Operation *op) {
    return llvm::any_of(op->getOperandTypes(), llvm::IsaPred<RankedTensorType>) ||
           llvm::any_of(op->getResultTypes(), llvm::IsaPred<RankedTensorType>);
}

/// True when `op` can keep its original types. Executor assignment only assigns linalg and tensor
/// ops (tensor elementwise ops are lowered to linalg before it runs), and the casts at the
/// boundary of kept ops do not handle complex values.
bool canPreserveMappedOp(Operation *op) {
    if (hasComplexValues(op)) {
        return false;
    }
    StringRef dialect = op->getName().getDialectNamespace();
    return dialect == "linalg" || dialect == "tensor" ||
           (OpTrait::hasElementwiseMappableTraits(op) &&
            llvm::any_of(op->getOperandTypes(), llvm::IsaPred<RankedTensorType>));
}

void keepOpAndRegion(Operation *op, DenseSet<Operation *> &keepTypes) {
    op->walk([&](Operation *nested) { keepTypes.insert(nested); });
}

/// The ops at CSS/Host locations of the executor map, sorted by what the conversion does with them.
struct MappedOps {
    SmallVector<Operation *> kept;                                // keep their original types
    llvm::MapVector<StringRef, SmallVector<Operation *>> notKept; // tensor ops that cannot
    llvm::StringSet<> foundLocations, keptLocations;
};

/// Records `op` in `mapped` when the executor map assigns its location to CSS or Host. Skips the
/// regions of the ops it records.
WalkResult recordMappedOp(Operation *op, const ExecutorMap &executorMap, MappedOps &mapped) {
    if (op->hasTrait<OpTrait::IsTerminator>()) {
        return WalkResult::advance();
    }
    auto entry = executorMap.find(extractExecutorLocationKey(op->getLoc()));
    if (entry == executorMap.end() || entry->second == torq_hl::Executor::Slice) {
        return WalkResult::advance();
    }
    StringRef location = entry->first;
    mapped.foundLocations.insert(location);
    if (isTensorHelperOp(op)) {
        // Kept by keepDependencies when a kept op uses it.
        return WalkResult::advance();
    }
    if (canPreserveMappedOp(op)) {
        mapped.keptLocations.insert(location);
        mapped.kept.push_back(op);
        return WalkResult::skip();
    }
    if (hasRankedTensorValues(op)) {
        mapped.notKept[location].push_back(op);
        return WalkResult::skip();
    }
    return WalkResult::advance();
}

/// Reports the CSS/Host locations whose ops keep their types, the tensor ops at CSS/Host locations
/// that cannot keep them, and the CSS/Host locations that match no op.
void reportMappedLocations(
    ModuleOp module, const ExecutorMap &executorMap, const MappedOps &mapped
) {
    SmallVector<StringRef> keptLocations, unmatchedLocations;
    for (const auto &[location, executor] : executorMap) {
        if (executor == torq_hl::Executor::Slice) {
            continue;
        }
        if (mapped.keptLocations.contains(location)) {
            keptLocations.push_back(location);
        }
        else if (!mapped.foundLocations.contains(location)) {
            // Discovery reports also use bare op names when there is no source location.
            auto [line, column] = StringRef(location).split(':');
            unsigned number;
            if (!line.getAsInteger(10, number) && !column.getAsInteger(10, number)) {
                unmatchedLocations.push_back(location);
            }
        }
    }
    if (!keptLocations.empty()) {
        llvm::sort(keptLocations);
        emitRemark(module.getLoc()) << "preserving original dtypes at CSS/Host locations "
                                    << llvm::join(keptLocations, ", ");
    }
    for (const auto &[location, ops] : mapped.notKept) {
        llvm::SetVector<StringRef> names;
        for (Operation *op : ops) {
            names.insert(op->getName().getStringRef());
        }
        emitWarning(ops.front()->getLoc())
            << "cannot preserve the original dtypes of " << llvm::join(names, ", ")
            << " at CSS/Host location " << location
            << ": only linalg, tensor and elementwise ops without complex values keep them";
    }
    if (!unmatchedLocations.empty()) {
        llvm::sort(unmatchedLocations);
        emitWarning(module.getLoc())
            << "CSS/Host executor map locations unmatched before dtype conversion: "
            << llvm::join(unmatchedLocations, ", ");
    }
}

/// Finds the ops at CSS/Host locations of the executor map that keep their original types.
/// Helpers at those locations are left to keepDependencies.
SmallVector<Operation *> findMappedOps(ModuleOp module, const ExecutorMap &executorMap) {
    if (executorMap.empty()) {
        return {};
    }
    MappedOps mapped;
    module.walk<WalkOrder::PreOrder>([&](Operation *op) {
        return recordMappedOp(op, executorMap, mapped);
    });
    reportMappedLocations(module, executorMap, mapped);
    return std::move(mapped.kept);
}

/// Collects, users last, the helpers that `op` and its regions use and that are not kept yet.
/// Stops at other ops, which produce their own converted types, and at helpers that the executor
/// map assigns to NSS.
void collectKeptDependencies(
    Operation *op, const ExecutorMap &executorMap, const DenseSet<Operation *> &keepTypes,
    DenseSet<Operation *> &visited, SmallVectorImpl<Operation *> &dependencies
) {
    op->walk([&](Operation *nested) {
        for (Value operand : nested->getOperands()) {
            Operation *def = operand.getDefiningOp();
            if (!def || keepTypes.contains(def) || !isTensorHelperOp(def) ||
                !visited.insert(def).second) {
                continue;
            }
            auto entry = executorMap.find(extractExecutorLocationKey(def->getLoc()));
            if (entry != executorMap.end() && entry->second == torq_hl::Executor::Slice) {
                continue;
            }
            collectKeptDependencies(def, executorMap, keepTypes, visited, dependencies);
            dependencies.push_back(def);
        }
    });
}

/// Keeps wide the helpers that the kept ops use. A helper that converted ops use too is cloned:
/// the kept ops use the wide clone, the converted ops the original.
void keepDependencies(
    ArrayRef<Operation *> mapped, const ExecutorMap &executorMap, DenseSet<Operation *> &keepTypes
) {
    SmallVector<Operation *> dependencies;
    DenseSet<Operation *> visited;
    for (Operation *op : mapped) {
        collectKeptDependencies(op, executorMap, keepTypes, visited, dependencies);
    }
    // Visit users first so that narrow users still see the original narrowing path. In
    // particular, a shared constant must still use nearest-even rounding or saturation.
    for (Operation *op : llvm::reverse(dependencies)) {
        if (llvm::any_of(op->getUses(), [&](OpOperand &use) {
                return !keepTypes.contains(use.getOwner());
            })) {
            Operation *wide = OpBuilder(op).clone(*op);
            for (auto [original, preserved] : llvm::zip(op->getResults(), wide->getResults())) {
                original.replaceUsesWithIf(preserved, [&](OpOperand &use) {
                    return keepTypes.contains(use.getOwner());
                });
            }
            op = wide;
        }
        keepOpAndRegion(op, keepTypes);
    }
}

class TorqConvertAllDTypesPass : public impl::TorqConvertAllDTypesBase<TorqConvertAllDTypesPass> {
  public:
    using TorqConvertAllDTypesBase::TorqConvertAllDTypesBase;

    void runOnOperation() override {
        ModuleOp module = getOperation();
        auto executorMap = loadExecutorMap(getExecutorMapPath());
        if (failed(executorMap)) {
            return signalPassFailure();
        }
        SmallVector<Operation *> mapped = findMappedOps(module, *executorMap);
        bool mixedPrecision = !mapped.empty();
        DenseSet<Operation *> keepTypes;
        for (Operation *op : mapped) {
            keepOpAndRegion(op, keepTypes);
        }
        SmallVector<PreservedIOFuncInfo> preservedIO;
        if (!clConvertIODType) {
            collectPreservedIO(module, preservedIO);
            if (mixedPrecision) {
                // Keep the public signature during conversion so wide consumers can use
                // the original arguments and return their results directly. Keep the returns
                // before the dependencies, so that a helper returned by a function and used by a
                // kept op is not cloned for the return.
                for (const auto &ioInfo : preservedIO) {
                    auto funcOp = module.lookupSymbol<func::FuncOp>(ioInfo.name.getValue());
                    if (funcOp.isExternal()) {
                        continue;
                    }
                    keepTypes.insert(funcOp);
                    for (Block &block : funcOp.getBody()) {
                        keepTypes.insert(block.getTerminator());
                    }
                }
                preservedIO.clear();
            }
        }
        keepDependencies(mapped, *executorMap, keepTypes);

        // Convert all three types together so a materialized FP16/BF16 cast's FP32
        // bridge does not get demoted by a later conversion.
        ConvertDTypesConverter converter(mixedPrecision);
        if (failed(runTypeConversion(module, converter, keepTypes))) {
            return signalPassFailure();
        }

        for (const auto &ioInfo : preservedIO) {
            func::FuncOp funcOp = module.lookupSymbol<func::FuncOp>(ioInfo.name.getValue());
            if (!funcOp) {
                module.emitError("failed to locate function after type conversion: ")
                    << ioInfo.name;
                return signalPassFailure();
            }
            if (failed(addBoundaryCasts(funcOp, ioInfo.originalType, converter))) {
                return signalPassFailure();
            }
        }
    }
};

// True if `gen` is a pure per-element signed-integer->float widening: one input, one
// init, identity maps, all-parallel, body is just `yield(sitofp(arg0))`.
//
// Signed only: an unsigned (uitofp) weight would narrow to a signless sub-byte int that
// the W-bus expand reads back as signed (getWeightMemoryFormat keys off the dtype),
// corrupting values >= 2^(w-1).
static bool isPureSIToFPWiden(linalg::GenericOp gen) {
    if (gen.getNumDpsInputs() != 1 || gen.getNumDpsInits() != 1 || gen.getNumResults() != 1)
        return false;
    for (AffineMap m : gen.getIndexingMapsArray())
        if (!m.isIdentity())
            return false;
    for (utils::IteratorType it : gen.getIteratorTypesArray())
        if (it != utils::IteratorType::parallel)
            return false;
    Block &body = gen.getRegion().front();
    if (body.getNumArguments() != 2)
        return false;
    auto yield = dyn_cast<linalg::YieldOp>(body.getTerminator());
    if (!yield || yield.getNumOperands() != 1)
        return false;
    auto sitofp = yield.getOperand(0).getDefiningOp<arith::SIToFPOp>();
    return sitofp && sitofp.getIn() == body.getArgument(0);
}

// True if `v`, through reshape casts, feeds operand 0 (the weight / matA slot) of a
// linalg contraction the W-bus peel handles: batch_matmul / dot / matvec / the
// broadcast-batch-matmul generic, but NOT a plain 2D linalg.matmul (that lowers to
// fully_connected and never peels the weight). Narrowing a weight the peel won't take
// leaves a standalone sitofp(i2) unpack that codegen can't place -> abort.
static bool feedsMatmulWeightOperand(Value v) {
    for (OpOperand &use : v.getUses()) {
        Operation *user = use.getOwner();
        if (isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(user)) {
            if (feedsMatmulWeightOperand(user->getResult(0)))
                return true;
            continue;
        }
        auto linalgOp = dyn_cast<linalg::LinalgOp>(user);
        if (linalgOp && use.getOperandNumber() == 0 && !isa<linalg::MatmulOp>(user) &&
            linalg::isaContractionOpInterface(linalgOp))
            return true;
    }
    return false;
}

class TorqNarrowWeightConstPass
    : public impl::TorqNarrowWeightConstBase<TorqNarrowWeightConstPass> {
  public:
    using TorqNarrowWeightConstBase::TorqNarrowWeightConstBase;

    void runOnOperation() override {
        // Collect candidates first; we mutate the IR (new const + retype) after the walk.
        SmallVector<linalg::GenericOp> candidates;
        getOperation().walk([&](linalg::GenericOp gen) {
            if (isPureSIToFPWiden(gen))
                candidates.push_back(gen);
        });

        for (linalg::GenericOp gen : candidates) {
            auto inTy = dyn_cast<RankedTensorType>(gen.getDpsInputs()[0].getType());
            if (!inTy)
                continue;
            auto inElem = dyn_cast<IntegerType>(inTy.getElementType());
            if (!inElem)
                continue;
            // The W-bus weight expand only targets bf16 (getWeightMemoryFormat rejects
            // int->f32), so only a bf16 weight cast can be narrowed.
            Type outElem = cast<RankedTensorType>(gen.getResult(0).getType()).getElementType();
            if (!outElem.isBF16())
                continue;
            // Only narrow a constant actually consumed as a matmul weight operand; see
            // feedsMatmulWeightOperand for why narrowing anything else is pointless/worse.
            if (!feedsMatmulWeightOperand(gen.getResult(0)))
                continue;
            auto cstOp = gen.getDpsInputs()[0].getDefiningOp<arith::ConstantOp>();
            if (!cstOp)
                continue;
            auto dense = dyn_cast<DenseIntElementsAttr>(cstOp.getValue());
            // A splat would already constant-fold to a dense float; nothing to gain.
            if (!dense || dense.isSplat())
                continue;

            // Signed bits needed for the widest value (getSignificantBits counts the sign
            // bit). Bail on the first value that exceeds i4 (fast reject for the common
            // non-narrowable constant).
            unsigned needBits = 0;
            bool fits = true;
            for (const APInt &v : dense.getValues<APInt>()) {
                unsigned bits = v.getSignificantBits();
                if (bits > 4) {
                    fits = false;
                    break;
                }
                needBits = std::max(needBits, bits);
            }
            unsigned width = !fits ? 0 : (needBits <= 2 ? 2 : 4);
            if (width == 0 || width >= inElem.getWidth())
                continue; // does not fit i2/i4, or would not actually narrow

            OpBuilder builder(cstOp);
            // Packed weights use signless sub-byte ints; the sitofp keeps the signedness,
            // matching how the matmul lowering reads the weight. Truncating to the low
            // `width` bits is the correct 2's-complement re-encoding.
            auto narrowElem = IntegerType::get(&getContext(), width);
            auto narrowCst = arith::ConstantOp::create(
                builder, cstOp.getLoc(),
                dense.mapValues(narrowElem, [width](const APInt &v) { return v.trunc(width); })
            );

            // Rewire the widening generic to read the narrowed constant; the
            // int->float cast now widens iW -> float, which the W-bus expand path handles.
            gen.setOperand(0, narrowCst);
            gen.getRegion().front().getArgument(0).setType(narrowElem);
            if (cstOp->use_empty())
                cstOp->erase();
        }
    }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createTorqConvertAllDTypesPass() {
    return std::make_unique<TorqConvertAllDTypesPass>();
}

std::unique_ptr<OperationPass<ModuleOp>> createTorqNarrowWeightConstPass() {
    return std::make_unique<TorqNarrowWeightConstPass>();
}

void buildTorqTypeConversionPipeline(OpPassManager &passManager) {
    if (clConvertDtypes) {
        passManager.addPass(createTorqConvertAllDTypesPass());
        // Canonicalize the converted IR before dispatch formation.
        // Otherwise, the dtype conversion leaves the rebuilt scalar constants at
        // function scope, producing a dominance violation ("operand does not dominate this use").
        passManager.addPass(mlir::createCanonicalizerPass());
    }
    // Narrow small integer weight constants to packed sub-byte before dispatch
    // formation so the narrowed weight flows into the matmul dispatch.
    passManager.addPass(createTorqNarrowWeightConstPass());
    // Fold unit-dim reshape round trips around elementwise ops while the IR is still
    // function-level: after dispatch formation the collapse is absorbed into adjacent slices
    // and the interface rank is fixed, so the round trip would survive to codegen.
    passManager.addNestedPass<func::FuncOp>(createFoldUnitExtentWrapperPass(/*restoreRank=*/true));
    // Collapse high-fan-in concats whose operands are consecutive unit slices of one source
    // back into the source (or a single extract of the run) while the per-element extracts
    // are still clean tensor.extract_slice ops; after dispatch formation they are strided
    // interface loads and the source structure is gone.
    passManager.addNestedPass<func::FuncOp>(createCollapseUnrolledConcatPass());
}

} // namespace mlir::syna::torq
