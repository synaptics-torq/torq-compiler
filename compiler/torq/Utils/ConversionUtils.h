// Copyright 2024 SYNAPTICS inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/HwInfo.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Transforms/DialectConversion.h"

#include <optional>

namespace mlir::syna::torq {

// Convert a vector of integers to a SmallVector of OpFoldResult
SmallVector<OpFoldResult> createVector(::llvm::ArrayRef<int64_t> values, PatternRewriter &rewriter);

// return the single operation using the value
// return nullptr if no user or more than one user
Operation *getSingleUser(Value value);

template <class OpT> OpT getSingleUser(Value value) {
    return dyn_cast_or_null<OpT>(getSingleUser(value));
}

template <typename T, typename R> Value createInitTensor(T &srcOp, R &rewriter) {
    return mlir::tensor::EmptyOp::create(
               rewriter, srcOp.getLoc(), srcOp.getResult().getType().getShape(),
               srcOp.getResult().getType().getElementType()
    )
        .getResult();
}

inline Value
createInitTensor(Location loc, RankedTensorType type, ConversionPatternRewriter &rewriter) {
    return mlir::tensor::EmptyOp::create(rewriter, loc, type.getShape(), type.getElementType())
        .getResult();
}

template <typename T, typename R>
Value createInitTensor(T &srcOp, R &rewriter, RankedTensorType type) {
    return mlir::tensor::EmptyOp::create(
               rewriter, srcOp.getLoc(), type.getShape(), type.getElementType()
    )
        .getResult();
}

// Unlike the overloads above, keeps the full `type` (its encoding included) and
// supports dynamic dims, reading their sizes from `shapeSource`, which must have
// the same shape.
Value createInitTensor(OpBuilder &builder, Location loc, RankedTensorType type, Value shapeSource);

Value createZeroConstant(OpBuilder &b, Location loc, Type elemTy);

inline bool isBF16(const llvm::APFloat &x) { return &x.getSemantics() == &llvm::APFloat::BFloat(); }
inline bool isF16(const llvm::APFloat &x) {
    return &x.getSemantics() == &llvm::APFloat::IEEEhalf();
}
inline bool isF32(const llvm::APFloat &x) {
    return &x.getSemantics() == &llvm::APFloat::IEEEsingle();
}
inline bool isF64(const llvm::APFloat &x) {
    return &x.getSemantics() == &llvm::APFloat::IEEEdouble();
}

template <typename T> Type getMLIRFloatType(MLIRContext *context, const T &value) {
    if constexpr (std::is_same_v<T, float>) {
        return Float32Type::get(context); // Map C++ float to MLIR f32
    }
    else if constexpr (std::is_same_v<T, double>) {
        return Float64Type::get(context); // Map C++ double to MLIR f64
    }
    else if constexpr (std::is_same_v<T, APFloat>) { // Map APFloat to MLIR floattype
        if (isBF16(value))
            return BFloat16Type::get(context);
        else if (isF16(value))
            return Float16Type::get(context);
        else if (isF32(value))
            return Float32Type::get(context);
        else if (isF64(value))
            return Float64Type::get(context);
        else
            assert(false && "Unsupported APFloat type for MLIR type conversion");
    }
    else
        static_assert(!std::is_same_v<T, T>, "Unsupported C++ Float type for MLIR type conversion");
}
// Get the MLIR type corresponding to a C++ type
template <typename T> Type getMLIRType(MLIRContext *context) {
    if constexpr (std::is_same_v<T, float>) {
        return Float32Type::get(context); // Map C++ float to MLIR f32
    }
    else if constexpr (std::is_same_v<T, double>) {
        return Float64Type::get(context); // Map C++ double to MLIR f64
    }
    else if constexpr (std::is_same_v<T, int8_t>) {
        return IntegerType::get(context, 8); // Map C++ int8_t to MLIR i8
    }
    else if constexpr (std::is_same_v<T, int16_t>) {
        return IntegerType::get(context, 16); // Map C++ int16_t to MLIR i16
    }
    else if constexpr (std::is_same_v<T, int32_t>) {
        return IntegerType::get(context, 32); // Map C++ int32_t to MLIR i32
    }
    else if constexpr (std::is_same_v<T, int64_t>) {
        return IntegerType::get(context, 64); // Map C++ int64_t to MLIR i64
    }
    else if constexpr (std::is_same_v<T, uint32_t>) {
        return IntegerType::get(context, 32, IntegerType::Unsigned); // Map uint32_t to MLIR ui32
    }
    else if constexpr (std::is_same_v<T, uint64_t>) {
        return IntegerType::get(context, 64, IntegerType::Unsigned); // Map uint64_t to MLIR ui64
    }
    else {
        static_assert(!std::is_same_v<T, T>, "Unsupported C++ type for MLIR type conversion");
    }
}

// Create a constant op from a std::vector
template <typename T>
Value createConst(const std::vector<T> &values, OpBuilder &builder, Location loc) {
    DenseTypedElementsAttr denseAttr;
    if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double> ||
                  std::is_same_v<T, llvm::APFloat>) {
        auto type = RankedTensorType::get(
            values.size(), getMLIRFloatType<T>(builder.getContext(), values[0])
        );
        denseAttr = DenseFPElementsAttr::get(type, values);
    }
    else {
        auto type = RankedTensorType::get(values.size(), getMLIRType<T>(builder.getContext()));
        denseAttr = DenseIntElementsAttr::get(type, values);
    }
    return arith::ConstantOp::create(builder, loc, denseAttr);
}

// Create a constant op from a DenseTypedElementsAttr
inline Value createConst(DenseTypedElementsAttr denseAttr, OpBuilder &builder, Location loc) {
    if (!denseAttr) {
        return {};
    }
    return arith::ConstantOp::create(builder, loc, denseAttr);
}

template <typename R, class T>
arith::ConstantOp
createI8Const(R &rewriter, T &op, ArrayRef<int8_t> values, llvm::ArrayRef<int64_t> shape) {
    return arith::ConstantOp::create(
        rewriter, op.getLoc(),
        DenseIntElementsAttr::get(
            RankedTensorType::get(shape, IntegerType::get(op.getContext(), 8)), values
        )
    );
}

template <typename R, class T>
arith::ConstantOp
createI16Const(R &rewriter, T &op, ArrayRef<int16_t> values, llvm::ArrayRef<int64_t> shape) {
    return arith::ConstantOp::create(
        rewriter, op.getLoc(),
        DenseIntElementsAttr::get(
            RankedTensorType::get(shape, IntegerType::get(op.getContext(), 16)), values
        )
    );
}

template <typename R, class T>
arith::ConstantOp createI16Const(R &rewriter, T &op, ArrayRef<int16_t> values) {
    return arith::ConstantOp::create(
        rewriter, op.getLoc(),
        DenseIntElementsAttr::get(
            RankedTensorType::get(values.size(), IntegerType::get(op.getContext(), 16)), values
        )
    );
}

template <typename R, class T>
arith::ConstantOp createI32Const(R &rewriter, T &op, ArrayRef<int32_t> values) {
    return arith::ConstantOp::create(
        rewriter, op.getLoc(),
        DenseIntElementsAttr::get(
            RankedTensorType::get(
                static_cast<int64_t>(values.size()), IntegerType::get(op.getContext(), 32)
            ),
            values
        )
    );
}

template <typename R, class T>
arith::ConstantOp
createI32Const(R &rewriter, T &op, ArrayRef<int32_t> values, llvm::ArrayRef<int64_t> shape) {
    return arith::ConstantOp::create(
        rewriter, op.getLoc(),
        DenseIntElementsAttr::get(RankedTensorType::get(shape, rewriter.getI32Type()), values)
    );
}

template <typename R, class T>
arith::ConstantOp createIConst(R &rewriter, T &op, ArrayRef<APInt> values) {
    return arith::ConstantOp::create(
        rewriter, op.getLoc(),
        DenseIntElementsAttr::get(
            RankedTensorType::get(
                static_cast<int64_t>(values.size()),
                IntegerType::get(op.getContext(), values[0].getBitWidth())
            ),
            values
        )
    );
}

template <typename R, class T>
arith::ConstantOp
createIConst(R &rewriter, T &op, ArrayRef<APInt> values, llvm::ArrayRef<int64_t> shape) {
    return arith::ConstantOp::create(
        rewriter, op.getLoc(),
        DenseIntElementsAttr::get(
            RankedTensorType::get(
                shape, IntegerType::get(op.getContext(), values[0].getBitWidth())
            ),
            values
        )
    );
}

template <typename R, class T>
arith::ConstantOp createFConst(R &rewriter, T &op, ArrayRef<APFloat> values) {
    if (&values[0].getSemantics() == &llvm::APFloat::BFloat()) {
        return arith::ConstantOp::create(
            rewriter, op.getLoc(),
            DenseFPElementsAttr::get(
                RankedTensorType::get(
                    static_cast<int64_t>(values.size()), BFloat16Type::get(op.getContext())
                ),
                values
            )
        );
    }
    else {
        return arith::ConstantOp::create(
            rewriter, op.getLoc(),
            DenseFPElementsAttr::get(
                RankedTensorType::get(
                    static_cast<int64_t>(values.size()), Float32Type::get(op.getContext())
                ),
                values
            )
        );
    }
}

template <typename R, class T>
arith::ConstantOp
createFConst(R &rewriter, T &op, ArrayRef<APFloat> values, llvm::ArrayRef<int64_t> shape) {
    if (&values[0].getSemantics() == &llvm::APFloat::BFloat()) {
        return arith::ConstantOp::create(
            rewriter, op.getLoc(),
            DenseFPElementsAttr::get(
                RankedTensorType::get(shape, BFloat16Type::get(op.getContext())), values
            )
        );
    }
    else {
        return arith::ConstantOp::create(
            rewriter, op.getLoc(),
            DenseFPElementsAttr::get(
                RankedTensorType::get(shape, Float32Type::get(op.getContext())), values
            )
        );
    }
}

// return a pair with the minimum and maximum value for the given type
std::pair<int32_t, int32_t> getDTypeRange(Type type);

/// Try to extract a scalar double value from a bf16 arith.constant Value.
/// Handles three constant forms:
///   1. Scalar bf16 constant:         arith.constant 0.0 : bf16       (FloatAttr)
///   2. 0-d bf16 tensor constant:     arith.constant dense<0.0> : tensor<bf16>
///   3. Rank-1 single-element tensor: arith.constant dense<0.0> : tensor<1xbf16>
/// Returns true and writes \p out on success; returns false otherwise.
bool extractBF16ConstantValue(Value v, double &out);

/// Which dense splat constants qualify as a scalar.
enum class SplatPolicy { Any, SingleElement };

/// Trace a value used in \p op's body to a scalar constant: directly, or
/// through a block argument to a constant DPS input. \p val must be usable
/// inside \p op's body. The float variant also looks through
/// arith.truncf/extf along the way, converting at each cast so the result
/// equals what the body computes at runtime. The int result is sign-extended.
std::optional<llvm::APFloat> traceToConstFloat(linalg::GenericOp op, Value val, SplatPolicy policy);
std::optional<int64_t> traceToConstInt(linalg::GenericOp op, Value val, SplatPolicy policy);

/// Convert \p value to \p type's float semantics; nullopt if \p type is not a
/// float type.
std::optional<llvm::APFloat> convertFloatToType(llvm::APFloat value, Type type);

std::vector<int32_t>
interleave(const std::vector<int32_t> &a, const std::vector<int32_t> &b, bool broadcast_b = true);

std::vector<APInt>
interleave(const std::vector<APInt> &a, const std::vector<APInt> &b, bool broadcast_b = true);

/// Write the interleaved sequence a[0], b[0], a[1], b[1], ... to \p out and return the advanced
/// output iterator. The two ranges must have equal length (enforced by llvm::zip_equal). Unlike
/// interleave() this allocates nothing; the caller owns the output storage.
template <typename T, typename OutputIt>
OutputIt interleave_into(ArrayRef<T> a, ArrayRef<T> b, OutputIt out) {
    for (auto &&[av, bv] : llvm::zip_equal(a, b)) {
        *out++ = av;
        *out++ = bv;
    }
    return out;
}

std::vector<int32_t> compute_scale(
    ::llvm::ArrayRef<int32_t> tosaMultiplier, ::llvm::ArrayRef<int8_t> tosaShift, int32_t shift
);

inline double computeScaleDouble(int32_t tosaMultiplier, int8_t tosaShift) {
    // Here we compute the scale factor as a floating point value according to
    // tosa spec https://www.mlplatform.org/tosa/tosa_spec.html#_rescale
    return static_cast<double>(tosaMultiplier) / (1ull << tosaShift);
}

std::vector<double>
computeScaleDouble(::llvm::ArrayRef<int32_t> tosaMultiplier, ::llvm::ArrayRef<int8_t> tosaShift);

// Convert a range of DenseElementsAttr iterators to an std::vector of the same item type
// eg std::vector<int64_t> vec = denseToVector(denseElementAttr.getValues<int64_t>());
template <typename T>
std::vector<T>
rangeValues(mlir::detail::ElementsAttrRange<mlir::DenseElementsAttr::ElementIterator<T>> range) {
    return std::vector<T>(range.begin(), range.end());
}

// Convert a DenseIntElementsAttr to an std::vector<int64_t>
inline std::vector<int64_t> attrValuesAsVec(DenseIntElementsAttr denseElementAttr) {
    return rangeValues(denseElementAttr.getValues<int64_t>());
}

// Returns the DenseTypedElementsAttr from a arith::ConstantOp Value
DenseTypedElementsAttr returnDenseElementAttr(Value constV);

// Returns the Attribute from a arith::ConstantOp Value. In cases of scalar constant this will be
// useful
Attribute returnAttr(Value constV);

template <typename T> std::vector<T> attrValuesAsVec(Value constV) {
    auto denseElementAttr = returnDenseElementAttr(constV);
    auto range = denseElementAttr.getValues<T>();
    return std::vector<T>(range.begin(), range.end());
}

RankedTensorType convertTypeNCHWtoNHWC(Type origType);
RankedTensorType convertTypeNHWCtoNCHW(Type origType);
Value convertNHWCtoNCHW(Value input, Location loc, PatternRewriter &rewriter);
Value convertNCHWtoNHWC(Value input, Location loc, PatternRewriter &rewriter);

// Transpose the type of a tensor according to the specifed  permutation
RankedTensorType transposeType(Type origType, const SmallVector<int64_t> &permutation);

// Transpose the value of a tensor according to the specifed  permutation
Value transposeValue(
    Value input, const SmallVector<int64_t> &permutation, Location loc, OpBuilder &rewriter
);

RankedTensorType convertTypeNHCtoNCH(Type origType);
Value convertNHCtoNCH(Value input, Location loc, PatternRewriter &rewriter);
Value convertNCHtoNHC(Value input, Location loc, PatternRewriter &rewriter);
Value createInitTensorNCHW(Operation *srcOp, PatternRewriter &rewriter);

struct Permutation : SmallVector<int64_t> {
    using SmallVector::SmallVector;

    // return the reverse of this permutation
    Permutation reverse() const;

    // Common permutations
    static const Permutation &nhwc2nchw();
    static const Permutation &nchw2nhwc();
    static const Permutation &hwcf2fchw();
    static const Permutation &hwc2chw();
    static const Permutation &nhc2nch();
    static const Permutation &none();
};

// Check if a transpose permutation keeps the first batchDims dimensions in place and swaps the two
// groups of adjacent dimensions that follow: perm = [0, .., L-1, L+R, .., rank-1, L, .., L+R-1]
// with L = batchDims and R = rowDims. Such a transpose is a 2D transpose of a
// (rows, cols) matrix, rows being the first group (R dimensions) and cols the second one.
// For example NCHW -> NHWC (perm [0, 2, 3, 1]) has batchDims = 1 and rowDims = 1 (C),
// NHWC -> NCHW (perm [0, 3, 1, 2]) has batchDims = 1 and rowDims = 2 (H, W).
bool isGroupSwapTranspose(ArrayRef<int64_t> perm, int &batchDims, int &rowDims);

// Whether a transpose of an input of the given shape and element size is lowered with the block
// transpose (TransposePattern.cpp): for group-swap permutations of 8 and 16-bit elements with at
// least 32 rows and cols.
bool useBlockTranspose(
    ArrayRef<int64_t> perm, ArrayRef<int64_t> inputShape, int elementSize, int &batchDims,
    int &rowDims
);

// Whether a block transpose (see useBlockTranspose()) writes whole blocks into a padded output.
// This is the case for a swap of the last two dims, as before other group swaps were supported:
// transposing the rows and cols that don't fill a block with the generalized transpose is much
// slower there. Other group swaps do that instead, so that their output isn't padded: the padding
// can make tile-and-fuse pick smaller tiles of the surrounding ops (e.g. NCHW <-> NHWC around
// convs).
bool usePaddedBlockTranspose(int batchDims, int rank);

struct ShapeStrideTuple {
    int64_t size;
    int64_t stride;
};

// Groups the given dimensions that are continuous
// Eg: Size(2, 3, 4, 5) Stride(192, 64, 5, 1) -> Size(6, 20) Stride (3, 5)
llvm::SmallVector<ShapeStrideTuple> groupAsDenseDims(
    llvm::SmallVector<int64_t> indices_shape, llvm::SmallVector<int64_t> indices_strides
);

std::vector<int8_t> genD2SWeights(size_t result_size);

// Generic struct capturing everything for a 2-input op needs
template <typename BinaryOpTy> struct BinaryOpParams {

    BinaryOpParams(BinaryOpTy op_, PatternRewriter &rewriter_)
        : op(op_), rewriter(rewriter_), ctx(rewriter_.getContext()), loc(op_.getLoc()) {}

    BinaryOpTy op;
    PatternRewriter &rewriter;
    MLIRContext *ctx;
    Location loc;

    // inputs + init/output
    Value input1, input2, init;
    MemRefType type1, type2, initType, outputType;

    // input element info
    mlir::Type inputElementType;
    uint32_t inputElementSize; // bytes per element

    // shape/offset
    llvm::ArrayRef<int64_t> input1Shape, input2Shape, outputShape;
    uint64_t inputOffset;      // raw byte offset from memref
    uint64_t inputOffsetBytes; // #elements total

    // strides
    SmallVector<int64_t> input1Strides, input2Strides, outputStrides;
};

template <typename OpTy> LogicalResult prepareParams(BinaryOpParams<OpTy> &P) {

    P.input1 = P.op.getInput1();
    P.input2 = P.op.getInput2();
    P.init = P.op.getInit();
    P.type1 = llvm::dyn_cast<MemRefType>(P.input1.getType());
    P.type2 = llvm::dyn_cast<MemRefType>(P.input2.getType());
    P.outputType = llvm::dyn_cast<MemRefType>(P.init.getType());

    // Scalar rhs is folded into weights/scale_bias, so type2 may differ from
    // type1; the non-scalar path enforces the match where input2 is used.
    P.inputElementType = P.type1.getElementType();
    P.inputElementSize = P.inputElementType.getIntOrFloatBitWidth() / 8;

    P.input1Shape = P.type1.getShape();
    P.input2Shape = P.type2.getShape();
    P.input1Strides = getEncodedStridesElements(P.type1);
    P.input2Strides = getEncodedStridesElements(P.type2);
    P.inputOffset = 0;
    P.inputOffsetBytes = P.inputOffset * P.inputElementSize;

    P.outputShape = P.outputType.getShape();
    P.outputStrides = getEncodedStridesElements(P.outputType);

    return success();
}

bool isWideKernel1DValidConv(mlir::syna::torq_hl::Conv2DOp op);
bool hasEkLoweringConv(mlir::syna::torq_hl::Conv2DOp op);
bool hasEkLoweringConv(mlir::syna::torq_hl::DepthwiseConv2DOp op);
bool hasEkLoweringMaxPool(mlir::syna::torq_hl::MaxPool2dOp op);

// How a maxpool is lowered to the NSS (see MaxPool2dPattern.cpp)
enum class MaxPoolLowering {
    None,         // Not supported on the NSS
    Vertical1D,   // kw == 1, stride == kernel along H, no padding, H multiple of kh
    Horizontal1D, // kh == 1, stride == kernel along W, no padding, W multiple of kw
    Generic       // Equal strides of 1 or 2, kernel within the HW limits
};

// Get the NSS lowering of a maxpool from its kernel [kh, kw], stride [sh, sw], padding
// [left, right, top, bottom] (-1 if unknown) and unpadded input height and width
MaxPoolLowering getMaxPoolLowering(
    ArrayRef<int64_t> kernel, ArrayRef<int64_t> stride, ArrayRef<int64_t> pad, int64_t inputH,
    int64_t inputW
);

// Get the [left, right, top, bottom] padding of the input of a linalg max pooling without folding
// it: the static padding of a tensor.pad, 0 if not padded, -1 if it can't be known (padding with a
// fill + insert_slice, or behind a reshape)
SmallVector<int64_t> getMaxPoolInputPadding(Value input, int hDim, int wDim);

struct FusionPlan {
    Operation *anchor;
    llvm::SmallVector<Operation *> neededOps;
    llvm::SmallVector<Operation *> opsToFuse;
    std::optional<Operation *> includedExpandShape;
    std::optional<Operation *> includedTranspose;
    std::optional<Operation *> includedCollapseShape;
    std::optional<int64_t> channelDim;
    // The op whose result channelDim is a dim of; nullptr means the fused output. It differs
    // when the bias was found in a broadcast, or in an op reading it through a broadcast map,
    // that comes before an included reshape.
    Operation *channelDimOp = nullptr;

    Value getFusedOutput() const {
        if (neededOps.empty()) {
            return anchor->getResult(0);
        }
        return neededOps.back()->getResult(0);
    }
    bool isFusable() const { return !neededOps.empty(); }
};

Value cloneAndReplaceToBody(
    OpBuilder &destBuilder, llvm::SmallVectorImpl<Operation *> &ops, IRMapping &mapping,
    Block *srcBlock = nullptr, Block *destBlock = nullptr
);

Value createClonedBlock(
    OpBuilder &builder, FusionPlan &fusionPlan, llvm::SmallVectorImpl<Operation *> &values,
    int fusionStartIdx, int fusionEndIdx, llvm::SmallVectorImpl<Operation *> &opsToDelete
);

Value getDefaultBiasScale(
    Operation *srcOp, RankedTensorType opType, PatternRewriter &rewriter, int biasDim
);

// Stride-2 NSS conv and depthwise conv kernels (both strides 2): output o of an axis reads the
// input window starting at 2*o + s - B, B = (k - 1) / 2 the leading kernel border, and s the
// stride_offset they infer from the pads. Pad values only enable border forging.
int64_t stride2LoweringOffset(::llvm::ArrayRef<int64_t> pads, int64_t kh, int64_t kw);

// True when the windows the kernels compute (see stride2LoweringOffset) are the windows the pads
// describe and the shapes fit the quadrant layout: even input extents, leading pads B - s, an
// output W of half the input W and an output H no taller. Shapes NCHW, pads LRTB.
bool isStride2ConvPadLegal(
    ::llvm::ArrayRef<int64_t> inputShape, ::llvm::ArrayRef<int64_t> outputShape, int64_t kh,
    int64_t kw, ::llvm::ArrayRef<int64_t> pads
);

// A stride-2 conv/depthwise conv rewritten into a legal one: the input is copied at growBegin
// into a buffer of paddedInputShape (filled with the pad value if needsFill), the op runs with
// newPads into newOutShape, and the original output is extracted at extractOffset.
struct Stride2PadPlan {
    SmallVector<int64_t, 4> growBegin;        // NCHW
    SmallVector<int64_t, 4> paddedInputShape; // NCHW
    SmallVector<int64_t, 4> newPads;          // LRTB
    SmallVector<int64_t, 4> newOutShape;      // NCHW
    SmallVector<int64_t, 4> extractOffset;    // NCHW
    bool needsGrow = false;
    bool needsFill = false;
};

std::optional<Stride2PadPlan> planStride2ConvPad(
    ::llvm::ArrayRef<int64_t> inputShape, ::llvm::ArrayRef<int64_t> outputShape, int64_t kh,
    int64_t kw, ::llvm::ArrayRef<int64_t> pads
);

} // namespace mlir::syna::torq
