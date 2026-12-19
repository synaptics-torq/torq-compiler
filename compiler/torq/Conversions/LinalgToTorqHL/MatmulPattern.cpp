// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Conversions/LinalgToTorqHL/Patterns.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/TorqHw.h"

#include "mlir/IR/DialectResourceBlobManager.h"

#include "torq/Utils/ComputeConstants.h"
#include "torq/Utils/ConversionUtils.h"

#include "iree/compiler/Dialect/Util/IR/UtilTypes.h"

#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Arith/Utils/Utils.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Utils/IndexingUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Transforms/DialectConversion.h"
#include "llvm/ADT/APFloat.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/Endian.h"
#include "llvm/Support/MathExtras.h"

#include <cmath>
#include <limits>
#include <optional>

#define DEBUG_TYPE "linalg-torq-matmul-pattern"

namespace mlir::syna::torq {

namespace {

Value stripTensorShapeCasts(Value value) {
    while (true) {
        if (auto expandOp = value.getDefiningOp<tensor::ExpandShapeOp>()) {
            value = expandOp.getSrc();
            continue;
        }
        if (auto collapseOp = value.getDefiningOp<tensor::CollapseShapeOp>()) {
            value = collapseOp.getSrc();
            continue;
        }
        break;
    }
    return value;
}

// If `value` (after shape casts) is a pure per-element sitofp->float widening of
// an integer weight (i8/i4/i2), return the integer source tensor; else null. Lets
// a weight-first quant matmul feed the packed weight to the matA/WRAM slot for
// W-bus expand (weight_format=SI) instead of streaming a materialized bf16 weight.
// Sub-byte widths are additionally bit-unpacked by the DEWR load (Kernel.cpp memNdl).
//
// Only the weight operand (input1 -> matA/WRAM) is peeled: the W-bus integer expand
// exists on the WRAM path only (getWeightMemoryFormat), so a sub-byte weight on input2
// (matB/IRAM data) could not be expanded. Operand roles are fixed by torq_hl.matmul, so
// the peelable weight is always input1.
Value peelSiToFpWeightCast(Value value) {
    auto genericOp = stripTensorShapeCasts(value).getDefiningOp<linalg::GenericOp>();
    if (!genericOp || genericOp.getNumDpsInputs() != 1 || genericOp.getNumDpsInits() != 1 ||
        !genericOp.isAllParallelLoops()) {
        return {};
    }
    auto maps = genericOp.getIndexingMapsArray();
    if (maps.size() != 2 || !maps[0].isIdentity() || !maps[1].isIdentity()) {
        return {};
    }
    auto inType = dyn_cast<RankedTensorType>(genericOp.getInputs()[0].getType());
    auto inIntType = inType ? dyn_cast<IntegerType>(inType.getElementType()) : nullptr;
    unsigned width = inIntType ? inIntType.getWidth() : 0;
    if (width != 8 && width != 4 && width != 2) {
        return {};
    }
    auto yieldOp = dyn_cast<linalg::YieldOp>(genericOp.getBody()->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1) {
        return {};
    }
    auto sitofpOp = yieldOp.getOperand(0).getDefiningOp<arith::SIToFPOp>();
    if (!sitofpOp) {
        return {};
    }
    auto arg = dyn_cast<BlockArgument>(sitofpOp.getIn());
    if (!arg || arg.getArgNumber() != 0) {
        return {};
    }
    return genericOp.getInputs()[0];
}

// Add the sitofp weight-cast producer chain (shape casts + the sitofp generic) to
// the matmul fuse group so TileAndFuse pulls the dequant into the matmul tile
// (W-bus expand) instead of tiling it as its own bf16-materializing loop.
void markSiToFpWeightCastFuseGroup(
    Value value, PatternRewriter &rewriter, const std::optional<IntegerAttr> &fuseGroupAttr
) {
    Value base = value;
    while (true) {
        if (auto expandOp = base.getDefiningOp<tensor::ExpandShapeOp>()) {
            markOpFuseGroup(expandOp, rewriter, fuseGroupAttr);
            base = expandOp.getSrc();
            continue;
        }
        if (auto collapseOp = base.getDefiningOp<tensor::CollapseShapeOp>()) {
            markOpFuseGroup(collapseOp, rewriter, fuseGroupAttr);
            base = collapseOp.getSrc();
            continue;
        }
        break;
    }
    if (auto genericOp = base.getDefiningOp<linalg::GenericOp>()) {
        markOpFuseGroup(genericOp, rewriter, fuseGroupAttr);
    }
}

arith::ConstantOp getConstantLikeTensorOp(Value value) {
    while (true) {
        if (auto constOp = value.getDefiningOp<arith::ConstantOp>()) {
            return constOp;
        }

        auto sliceOp = value.getDefiningOp<tensor::ExtractSliceOp>();
        if (!sliceOp) {
            return {};
        }
        value = sliceOp.getSource();
    }
}

uint64_t readLittleEndianBits(ArrayRef<char> data, int64_t elementIndex, unsigned byteWidth) {
    uint64_t bits = 0;
    int64_t offset = elementIndex * byteWidth;
    for (unsigned byte = 0; byte < byteWidth; ++byte) {
        bits |= static_cast<uint64_t>(static_cast<uint8_t>(data[offset + byte])) << (8 * byte);
    }
    return bits;
}

FailureOr<std::vector<APInt>> getIntegerConstantValues(arith::ConstantOp constOp) {
    auto type = dyn_cast<RankedTensorType>(constOp.getType());
    if (!type || ShapedType::isDynamicShape(type.getShape())) {
        return failure();
    }

    if (auto denseAttr = dyn_cast<DenseIntElementsAttr>(constOp.getValue())) {
        std::vector<APInt> values;
        values.reserve(denseAttr.getNumElements());
        llvm::append_range(values, denseAttr.getValues<APInt>());
        return values;
    }

    auto resourceAttr = dyn_cast<DenseResourceElementsAttr>(constOp.getValue());
    auto integerType = dyn_cast<IntegerType>(type.getElementType());
    if (!resourceAttr || !integerType) {
        return failure();
    }

    unsigned bitWidth = integerType.getWidth();
    if (bitWidth == 0 || bitWidth > 64) {
        return failure();
    }
    ArrayRef<char> data = resourceAttr.getData();

    std::vector<APInt> values;
    values.reserve(type.getNumElements());
    if (bitWidth % 8 == 0) {
        unsigned byteWidth = bitWidth / 8;
        if (data.size() != static_cast<size_t>(type.getNumElements() * byteWidth)) {
            return failure();
        }
        for (int64_t idx = 0, count = type.getNumElements(); idx < count; ++idx) {
            values.emplace_back(bitWidth, readLittleEndianBits(data, idx, byteWidth));
        }
        return values;
    }

    int64_t packedBitCount = type.getNumElements() * static_cast<int64_t>(bitWidth);
    size_t packedSize = static_cast<size_t>(llvm::divideCeil(packedBitCount, int64_t{8}));
    if (data.size() != packedSize) {
        return failure();
    }

    SmallVector<char> paddedData(data.begin(), data.end());
    paddedData.resize(data.size() + 2 * sizeof(uint64_t), 0);
    for (int64_t idx = 0, count = type.getNumElements(); idx < count; ++idx) {
        int64_t bitOffset = idx * bitWidth;
        uint64_t bits = llvm::support::endian::readAtBitAlignment<
            uint64_t, llvm::endianness::little, llvm::support::unaligned>(
            paddedData.data() + bitOffset / 8, bitOffset % 8
        );
        if (bitWidth < 64) {
            bits &= llvm::maskTrailingOnes<uint64_t>(bitWidth);
        }
        values.emplace_back(bitWidth, bits);
    }
    return values;
}

FailureOr<Value>
collapseReductionDimBlockParam(Location loc, Value value, PatternRewriter &rewriter) {
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || ShapedType::isDynamicShape(type.getShape())) {
        return failure();
    }
    if (type.getRank() == 2) {
        return value;
    }
    if (type.getRank() != 3 || type.getShape()[1] != 1) {
        return failure();
    }

    auto collapsedType = RankedTensorType::get(
        {type.getShape()[0], type.getShape()[2]}, type.getElementType(), type.getEncoding()
    );
    SmallVector<ReassociationIndices> reassociation = {{0}, {1, 2}};
    return tensor::CollapseShapeOp::create(rewriter, loc, collapsedType, value, reassociation)
        .getResult();
}

/// Recreate `sliceOp` on `value`, with the column (trailing) dim size set to
/// `cols` when given. The offsets and strides are reused as they are: new
/// index arithmetic here does not fold and breaks the static offset checks
/// later.
static Value replaySliceWithCols(
    Location loc, Value value, tensor::ExtractSliceOp sliceOp, std::optional<int64_t> cols,
    PatternRewriter &rewriter
) {
    RankedTensorType sliceType = sliceOp.getResultType();
    int64_t colDim = sliceType.getRank() - 1;
    SmallVector<int64_t> shape(sliceType.getShape());
    SmallVector<OpFoldResult> sizes = sliceOp.getMixedSizes();
    if (cols) {
        shape[colDim] = *cols;
        sizes[colDim] = rewriter.getIndexAttr(*cols);
    }
    auto type =
        RankedTensorType::get(shape, cast<RankedTensorType>(value.getType()).getElementType());
    return tensor::ExtractSliceOp::create(
        rewriter, loc, type, value, sliceOp.getMixedOffsets(), sizes, sliceOp.getMixedStrides()
    );
}

/// If `sliceLikeValue` is produced by a tensor.extract_slice, recreate the
/// same slice on `value` but override the size of the trailing (column)
/// dimension to `wantedCols`.
///
/// This is used when the ExpandWeights bias requires an even column count.
/// The root bias constant may be padded with extra trailing columns, and this
/// helper adjusts the extracted slice width to match the padded bias width
/// while preserving the original offsets and strides.
///
/// Example:
///   tensor.extract_slice %src[0, 0, %arg0] [20, 1, 205] [1, 1, 1]
///
/// becomes:
///
///   tensor.extract_slice %bias[0, 0, %arg0] [20, 1, 206] [1, 1, 1]
///
/// A nested slice such as extract_slice(extract_slice(%zp[.., %i])[.., %j])
/// is replayed on %bias the same way, one extract_slice per level.
///
/// If `sliceLikeValue` is not an extract_slice, `value` is returned unchanged.
static Value maybeSliceLikeWithCols(
    Location loc, Value value, Value sliceLikeValue, int64_t wantedCols, PatternRewriter &rewriter
) {
    auto sliceOp = sliceLikeValue.getDefiningOp<tensor::ExtractSliceOp>();
    if (!sliceOp)
        return value;

    int64_t rank = sliceOp.getResultType().getRank();
    int64_t colDim = rank - 1;

    // `value` has the root constant's shape (getConstantLikeTensorOp walks
    // back through every slice to the root constant). But `sliceLikeValue`
    // can be a slice of a slice: the tile loop and the slicing forall both
    // cut the column dim. Replay each enclosing extract_slice on `value`
    // first (outermost first), so the outer tile offsets are kept.
    SmallVector<tensor::ExtractSliceOp> parents;
    for (auto parent = sliceOp.getSource().getDefiningOp<tensor::ExtractSliceOp>(); parent;
         parent = parent.getSource().getDefiningOp<tensor::ExtractSliceOp>()) {
        if (parent.getResultType().getRank() != rank || !parent.hasUnitStride())
            break;
        parents.push_back(parent);
    }
    for (tensor::ExtractSliceOp parent : llvm::reverse(parents)) {
        // Widen the parent to an even column count when `value` has room, as
        // the bias itself is padded to an even width.
        std::optional<int64_t> cols;
        int64_t parentCols = parent.getResultType().getDimSize(colDim);
        int64_t valueCols = cast<RankedTensorType>(value.getType()).getDimSize(colDim);
        if (!ShapedType::isDynamic(parentCols) && !ShapedType::isDynamic(valueCols)) {
            int64_t padded = llvm::alignTo(parentCols, 2);
            if (padded <= valueCols)
                cols = padded;
        }
        value = replaySliceWithCols(loc, value, parent, cols, rewriter);
    }

    return replaySliceWithCols(loc, value, sliceOp, wantedCols, rewriter);
}

} // namespace

/// Build the negated zero-point tensor used to produce the ExpandWeightsOp bias.
///
/// The result is a 2D constant [rows, cols]. If
/// cols is odd, it is padded to cols+1 with zeros because the torq HW requires
/// the bias column count to be even.
FailureOr<Value> buildReductionDimBias(
    Location loc, Value scales, Value zeroPoints, PatternRewriter &rewriter,
    linalg::GenericOp anchorOp, int64_t biasCols
) {
    arith::ConstantOp scaleConstOp = getConstantLikeTensorOp(scales);
    arith::ConstantOp zeroPointConstOp = getConstantLikeTensorOp(zeroPoints);
    if (!scaleConstOp || !zeroPointConstOp) {
        return failure();
    }

    auto scaleConstType = dyn_cast<RankedTensorType>(scaleConstOp.getType());
    auto zeroPointConstType = dyn_cast<RankedTensorType>(zeroPointConstOp.getType());
    auto scaleType = dyn_cast<RankedTensorType>(scales.getType());
    auto zeroPointType = dyn_cast<RankedTensorType>(zeroPoints.getType());

    // We need the root constants to materialize the bias values, even when the
    // dequant operands are extract_slice views into those constants.
    if (!scaleConstType || !zeroPointConstType || !scaleType || !zeroPointType) {
        return failure();
    }

    // Check the effective dequant operand shapes, not just the root constant
    // shapes. Tiled DQL may use a small scale constant with a zero-point slice
    // from a larger root constant, but the consumed tile shapes must match.
    if (scaleType.getShape() != zeroPointType.getShape() ||
        ShapedType::isDynamicShape(scaleType.getShape()) ||
        ShapedType::isDynamicShape(zeroPointType.getShape()) ||
        ShapedType::isDynamicShape(zeroPointConstType.getShape())) {
        return failure();
    }

    int64_t rank = zeroPointConstType.getRank();
    if (rank != 2 && rank != 3) {
        LLVM_DEBUG(llvm::dbgs() << "buildReductionDimBias: unsupported bias rank " << rank << "\n");
        return failure();
    }

    SmallVector<int64_t> biasShape(
        zeroPointConstType.getShape().begin(), zeroPointConstType.getShape().end()
    );

    int64_t colDim = biasShape.size() - 1;
    int64_t rootCols = biasShape[colDim];

    if (biasCols > rootCols) {
        biasShape[colDim] = biasCols;
        // only matters for unsliced small constants
    }

    if (biasCols % 2 == 0 && rootCols % 2 != 0) {
        biasShape[colDim] = rootCols + 1;
    }

    auto sliceOp = zeroPoints.getDefiningOp<tensor::ExtractSliceOp>();
    if (!sliceOp)
        sliceOp = scales.getDefiningOp<tensor::ExtractSliceOp>();

    if (sliceOp) {
        auto resultType = cast<RankedTensorType>(sliceOp.getResultType());
        int64_t tileCols = resultType.getDimSize(resultType.getRank() - 1);

        if (tileCols % 2 != 0) {
            int64_t rootCols = biasShape[colDim];
            int64_t paddedTileCols = tileCols + 1;
            int64_t numTiles = llvm::divideCeil(rootCols, tileCols);

            // Example: root=1024, tile=205
            // new root = 4 * 205 + 206 = 1026
            biasShape[colDim] = (numTiles - 1) * tileCols + paddedTileCols;
        }
    }

    ArrayRef<int64_t> oldShape = zeroPointConstType.getShape();
    int64_t oldCols = oldShape.back();
    int64_t newCols = biasShape.back();

    auto copyPaddedBiasValues = [&](auto &paddedBiasValues, const auto &biasValues) {
        if (rank == 2) {
            int64_t rows = oldShape[0];

            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t c = 0; c < oldCols; ++c)
                    paddedBiasValues[r * newCols + c] = biasValues[r * oldCols + c];
            }
        }
        else if (rank == 3) {
            int64_t rows = oldShape[0];
            int64_t mid = oldShape[1];

            for (int64_t r = 0; r < rows; ++r) {
                for (int64_t m = 0; m < mid; ++m) {
                    for (int64_t c = 0; c < oldCols; ++c)
                        paddedBiasValues[(r * mid + m) * newCols + c] =
                            biasValues[(r * mid + m) * oldCols + c];
                }
            }
        }
    };

    auto zeroPointElementType = dyn_cast<IntegerType>(zeroPointConstType.getElementType());
    if (!zeroPointElementType) {
        // Not supported by the expand_weights path; fail the match quietly so
        // other patterns (e.g. the mixed-quant matmul conversion) can claim
        // the chain instead of aborting the conversion pass.
        return failure();
    }

    FailureOr<std::vector<APInt>> maybeBiasValues = getIntegerConstantValues(zeroPointConstOp);
    if (failed(maybeBiasValues)) {
        return failure();
    }

    // The bias is the negated zero point. Negating in the zero point's native
    // width overflows for the most-negative value (e.g. i4: -(-8) wraps back to
    // -8 instead of +8), which corrupts every block using that zero point. Sub-byte
    // zero points are widened to 8 bits, which always has room; an 8-bit or wider
    // zero point whose negation does not fit (i8 -128, u8 above 128) fails instead.
    // getIntegerConstantValues returns the raw bit pattern, so sign-extend for
    // signed zero points and zero-extend for unsigned ones.
    bool zeroPointUnsigned = dequantHasUnsignedZeroPoint(anchorOp);
    unsigned biasWidth = zeroPointElementType.getWidth();
    if (biasWidth < 8)
        biasWidth = 8;
    auto biasElementType = rewriter.getIntegerType(biasWidth);

    std::vector<APInt> paddedBiasValues(ShapedType::getNumElements(biasShape), APInt(biasWidth, 0));
    std::vector<APInt> negatedBiasValues;
    negatedBiasValues.reserve(maybeBiasValues->size());
    for (APInt value : *maybeBiasValues) {
        int64_t negated =
            -(zeroPointUnsigned ? static_cast<int64_t>(value.getZExtValue()) : value.getSExtValue()
            );
        if (!llvm::isIntN(biasWidth, negated)) {
            LLVM_DEBUG(
                llvm::dbgs() << "buildReductionDimBias: -zp " << negated << " does not fit i"
                             << biasWidth << "\n"
            );
            return failure();
        }
        negatedBiasValues.push_back(APInt(biasWidth, negated, /*isSigned=*/true));
    }
    copyPaddedBiasValues(paddedBiasValues, negatedBiasValues);

    auto biasType = RankedTensorType::get(biasShape, biasElementType);
    auto biasAttr = DenseIntElementsAttr::get(biasType, paddedBiasValues);
    Value bias = arith::ConstantOp::create(rewriter, loc, biasType, biasAttr);

    if (auto sliceOp = zeroPoints.getDefiningOp<tensor::ExtractSliceOp>()) {
        bias = maybeSliceLikeWithCols(loc, bias, zeroPoints, biasCols, rewriter);
    }
    else if (auto sliceOp = scales.getDefiningOp<tensor::ExtractSliceOp>()) {
        bias = maybeSliceLikeWithCols(loc, bias, scales, biasCols, rewriter);
    }
    return collapseReductionDimBlockParam(loc, bias, rewriter);
}

namespace {

/// Sets splatZp to the value of a splat zero point, or to std::nullopt if it is
/// not a splat. Fails if the splat is not an exact integer whose negation fits
/// in i8. The frontend folds a uniform zero point into a float splat.
LogicalResult getSplatIntegerZeroPoint(
    Value zeroPoints, linalg::GenericOp anchorOp, std::optional<int64_t> &splatZp
) {
    splatZp = std::nullopt;
    arith::ConstantOp constOp = getConstantLikeTensorOp(zeroPoints);
    auto denseAttr = constOp ? dyn_cast<DenseElementsAttr>(constOp.getValue()) : nullptr;
    if (!denseAttr || !denseAttr.isSplat()) {
        return success();
    }
    int64_t zeroPoint;
    Type elementType = denseAttr.getElementType();
    if (isa<IntegerType>(elementType)) {
        APInt value = denseAttr.getSplatValue<APInt>();
        zeroPoint = dequantHasUnsignedZeroPoint(anchorOp)
                        ? static_cast<int64_t>(value.getZExtValue())
                        : value.getSExtValue();
    }
    else if (isa<FloatType>(elementType)) {
        APFloat value = denseAttr.getSplatValue<APFloat>();
        APSInt intValue(64, /*isUnsigned=*/false);
        bool isExact = false;
        if (value.convertToInteger(intValue, APFloat::rmTowardZero, &isExact) != APFloat::opOK ||
            !isExact) {
            return failure();
        }
        zeroPoint = intValue.getExtValue();
    }
    else {
        return failure();
    }
    // Check zeroPoint, not -zeroPoint, so the negation cannot overflow.
    if (zeroPoint < -127 || zeroPoint > 128) {
        return failure();
    }
    splatZp = zeroPoint;
    return success();
}

/// Returns no bias for a zero splat, else an i8 splat of -zeroPoint.
Value buildSplatReductionDimBias(
    linalg::GenericOp anchorOp, int64_t zeroPoint, int64_t groups, int64_t cols,
    PatternRewriter &rewriter
) {
    if (zeroPoint == 0) {
        return Value{};
    }
    return createI8Const(rewriter, anchorOp, {static_cast<int8_t>(-zeroPoint)}, {groups, cols});
}

/// Matches the simplified block-quantized dequant linalg.generic produced by
/// applyBlockQuantizedMatmulInput in OptimizeMatmulOpPattern.
///
/// The generic has the form:
///   linalg.generic {
///     indexing_maps = [identity, broadcast_map, broadcast_map, identity],
///     iterator_types = ["parallel", "parallel", "parallel"]
///   } ins(%weight : tensor<GxBxNxi8>, %scale : tensor<Gx1xNxbf16>,
///         %zp : tensor<Gx1xNxi8>)
///     outs(%out : tensor<GxBxNxbf16>) {
///       extsi/extui weight, extsi/extui zp, subi, sitofp, mulf scale
///   }
///
/// Where the broadcast maps use constant-0 for the block dimension (d1).
/// Weight shape [G, B, N] with G * B == K (ReductionDimBlocked).
bool matchBlockQuantizedExpandWeights(linalg::GenericOp genericOp) {
    if (!genericOp || genericOp.getNumDpsInputs() != 3 || genericOp.getNumDpsInits() != 1 ||
        !genericOp.isAllParallelLoops()) {
        return false;
    }

    auto resultType = dyn_cast<RankedTensorType>(genericOp.getResultTypes().front());
    if (!resultType || resultType.getRank() != 3 ||
        !(resultType.getElementType().isBF16() || resultType.getElementType().isF32()) ||
        ShapedType::isDynamicShape(resultType.getShape())) {
        return false;
    }

    auto weightType = dyn_cast<RankedTensorType>(genericOp.getInputs()[0].getType());
    auto scaleType = dyn_cast<RankedTensorType>(genericOp.getInputs()[1].getType());
    auto zeroPointType = dyn_cast<RankedTensorType>(genericOp.getInputs()[2].getType());
    if (!weightType || !scaleType || !zeroPointType || weightType.getRank() != 3 ||
        ShapedType::isDynamicShape(weightType.getShape())) {
        return false;
    }
    if (!(weightType.getElementType().isInteger(4) || weightType.getElementType().isInteger(8))) {
        return false;
    }
    if (scaleType.getElementType() != resultType.getElementType()) {
        return false;
    }
    if (!zeroPointType.getElementType().isInteger() &&
        zeroPointType.getElementType() != resultType.getElementType()) {
        return false;
    }

    // Weight map must be identity, output map must be identity
    auto indexingMaps = genericOp.getIndexingMapsArray();
    if (indexingMaps.size() != 4 || !indexingMaps[0].isIdentity() ||
        !indexingMaps[3].isIdentity()) {
        return false;
    }

    // Scale and zp maps: must be simple (only dim exprs and constants, no div/mod).
    // They may use constant-0 for broadcast dims, e.g. (d0,d1,d2)->(d0,0,d2).
    auto isSimpleBroadcastMap = [](AffineMap map) {
        if (map.getNumSymbols() != 0)
            return false;
        for (auto expr : map.getResults()) {
            if (!isa<AffineDimExpr>(expr) && !isa<AffineConstantExpr>(expr))
                return false;
        }
        return true;
    };
    if (!isSimpleBroadcastMap(indexingMaps[1]) || !isSimpleBroadcastMap(indexingMaps[2])) {
        return false;
    }

    // Verify weight shape makes sense: [G, B, N] where G*B could be K
    auto weightShape = weightType.getShape();
    if (weightShape[0] <= 0 || weightShape[1] <= 0 || weightShape[2] <= 0) {
        return false;
    }

    // Verify scale/zp are constants
    if (!getConstantLikeTensorOp(genericOp.getInputs()[1]) ||
        !getConstantLikeTensorOp(genericOp.getInputs()[2])) {
        return false;
    }

    // Verify the body matches the dequant pattern:
    // (weight - zp) * scale  (either integer sub or float sub variant)
    return matchMatmulRhsBlockQuantizedBody(genericOp);
}

/// Get the output type that the dequant generic + reshape chain produces when
/// used as a matmul input. Traces through collapse_shape/expand_shape to find
/// the final batch_matmul input type.
RankedTensorType getDequantMatmulInputType(linalg::GenericOp genericOp, Value matmulInput) {
    auto inputType = dyn_cast<RankedTensorType>(matmulInput.getType());
    if (!inputType) {
        return {};
    }
    // The matmul input should be rank-3 [1, K, N]
    if (inputType.getRank() != 3 || inputType.getShape()[0] != 1) {
        return {};
    }
    auto weightShape = cast<RankedTensorType>(genericOp.getInputs()[0].getType()).getShape();
    int64_t K = weightShape[0] * weightShape[1];
    int64_t N = weightShape[2];
    if (inputType.getShape()[1] != K || inputType.getShape()[2] != N) {
        return {};
    }
    return inputType;
}

FailureOr<Value> maybeFoldBlockQuantizedMatmulInput(
    Value input, PatternRewriter &rewriter,
    const std::optional<IntegerAttr> &maybeFuseGroupAttr = std::nullopt
) {
    Value baseInput = stripTensorShapeCasts(input);
    auto genericOp = baseInput.getDefiningOp<linalg::GenericOp>();
    if (!matchBlockQuantizedExpandWeights(genericOp)) {
        return failure();
    }

    auto outputType = getDequantMatmulInputType(genericOp, input);
    if (!outputType) {
        return failure();
    }

    // Marking mode: mark the generic op and shape ops with fuse group, return early.
    if (maybeFuseGroupAttr) {
        markOpFuseGroup(genericOp, rewriter, maybeFuseGroupAttr);
        // Also mark the intermediate shape cast ops
        for (Value current = input; current != baseInput;) {
            Operation *defOp = current.getDefiningOp();
            if (!defOp)
                break;
            if (auto expandOp = dyn_cast<tensor::ExpandShapeOp>(defOp)) {
                markOpFuseGroup(expandOp, rewriter, maybeFuseGroupAttr);
                current = expandOp.getSrc();
                continue;
            }
            if (auto collapseOp = dyn_cast<tensor::CollapseShapeOp>(defOp)) {
                markOpFuseGroup(collapseOp, rewriter, maybeFuseGroupAttr);
                current = collapseOp.getSrc();
                continue;
            }
            break;
        }
        return input;
    }

    // Lowering mode: build the ExpandWeightsOp
    auto weightType = cast<RankedTensorType>(genericOp.getInputs()[0].getType());
    ArrayRef<int64_t> weightShape = weightType.getShape();
    int64_t groups = weightShape[0];
    int64_t blockSize = weightShape[1];
    int64_t cols = weightShape[2];

    if (groups <= 0 || blockSize <= 0 || cols <= 0 ||
        blockSize > std::numeric_limits<int32_t>::max()) {
        return failure();
    }

    // The output type for ExpandWeightsOp is [1, K, N] where K = groups * blockSize
    Location loc = genericOp.getLoc();

    // Flatten weight: [G, B, N] -> [K, N]
    auto flattenedWeightType = RankedTensorType::get(
        {groups * blockSize, cols}, weightType.getElementType(), weightType.getEncoding()
    );
    SmallVector<ReassociationIndices> weightReassociation = {{0, 1}, {2}};
    Value flattenedWeights = tensor::CollapseShapeOp::create(
        rewriter, loc, flattenedWeightType, genericOp.getInputs()[0], weightReassociation
    );

    Value scales = genericOp.getInputs()[1];
    Value zeroPoints = genericOp.getInputs()[2];

    // Before the scales are collapsed, so a rejected splat builds no more IR.
    std::optional<int64_t> splatZp;
    if (failed(getSplatIntegerZeroPoint(zeroPoints, genericOp, splatZp))) {
        return failure();
    }

    FailureOr<Value> collapsedScales = collapseReductionDimBlockParam(loc, scales, rewriter);
    if (failed(collapsedScales)) {
        return failure();
    }

    int64_t biasCols = llvm::alignTo(cols, 2);
    FailureOr<Value> bias =
        splatZp ? FailureOr<Value>(buildSplatReductionDimBias(
                      genericOp, *splatZp,
                      cast<RankedTensorType>(zeroPoints.getType()).getDimSize(0), biasCols, rewriter
                  ))
                : buildReductionDimBias(loc, scales, zeroPoints, rewriter, genericOp, biasCols);
    if (failed(bias)) {
        return failure();
    }

    auto [outMin, outMax] = getDTypeRange(outputType.getElementType());
    Value expandedBias = *bias;

    auto biasType =
        expandedBias ? cast<RankedTensorType>(expandedBias.getType()) : RankedTensorType();
    if (biasType && !biasType.getElementType().isF32()) {
        auto biasF32Type = RankedTensorType::get(
            biasType.getShape(), rewriter.getF32Type(), biasType.getEncoding()
        );
        Value biasF32 = createInitTensor(genericOp, rewriter, biasF32Type);

        auto expandBiasToF32Op = torq_hl::ExpandWeightsOp::create(
            rewriter, loc, biasF32Type, biasF32, outMin, outMax, *collapsedScales, expandedBias,
            /*block_size=*/1, Value{}
        );
        expandedBias = expandBiasToF32Op.getOutput();
    }

    auto expandWeightsOp = torq_hl::ExpandWeightsOp::create(
        rewriter, loc, outputType, createInitTensor(genericOp, rewriter, outputType), outMin,
        outMax, *collapsedScales, flattenedWeights, static_cast<uint32_t>(blockSize), expandedBias
    );
    return expandWeightsOp.getOutput();
}

bool isMatmulFusibleFp8CastOp(linalg::GenericOp genericOp) {
    if (!genericOp) {
        return false;
    }

    if (genericOp.getNumDpsInputs() != 1) {
        return false;
    }

    if (genericOp.getNumDpsInits() != 1) {
        return false;
    }

    if (!genericOp.isAllParallelLoops()) {
        return false;
    }

    if (!llvm::all_of(genericOp.getIndexingMapsArray(), [](AffineMap map) {
            return map.isIdentity();
        })) {
        return false;
    }

    if (genericOp.payloadUsesValueFromOperand(genericOp.getDpsInitOperand(0))) {
        return false;
    }

    auto inputType = dyn_cast<RankedTensorType>(genericOp.getInputs()[0].getType());
    auto resultType = dyn_cast<RankedTensorType>(genericOp.getResult(0).getType());
    if (!inputType || !resultType || inputType.getShape() != resultType.getShape() ||
        !isa<Float8E5M2Type>(inputType.getElementType()) || !resultType.getElementType().isBF16()) {
        return false;
    }

    auto yieldOp = dyn_cast<linalg::YieldOp>(genericOp.getBody()->getTerminator());
    if (!yieldOp || yieldOp.getNumOperands() != 1) {
        return false;
    }

    auto extOp = yieldOp.getOperand(0).getDefiningOp<arith::ExtFOp>();
    if (!extOp || extOp.getIn().getType() != inputType.getElementType() ||
        extOp.getResult().getType() != resultType.getElementType()) {
        return false;
    }

    auto inputArg = dyn_cast<BlockArgument>(extOp.getIn());
    return inputArg && inputArg.getOwner() == genericOp.getBody() && inputArg.getArgNumber() == 0;
}

FailureOr<Value> buildFp8CastExpandWeightsOp(
    Location loc, Value packedWeights, RankedTensorType outputType, PatternRewriter &rewriter,
    linalg::GenericOp anchorOp
) {
    if (!outputType || !outputType.getElementType().isBF16() ||
        ShapedType::isDynamicShape(outputType.getShape())) {
        return failure();
    }

    auto packedWeightType = dyn_cast<RankedTensorType>(packedWeights.getType());
    if (!packedWeightType || !isa<Float8E5M2Type>(packedWeightType.getElementType()) ||
        ShapedType::isDynamicShape(packedWeightType.getShape())) {
        return failure();
    }

    ArrayRef<int64_t> packedShape = packedWeightType.getShape();
    ArrayRef<int64_t> outputShape = outputType.getShape();
    if (outputType.getRank() == packedWeightType.getRank() + 1) {
        if (outputShape.empty() || outputShape.front() != 1) {
            return failure();
        }
        outputShape = outputShape.drop_front();
    }
    if (packedShape != outputShape || outputShape.size() < 2) {
        return failure();
    }

    int64_t rows = outputShape[outputShape.size() - 2];
    int64_t cols = outputShape.back();
    if (rows <= 0 || cols <= 0 || cols > std::numeric_limits<int32_t>::max()) {
        return failure();
    }

    const llvm::fltSemantics &bf16 = llvm::APFloat::BFloat();
    std::vector<APFloat> oneScale(rows, APFloat(bf16, "1.0"));
    SmallVector<int64_t, 2> scaleShape{rows, 1};
    Value scale = createFConst(rewriter, anchorOp, oneScale, scaleShape);

    auto [outMin, outMax] = getDTypeRange(outputType.getElementType());
    auto expandWeightsOp = torq_hl::ExpandWeightsOp::create(
        rewriter, loc, outputType, createInitTensor(anchorOp, rewriter, outputType), outMin, outMax,
        scale, packedWeights, static_cast<uint32_t>(cols), Value{} // bias
    );
    return expandWeightsOp.getOutput();
}

FailureOr<Value> maybeFoldFp8CastMatmulInput(
    Value input, PatternRewriter &rewriter,
    const std::optional<IntegerAttr> &maybeFuseGroupAttr = std::nullopt
) {
    Value baseInput = stripTensorShapeCasts(input);
    auto genericOp = baseInput.getDefiningOp<linalg::GenericOp>();
    if (!isMatmulFusibleFp8CastOp(genericOp)) {
        return failure();
    }

    // Marking mode: mark the generic op and return early (no IR mutation).
    if (markOpFuseGroup(genericOp, rewriter, maybeFuseGroupAttr)) {
        return input;
    }

    auto outputType = dyn_cast<RankedTensorType>(input.getType());
    if (!outputType) {
        return failure();
    }

    return buildFp8CastExpandWeightsOp(
        genericOp.getLoc(), genericOp.getInputs()[0], outputType, rewriter, genericOp
    );
}

/// Check if a linalg.generic represents a broadcasted batch matmul:
///   C[b,m,n] += A[b,m,k] * B[0,k,n]  (or A[0,m,k] * B[b,k,n])
/// Returns the broadcast input index (0 or 1), or std::nullopt if no match.
std::optional<int> findBatchMatmulBcastIdx(linalg::GenericOp op) {
    // Must have 2 inputs, 1 output, 4 iteration dims
    if (op.getNumDpsInputs() != 2 || op.getNumResults() != 1)
        return std::nullopt;

    auto iterTypes = op.getIteratorTypesArray();
    if (iterTypes.size() != 4)
        return std::nullopt;

    // Iterator types: [parallel, parallel, parallel, reduction]
    if (iterTypes[0] != utils::IteratorType::parallel ||
        iterTypes[1] != utils::IteratorType::parallel ||
        iterTypes[2] != utils::IteratorType::parallel ||
        iterTypes[3] != utils::IteratorType::reduction)
        return std::nullopt;

    // Check body: mulf + addf (or muli + addi for integer)
    auto &body = op.getBody()->getOperations();
    if (body.size() != 3) // mul, add, yield
        return std::nullopt;

    auto it = body.begin();
    Operation *firstOp = &*it++;
    Operation *secondOp = &*it++;
    if (!isa<arith::MulFOp, arith::MulIOp>(firstOp) || !isa<arith::AddFOp, arith::AddIOp>(secondOp))
        return std::nullopt;

    // Check indexing maps for broadcast pattern:
    // One input has constant 0 in its batch dim expression
    auto maps = op.getIndexingMapsArray();
    // Output map: (d0, d1, d2, d3) -> (d0, d1, d2)
    auto outMap = maps[2];
    if (outMap.getNumResults() != 3 ||
        outMap.getResult(0) != getAffineDimExpr(0, op.getContext()) ||
        outMap.getResult(1) != getAffineDimExpr(1, op.getContext()) ||
        outMap.getResult(2) != getAffineDimExpr(2, op.getContext()))
        return std::nullopt;

    // Check which input has constant-0 batch dim
    for (int i : {0, 1}) {
        auto map = maps[i];
        if (map.getNumResults() != 3)
            return std::nullopt;
        if (mlir::isa<AffineConstantExpr>(map.getResult(0)) &&
            mlir::cast<AffineConstantExpr>(map.getResult(0)).getValue() == 0) {
            return i;
        }
    }
    return std::nullopt;
}

/// Convert a broadcast-batch-matmul linalg.generic to torq_hl::MatMulOp.
/// The generic has indexing maps with constant-0 on one input's batch dim.
struct BroadcastBatchMatmulGenericRewrite : public OpRewritePattern<linalg::GenericOp> {
  private:
    const bool _markFuseGroups;

  public:
    BroadcastBatchMatmulGenericRewrite(MLIRContext *context, bool markFuseGroups)
        : OpRewritePattern<linalg::GenericOp>(context), _markFuseGroups(markFuseGroups) {}

    LogicalResult
    matchAndRewrite(linalg::GenericOp srcOp, PatternRewriter &rewriter) const override {
        if (_markFuseGroups && isMarkedFuseGroup(srcOp)) {
            return rewriter.notifyMatchFailure(srcOp, "Already marked");
        }

        std::optional<int> broadcastIdx = findBatchMatmulBcastIdx(srcOp);
        if (!broadcastIdx)
            return failure();

        // Input order in the generic: [lhs, rhs]
        Value input1 = srcOp.getInputs()[0]; // lhs
        Value input2 = srcOp.getInputs()[1]; // rhs

        if (_markFuseGroups) {
            // Fuse a weight-first sitofp weight-cast into the matmul tile. input1 only:
            // it is the matA/WRAM weight slot (see peelSiToFpWeightCast); input2 is data.
            if (peelSiToFpWeightCast(input1)) {
                markSiToFpWeightCastFuseGroup(
                    input1, rewriter, srcOp->template getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID)
                );
            }
            if (!markFuseGroupBackward(
                    srcOp.getResult(0),
                    // NB: we intentionally don't include the init operand in the list below. This
                    // makes sure the init is marked, and fused with the matmul.
                    {input1, input2}, rewriter,
                    srcOp->template getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID)
                ))
                return failure();
            return success();
        }

        // Weight-first quant matmul: feed the packed int weight straight to the
        // matA/WRAM slot for W-bus expand (see peelSiToFpWeightCast).
        if (Value intWeight = peelSiToFpWeightCast(input1)) {
            input1 = intWeight;
        }

        const std::vector<int32_t> bias = {0};
        const std::vector<int32_t> scale = {1};

        auto srcResultType = mlir::cast<RankedTensorType>(srcOp.getResult(0).getType());
        auto [outMin, outMax] = getDTypeRange(srcResultType.getElementType());

        auto matMulOp = torq_hl::MatMulOp::create(
            rewriter, srcOp->getLoc(), srcOp.getResult(0).getType(),
            createInitTensor(srcOp, rewriter, srcResultType), 0, outMin, outMax, 0,
            createI32Const(rewriter, srcOp, interleave(bias, scale)), input1, input2
        );

        // linalg ops (OpTy) are mostly accumulating, but torq_hl::MatmulOp is not, so we do the
        // addition explicitly.
        FailureOr<Value> resultVal =
            addInitToResult(srcOp.getOutputs().front(), matMulOp.getResult(0), rewriter);
        if (failed(resultVal)) {
            rewriter.eraseOp(matMulOp);
            return rewriter.notifyMatchFailure(srcOp, "failed to add the init value");
        }

        rewriter.replaceOp(srcOp, *resultVal);

        return success();
    }
};

template <typename OpTy> struct MatmulOpRewrite final : public OpRewritePattern<OpTy> {
  private:
    const bool _markFuseGroups;

  public:
    MatmulOpRewrite(MLIRContext *context, bool markFuseGroups)
        : OpRewritePattern<OpTy>(context), _markFuseGroups(markFuseGroups) {}

    LogicalResult matchAndRewrite(OpTy srcOp, PatternRewriter &rewriter) const override {
        if (_markFuseGroups && isMarkedFuseGroup(srcOp)) {
            return rewriter.notifyMatchFailure(srcOp, "Already marked");
        }

        std::optional<IntegerAttr> maybeFuseGroupAttr = std::nullopt;
        Value lhs = srcOp.getOperand(0);
        Value rhs = srcOp.getOperand(1);

        if (_markFuseGroups) {
            // Discovery-only: do not run maybeFold* here; those helpers can
            // materialize ExpandWeights when marking fails and break greedy convergence.
            if (peelSiToFpWeightCast(srcOp.getOperand(0))) {
                markSiToFpWeightCastFuseGroup(
                    srcOp.getOperand(0), rewriter,
                    srcOp->template getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID)
                );
            }
            if (!markFuseGroupBackward(
                    srcOp.getResult(0),
                    // NB: we intentionally don't include the init operand in the list below. This
                    // makes sure the init is marked, and fused with the matmul.
                    {lhs, rhs}, rewriter,
                    srcOp->template getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID)
                ))
                return failure();
            return success();
        }

        if (FailureOr<Value> foldedLhs =
                maybeFoldBlockQuantizedMatmulInput(lhs, rewriter, maybeFuseGroupAttr);
            succeeded(foldedLhs)) {
            lhs = *foldedLhs;
        }
        else if (FailureOr<Value> foldedLhs =
                     maybeFoldFp8CastMatmulInput(lhs, rewriter, maybeFuseGroupAttr);
                 succeeded(foldedLhs)) {
            lhs = *foldedLhs;
        }

        if (FailureOr<Value> foldedRhs =
                maybeFoldBlockQuantizedMatmulInput(rhs, rewriter, maybeFuseGroupAttr);
            succeeded(foldedRhs)) {
            rhs = *foldedRhs;
        }
        else if (FailureOr<Value> foldedRhs =
                     maybeFoldFp8CastMatmulInput(rhs, rewriter, maybeFuseGroupAttr);
                 succeeded(foldedRhs)) {
            rhs = *foldedRhs;
        }

        // Weight-first quant matmul: feed the packed int weight to the matA/WRAM slot
        // for W-bus expand (see peelSiToFpWeightCast). The dequant scale stays as the
        // downstream mul (scale-after-matmul). Only operand 0 is the weight slot:
        // operand 1 is the IRAM/data slot and cannot carry an int weight vs a bf16 input.
        if (Value intWeight = peelSiToFpWeightCast(lhs)) {
            lhs = intWeight;
        }

        const std::vector<int32_t> bias = {0};
        const std::vector<int32_t> scale = {1};

        auto srcResultType = mlir::cast<RankedTensorType>(srcOp.getResult(0).getType());
        auto [outMin, outMax] = getDTypeRange(srcResultType.getElementType());

        Value biasScale = createI32Const(rewriter, srcOp, interleave(bias, scale));
        auto matMulOp = torq_hl::MatMulOp::create(
            rewriter, srcOp->getLoc(), srcOp.getResult(0).getType(),
            createInitTensor(srcOp, rewriter, srcResultType), 0, outMin, outMax, 0, biasScale, lhs,
            rhs
        );

        // linalg ops (OpTy) are mostly accumulating, but torq_hl::MatmulOp is not, so we do the
        // addition explicitly.
        FailureOr<Value> resultVal =
            addInitToResult(srcOp.getOutputs().front(), matMulOp.getResult(0), rewriter);
        if (failed(resultVal)) {
            rewriter.eraseOp(matMulOp);
            return rewriter.notifyMatchFailure(srcOp, "failed to add the init value");
        }

        rewriter.replaceOp(srcOp, *resultVal);

        return success();
    }
};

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

// The per-channel (depthwise) raise's epilogue is built over the collapsed [C, 1]
// result and ends with an expand back to [C, 1, 1]:
// batch_matmul -> collapse -> colsum correction -> (drs row correction) -> sitofp
// -> mulf -> expand. The views are pure rank changes; they do not implement
// TilingInterface, so they join the walk but not the marked group, and the
// backward marker stops at the collapse (the primary matmul is marked
// explicitly by the caller). Everything else follows the rank-2 collector's
// rules: single-use elementwise chain, auxiliary rowsum matmul, boundary sweep.
void collectRaisedBatchMatmulEpilogue(
    linalg::BatchMatmulOp matmulOp, SmallVectorImpl<Operation *> &groupOps,
    SmallVector<Value> &boundary
) {
    auto shape = cast<RankedTensorType>(matmulOp.getResult(0).getType()).getShape();
    groupOps.push_back(matmulOp.getOperation());
    DenseSet<Operation *> inGroup{matmulOp.getOperation()};

    Value tail = matmulOp.getResult(0);
    SmallVector<int64_t> tailShape(shape.begin(), shape.end());
    while (tail.hasOneUse()) {
        Operation *user = *tail.getUsers().begin();
        if (auto collapse = dyn_cast<tensor::CollapseShapeOp>(user)) {
            auto viewShape = collapse.getResultType().getShape();
            tailShape.assign(viewShape.begin(), viewShape.end());
            groupOps.push_back(collapse);
            inGroup.insert(collapse);
            tail = collapse.getResult();
            continue;
        }
        if (auto expand = dyn_cast<tensor::ExpandShapeOp>(user)) {
            groupOps.push_back(expand);
            inGroup.insert(expand);
            break;
        }
        if (!isElementwiseOverShape(user, tailShape))
            break;
        groupOps.push_back(user);
        inGroup.insert(user);
        tail = user->getResult(0);
        // The raise's dequant is a per-tensor mulf, so no bias/clamp extensions
        // are walked here (unlike the shared-weight path).
    }
    Operation *outputOp = groupOps.back();

    // The [C,2] rowsum reaches the row correction through an extract_slice; the
    // backward marker cannot cross that edge, so retain the narrow matmul
    // explicitly, as the rank-2 collector does.
    for (size_t i = 0; i < groupOps.size(); ++i)
        for (Value operand : groupOps[i]->getOperands()) {
            Value source = operand;
            if (auto sliceOp = source.getDefiningOp<tensor::ExtractSliceOp>())
                source = sliceOp.getSource();
            auto auxiliary = source.getDefiningOp<linalg::MatmulOp>();
            if (!auxiliary || !auxiliary->hasAttr(TORQ_RAISED_MATMUL_INTEGER) ||
                inGroup.contains(auxiliary))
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
    // last even though the auxiliary sweep appended past it.
    std::swap(groupOps.back(), *llvm::find(groupOps, outputOp));
}

// The per-channel (depthwise) raise is a linalg.batch_matmul, which the generic
// MatmulOpRewrite would convert without carrying the raised attributes over: it
// drops the unsigned LHS (every activation byte >= 128 would multiply as signed)
// and marks only the group backwards, leaving the correction epilogue out of it.
// Claim it here instead.
struct BatchedRaisedMatmulPattern : public OpRewritePattern<linalg::BatchMatmulOp> {
    BatchedRaisedMatmulPattern(MLIRContext *context, bool markFuseGroups)
        // Ahead of MatmulOpRewrite's default benefit (1) so the raised matmul
        // is claimed before the generic rewrite.
        : OpRewritePattern(context, /*benefit=*/2), _markFuseGroups(markFuseGroups) {}

    LogicalResult
    matchAndRewrite(linalg::BatchMatmulOp matmulOp, PatternRewriter &rewriter) const override {
        if (!matmulOp->hasAttr(TORQ_RAISED_MATMUL_INTEGER))
            return rewriter.notifyMatchFailure(matmulOp, "not a raised MatMulInteger");
        if (_markFuseGroups && isMarkedFuseGroup(matmulOp))
            return rewriter.notifyMatchFailure(matmulOp, "Already marked");

        if (_markFuseGroups) {
            SmallVector<Operation *> groupOps;
            SmallVector<Value> boundary;
            collectRaisedBatchMatmulEpilogue(matmulOp, groupOps, boundary);
            auto fuseGroupAttr = matmulOp->getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID);
            markFuseGroupBackward(groupOps.back()->getResult(0), boundary, rewriter, fuseGroupAttr);
            // The views break the backward walk, so the primary matmul (and the
            // auxiliary) are marked explicitly; marking is idempotent for the
            // ops the walk already reached.
            for (Operation *groupOp : groupOps)
                if (isa<TilingInterface>(groupOp))
                    markOpFuseGroup(groupOp, rewriter, fuseGroupAttr);
            return success();
        }

        // Fallback rewrite: plain torq_hl.matmul with neutral bias/scale and the
        // unsigned LHS carried over.
        auto outTy = cast<RankedTensorType>(matmulOp.getResult(0).getType());
        auto [outMin, outMax] = getDTypeRange(outTy.getElementType());
        const std::vector<int32_t> bias = {0};
        const std::vector<int32_t> scale = {1};
        Value biasScale = createI32Const(rewriter, matmulOp, interleave(bias, scale));
        auto matMulOp = torq_hl::MatMulOp::create(
            rewriter, matmulOp->getLoc(), outTy, createInitTensor(matmulOp, rewriter, outTy), 0,
            outMin, outMax, 0, biasScale, matmulOp.getOperand(0), matmulOp.getOperand(1),
            matmulOp->hasAttr(TORQ_MATMUL_LHS_UNSIGNED)
        );
        // The raise inits with a zero splat, so there is nothing to add back.
        rewriter.replaceOp(matmulOp, matMulOp.getResult(0));
        return success();
    }

  private:
    const bool _markFuseGroups;
};

} // namespace

void populateLinalgToTorqHLBatchedRaisedMatmulPatterns(
    MLIRContext *context, RewritePatternSet &patterns, bool markFuseGroups
) {
    patterns.insert<BatchedRaisedMatmulPattern>(context, markFuseGroups);
}

void populateLinalgToTorqHLMatmulPatterns(
    MLIRContext *context, RewritePatternSet &patterns, bool markFuseGroups
) {
    // Make sure to add the new class to isTorqMatmulOp function if here is changed.
    patterns.insert<MatmulOpRewrite<linalg::BatchMatmulOp>>(context, markFuseGroups);
    patterns.insert<MatmulOpRewrite<linalg::DotOp>>(context, markFuseGroups);
    patterns.insert<MatmulOpRewrite<linalg::MatvecOp>>(context, markFuseGroups);

    // TODO: Add fuse group marking support for broadcast batch matmul.
    patterns.insert<BroadcastBatchMatmulGenericRewrite>(context, markFuseGroups);
}

} // namespace mlir::syna::torq
