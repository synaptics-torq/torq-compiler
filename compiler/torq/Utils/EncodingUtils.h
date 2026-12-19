#pragma once

#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "torq/Dialect/TorqHL/TorqHLAttrs.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::syna {

struct EncodingRequirements {
    torq_hl::MemorySpace memorySpace;
    SmallVector<int64_t> stridesAlign{};
    int64_t paddingAlign = 0;
    bool onlyDense = false;
    /// number of innermost dims that must be dense: one contiguous block with natural strides,
    /// not cut by a slice
    int64_t denseInnerDims = 0;

    torq_hl::TensorEncodingRequirementsAttr toAttr(MLIRContext *ctx) const {
        return torq_hl::TensorEncodingRequirementsAttr::get(
            ctx, memorySpace, stridesAlign, paddingAlign, onlyDense, denseInnerDims
        );
    }

    static EncodingRequirements fromAttr(torq_hl::TensorEncodingRequirementsAttr attr) {
        return {
            attr.getMemSpace(),
            SmallVector<int64_t>(attr.getStridesAlign().begin(), attr.getStridesAlign().end()),
            attr.getPaddingAlign(), attr.getOnlyDense(), attr.getDenseInnerDims()
        };
    }
};

/// returns the memory space of a given type
torq_hl::MemorySpace getEncodingMemorySpace(ShapedType type);

/// return true if the given type has a dense encoding
bool hasDenseEncoding(ShapedType type);

/// return true if the elements of the given type are contiguous in memory
/// a type must have a dense encoding to be contiguous and if it is a
/// memref it must also have an identity layout
bool isDenseInMemory(ShapedType type);

/// Like isDenseInMemory, but a memref may have a non-identity layout if it is
/// still packed row-major (a static offset is allowed; inner-dim gaps are not).
/// cDMA copies a packed byte range from getMemRefTypeOffsetBytes, so offset-only
/// subviews are safe while gapped layouts would be silently packed.
bool isContiguousInMemory(ShapedType type);

/// Returns the backing memory strides in elements.
SmallVector<int64_t> getEncodedStridesElements(ShapedType type);

/// Returns the backing storage size in elements for a static shape,
/// including trailing padding.
/// For a strided memref without explicit encoded strides, estimates the size
/// using the view's outermost stride, extent, and offset.
int64_t getEncodedTotalSizeElements(ShapedType type);

/// Returns the data span in elements for a static shape. Includes gaps
/// between elements and excludes trailing padding.
int64_t getEncodedDataSizeElements(ShapedType type);

/// Returns the encoded strides scaled by the byte-rounded size of an element.
/// For packed sub-byte data, use getEncodedStridesElements().
SmallVector<int64_t> getEncodedStridesBytes(ShapedType type);

/// Returns the backing storage size in bytes, including trailing padding.
/// Uses the Torq packing rules in getStorageSizeBytes().
int64_t getEncodedTotalSizeBytes(ShapedType type);

/// Returns the data span in bytes, excluding trailing padding.
/// Uses the Torq packing rules in getStorageSizeBytes().
int64_t getEncodedDataSizeBytes(ShapedType type);

/// return true if the given type matches the given encoding requirements
bool checkTypeMatchesEncodingRequirements(
    ShapedType type, torq_hl::TensorEncodingRequirementsAttr requirements
);

/// return true if the given type matches the given encoding requirements
bool checkTypeMatchesEncodingRequirements(ShapedType type, EncodingRequirements requirements);

/// return true if the given value matches the given encoding requirements. Unlike the type check
/// this also looks at how the value was produced: a tensor.extract_slice keeps the encoding of its
/// source but not its layout, so it fails a dense-inner-dims requirement when it cuts inside the
/// dense block
bool checkValueMatchesEncodingRequirements(
    Value value, torq_hl::TensorEncodingRequirementsAttr requirements
);
bool checkValueMatchesEncodingRequirements(Value value, EncodingRequirements requirements);

/// return true if the slice keeps the innermost `denseInnerDims` dims of the full tensor (the
/// source of an extract, the destination of an insert) dense: a cut of the outermost dim of the
/// block only shortens the block, a cut of any dim inside it leaves the block rows apart in memory
bool sliceKeepsInnerDimsDense(
    OffsetSizeAndStrideOpInterface sliceOp, ArrayRef<int64_t> fullShape, int64_t denseInnerDims
);

/// return the default encoding attribute
torq_hl::TensorEncodingAttr getDefaultEncoding(ShapedType type);

/// Returns the Torq encoding from a ranked tensor or a memref's memory space.
/// Returns the default XRAM encoding when no Torq encoding is present.
torq_hl::TensorEncodingAttr getEncoding(ShapedType type);

/// clone encoding attributes but select the desired memory space
torq_hl::TensorEncodingAttr
cloneEncodingWithNewMemorySpace(torq_hl::TensorEncodingAttr enc, torq_hl::MemorySpace memorySpace);

/// return an encoding with the required alignment for the given tensor type
torq_hl::TensorEncodingAttr
createAlignedEncoding(ShapedType shapedType, const EncodingRequirements &requirements);

/// return a dense encoding (natural strides) with the given memory space and padding
torq_hl::TensorEncodingAttr
createDenseEncoding(ShapedType type, torq_hl::MemorySpace memorySpace, int64_t padding = 0);

/// Returns a memref type with the same shape, element type, and MLIR layout.
/// Sets the memory space attribute to encodingAttr, or to the default Torq
/// encoding if encodingAttr is null.
MemRefType
createMemRefTypeWithEncoding(MemRefType baseType, torq_hl::TensorEncodingAttr encodingAttr);

/// Changes the memory space in the Torq encoding. Preserves the memref layout
/// and the other fields of its effective encoding.
MemRefType createMemRefTypeWithMemorySpace(MemRefType baseType, torq_hl::MemorySpace memorySpace);

/// returns a new RankedTensorType with the same shape and element type of the original type but
/// with the new encoding
RankedTensorType createRankedTensorTypeWithEncoding(
    RankedTensorType baseType, torq_hl::TensorEncodingAttr encodingAttr
);

/// Converts the value to the requested encoding, or returns it unchanged
/// if its effective encoding already matches. If encodingAttr is null,
/// requirements must be present and determine the target encoding.
/// Transfers between XRAM and CSS memory pass through LRAM. The result is
/// stored in a new empty tensor.
Value convertTensorToEncoding(
    OpBuilder &builder, TypedValue<RankedTensorType> value,
    torq_hl::TensorEncodingAttr encodingAttr,
    const std::optional<EncodingRequirements> requirements = std::nullopt
);

/// Converts the value to targetType, which must have the same shape and
/// element type. Returns the input unchanged if its type already matches.
/// Transfers between XRAM and CSS memory pass through LRAM. The result is
/// stored in a new empty tensor.
Value convertTensorToType(
    OpBuilder &builder, TypedValue<RankedTensorType> value, RankedTensorType targetType
);

} // namespace mlir::syna
