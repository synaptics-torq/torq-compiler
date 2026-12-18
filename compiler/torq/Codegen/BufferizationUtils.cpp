#include "torq/Codegen/BufferizationUtils.h"
#include "torq/Dialect/TorqHL/TorqHLDialect.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/ConversionUtils.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/MemoryUtils.h"
#include "torq/Utils/StorageUtils.h"
#include "torq/Utils/TorqHw.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"

#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "iree-torq-bufferization-utils"

namespace mlir::syna::torq {

static FailureOr<int64_t> computeByteStride(int64_t elementStride, int64_t elementBitWidth) {
    int64_t strideBits = elementStride * getStorageBitWidth(elementBitWidth);
    // Load/store stride attributes are byte-based, so packed sub-byte strides
    // must still land on a byte boundary.
    if (strideBits % 8 != 0) {
        return failure();
    }
    return strideBits / 8;
}

LogicalResult computeStrides(
    MemRefType fromType, MemRefType toType, SmallVector<int64_t> &fromStridesBytes,
    SmallVector<int64_t> &toStridesBytes, SmallVector<int64_t> &shape,
    int64_t &contiguousElementSizeBytes
) {

    if (fromType.getRank() != toType.getRank()) {
        return failure();
    }

    if (fromType.getElementType() != toType.getElementType()) {
        return failure();
    }

    int64_t elementBitWidth = fromType.getElementType().getIntOrFloatBitWidth();

    if (fromType.getRank() == 0) {
        contiguousElementSizeBytes = getStorageSizeBytes(1, elementBitWidth);
        return success();
    }

    auto fromStrides = getEncodedStridesElements(fromType);
    auto toStrides = getEncodedStridesElements(toType);
    auto fromShape = fromType.getShape();

    int64_t accShape = 1;
    int64_t accFromStride = 1;
    int64_t accToStride = 1;
    SmallVector<int64_t> fromStridesElements, toStridesElements;

    for (int i = fromType.getRank() - 1; i >= 0; --i) {
        if (fromStrides[i] != accShape * accFromStride || toStrides[i] != accShape * accToStride) {
            shape.push_back(accShape);
            fromStridesElements.push_back(accFromStride);
            toStridesElements.push_back(accToStride);
            accShape = fromShape[i];
            accFromStride = fromStrides[i];
            accToStride = toStrides[i];
            continue;
        }
        accShape *= fromShape[i];
    }
    shape.push_back(accShape);
    fromStridesElements.push_back(accFromStride);
    toStridesElements.push_back(accToStride);
    shape = SmallVector<int64_t>(shape.rbegin(), shape.rend());

    fromStridesBytes.clear();
    toStridesBytes.clear();
    for (int64_t i = static_cast<int64_t>(fromStridesElements.size()) - 1; i > 0; --i) {
        FailureOr<int64_t> fromStrideBytes =
            computeByteStride(fromStridesElements[i], elementBitWidth);
        FailureOr<int64_t> toStrideBytes = computeByteStride(toStridesElements[i], elementBitWidth);
        if (failed(fromStrideBytes) || failed(toStrideBytes)) {
            return failure();
        }
        fromStridesBytes.push_back(*fromStrideBytes);
        toStridesBytes.push_back(*toStrideBytes);
    }

    int64_t contiguousSizeElements = shape.pop_back_val();
    contiguousElementSizeBytes = getStorageSizeBytes(contiguousSizeElements, elementBitWidth);

    return success();
}

static LogicalResult createStoreOp(OpBuilder &builder, Location loc, Value from, Value to) {

    auto fromType = mlir::cast<MemRefType>(from.getType());
    auto toType = mlir::cast<MemRefType>(to.getType());

    // the store reads its source as one run of bytes from its start address: a view whose elements
    // are contiguous (e.g. the leading rows of a tensor) is stored as is, any other source that is
    // not dense is first converted to a contiguous buffer
    if (!isDenseInMemory(fromType)) {
        auto fromContiguousEncoding = createDenseEncoding(fromType, torq_hl::MemorySpace::Lram);
        auto contiguousFromType = MemRefType::get(
            fromType.getShape(), fromType.getElementType(), nullptr, fromContiguousEncoding
        );

        if (!isContiguousInMemory(fromType)) {
            // create a new empty alloc with contiguous layout
            auto contiguousFrom =
                memref::AllocOp::create(builder, loc, contiguousFromType, ValueRange{});

            // convert the non-contiguous input data into the contiguous buffer
            torq_hl::ConvertOp::create(
                builder, loc, TypeRange{}, contiguousFrom, from,
                /*requirements=*/nullptr, /*encoding=*/fromContiguousEncoding
            );

            from = contiguousFrom;
        }

        // the strides of the copy are those of a dense source
        fromType = contiguousFromType;
    }

    // compute the strides required to perform the copy
    SmallVector<int64_t> fromStridesBytes, toStridesBytes, shape;
    int64_t contiguousElementsSizeBytes;

    if (failed(computeStrides(
            fromType, toType, fromStridesBytes, toStridesBytes, shape, contiguousElementsSizeBytes
        ))) {
        return failure();
    }

    // if the output has too many strides we need to first copy the data to a
    // contiguous buffer and then do an host copy into the destination
    if (toStridesBytes.size() > 4) {

        // create a new empty alloc with contiguous layout
        auto toContiguousEncoding = createDenseEncoding(toType, torq_hl::MemorySpace::Xram);
        auto contiguousToType = MemRefType::get(
            fromType.getShape(), fromType.getElementType(), nullptr, toContiguousEncoding
        );
        auto contiguousTo = memref::AllocOp::create(builder, loc, contiguousToType, ValueRange{});

        // store the data to the contiguous buffer
        if (failed(createStoreOp(builder, loc, from, contiguousTo))) {
            return failure();
        }

        // do an host copy of the contiguous buffer into the destination
        if (failed(createHostCopyOp(builder, loc, contiguousTo, to))) {
            return failure();
        }

        return success();
    }
    else {
        // store the contiguous buffer into the destination
        torq_hl::StoreOp::create(
            builder, loc, to, from,
            /*outputStridesBytes=*/builder.getDenseI64ArrayAttr(toStridesBytes),
            /*shape=*/builder.getDenseI64ArrayAttr(shape),
            /*elementSizeBytes=*/builder.getI64IntegerAttr(contiguousElementsSizeBytes),
            /*unsafe=*/builder.getBoolAttr(false)
        );
    }

    return success();
}

LogicalResult createLoadOp(OpBuilder &builder, Location loc, Value from, Value to) {

    auto fromType = mlir::cast<MemRefType>(from.getType());
    auto toType = mlir::cast<MemRefType>(to.getType());

    auto contiguousTo = to;
    auto contiguousToType = toType;

    // if the destination is not dense we need to first load into a non-contiguous buffer
    if (!isDenseInMemory(toType)) {

        // create a new empty alloc with contiguous layout
        auto toContiguousEncoding = createDenseEncoding(toType, torq_hl::MemorySpace::Lram);

        contiguousToType = MemRefType::get(
            fromType.getShape(), fromType.getElementType(), nullptr, toContiguousEncoding
        );

        contiguousTo = memref::AllocOp::create(builder, loc, contiguousToType, ValueRange{});
    }

    // compute the strides required to perform the load
    SmallVector<int64_t> fromStridesBytes, toStridesBytes, shape;
    int64_t contiguousElementsSizeBytes;

    if (failed(computeStrides(
            fromType, contiguousToType, fromStridesBytes, toStridesBytes, shape,
            contiguousElementsSizeBytes
        ))) {
        return failure();
    }

    // if the source has too many strides we need to first remove them with an host copy
    if (fromStridesBytes.size() > 4) {

        // create a new empty alloc with contiguous layout
        auto fromContiguousEncoding = createDenseEncoding(fromType, torq_hl::MemorySpace::Xram);

        auto contiguousFromType = MemRefType::get(
            fromType.getShape(), fromType.getElementType(), nullptr, fromContiguousEncoding
        );
        auto contiguousFrom =
            memref::AllocOp::create(builder, loc, contiguousFromType, ValueRange{});

        // do an host copy of source data into the contiguous XRAM buffer
        if (failed(createHostCopyOp(builder, loc, contiguousFrom, from))) {
            return failure();
        }

        // load the data from the contiguous buffer in XRAM into the contiguous destination LRAM
        if (failed(createLoadOp(builder, loc, contiguousFrom, contiguousTo))) {
            return failure();
        }
    }
    else {

        // perform the copy
        torq_hl::LoadOp::create(
            builder, loc, contiguousTo, from,
            /*inputStridesBytes=*/builder.getDenseI64ArrayAttr(fromStridesBytes),
            /*shape=*/builder.getDenseI64ArrayAttr(shape),
            /*elementSizeBytes=*/builder.getI64IntegerAttr(contiguousElementsSizeBytes),
            /*unsafe=*/builder.getBoolAttr(false)
        );
    }

    // convert the contiguous input data into the non-contiguous buffer if necessary
    if (contiguousTo != to) {

        torq_hl::ConvertOp::create(
            builder, loc, TypeRange{}, to, contiguousTo,
            /*requirements=*/nullptr, /* encoding=*/getEncoding(toType)
        );
    }

    return success();
}

LogicalResult createHostCopyOp(OpBuilder &builder, Location loc, Value from, Value to) {

    auto fromType = cast<MemRefType>(from.getType());
    auto toType = cast<MemRefType>(to.getType());

    SmallVector<int64_t> fromStridesBytes, toStridesBytes, shape;
    int64_t contiguousElementsSizeBytes;

    if (failed(computeStrides(
            fromType, toType, fromStridesBytes, toStridesBytes, shape, contiguousElementsSizeBytes
        ))) {
        return failure();
    }

    torq_hl::HostCopyOp::create(
        builder, loc, to, from,
        /*inputStridesBytes=*/fromStridesBytes,
        /*outputStridesBytes=*/toStridesBytes,
        /*shape=*/shape,
        /*elementSizeBytes=*/contiguousElementsSizeBytes
    );

    return success();
}

LogicalResult createLramToLramCopy(OpBuilder &builder, Location loc, Value from, Value to) {
    torq_hl::ConvertOp::create(
        builder, loc, TypeRange{}, to, from,
        /* requirements = */ nullptr, /* encoding= */ getEncoding(cast<ShapedType>(to.getType()))
    );
    return success();
}

LogicalResult createTorqCopy(OpBuilder &builder, Location loc, Value from, Value to) {

    auto fromType = mlir::cast<MemRefType>(from.getType());
    auto toType = mlir::cast<MemRefType>(to.getType());

    // A torq copy moves same-typed buffers; a cross-element-type copy would
    // mean a view (e.g. a bufferized torq_hl.bitcast) was materialized as a
    // copy, which the bufferization analysis should have avoided. Fail loudly
    // instead of emitting a convert that cannot re-type its data.
    if (fromType.getElementType() != toType.getElementType())
        return emitError(loc, "cross-element-type copy not supported: ")
               << fromType << " to " << toType;

    bool fromLram = getEncodingMemorySpace(fromType) == torq_hl::MemorySpace::Lram;
    bool toLram = getEncodingMemorySpace(toType) == torq_hl::MemorySpace::Lram;
    bool fromXram = getEncodingMemorySpace(fromType) == torq_hl::MemorySpace::Xram;
    bool toXram = getEncodingMemorySpace(toType) == torq_hl::MemorySpace::Xram;

    if (fromLram && toXram) {
        return createStoreOp(builder, loc, from, to);
    }
    else if (fromXram && toLram) {
        return createLoadOp(builder, loc, from, to);
    }
    else if (fromXram && toXram) {
        // FIXME: we may want to lower this to a NPU based copy later but we will
        // need to tile it correctly to fit every chunk in LRAM
        return createHostCopyOp(builder, loc, from, to);
    }
    else if (fromLram && toLram) {
        return createLramToLramCopy(builder, loc, from, to);
    }
    else {
        // memref.copy lowers to a cDMA transfer that cannot express strided
        // accesses: a non-contiguous LRAM end must be staged through a dense
        // LRAM buffer, with the strided leg handled by the NSS convert (same
        // trick createLoadOp uses for a non-dense destination). A contiguous
        // LRAM end (e.g. a subview with a nonzero offset) needs no staging: the
        // offset only shifts the transfer's start address.
        if (fromLram && !isContiguousInMemory(fromType)) {
            auto denseType = MemRefType::get(
                fromType.getShape(), fromType.getElementType(), nullptr,
                createDenseEncoding(fromType, torq_hl::MemorySpace::Lram)
            );
            auto denseFrom = memref::AllocOp::create(builder, loc, denseType, ValueRange{});
            if (failed(createLramToLramCopy(builder, loc, from, denseFrom))) {
                return failure();
            }
            return createTorqCopy(builder, loc, denseFrom, to);
        }
        if (toLram && !isContiguousInMemory(toType)) {
            auto denseType = MemRefType::get(
                toType.getShape(), toType.getElementType(), nullptr,
                createDenseEncoding(toType, torq_hl::MemorySpace::Lram)
            );
            auto denseTo = memref::AllocOp::create(builder, loc, denseType, ValueRange{});
            if (failed(createTorqCopy(builder, loc, from, denseTo))) {
                return failure();
            }
            return createLramToLramCopy(builder, loc, denseTo, to);
        }
        memref::CopyOp::create(builder, loc, from, to);
        return success();
    }
}

std::optional<Attribute> getTorqMemSpaceAttr(bufferization::TensorLikeType t) {
    // Preserve the pre-3.12 contract: an engaged optional wrapping the encoding
    // (possibly a null attribute = no memory space constraint); the caller
    // errors out on a disengaged optional.
    if (auto rankedTensorType = dyn_cast<RankedTensorType>(t)) {
        return std::optional<Attribute>(rankedTensorType.getEncoding());
    }
    return std::optional<Attribute>(Attribute());
}

FailureOr<Value> createTorqAllocation(
    OpBuilder &builder, Location loc, MemRefType memRef, ValueRange dynamicSizes, unsigned alignment
) {

    if (!hasDenseEncoding(memRef) && !memRef.getLayout().isIdentity()) {
        llvm::report_fatal_error("Unsupported non-dense encoding");
    }

    return memref::AllocOp::create(builder, loc, memRef, /*size=*/nullptr).getResult();
}

} // namespace mlir::syna::torq
