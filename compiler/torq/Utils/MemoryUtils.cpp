#include "MemoryUtils.h"
#include "torq/Dialect/TorqHL/TorqHLAttrs.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/TorqUtils.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/DenseMap.h"

namespace mlir::syna {

int64_t getElementSizeBytes(ShapedType shapedType) {
    return getScalarSizeBytes(shapedType.getElementType());
}

int64_t getScalarSizeBytes(Type type) { return torq::div_ceil(type.getIntOrFloatBitWidth(), 8); }

// Convert an element offset into a packed backing buffer to a byte offset.
//
// Sub-byte types (e.g. i4) pack multiple values per byte, so the byte offset is
// element_offset * bitwidth / 8, NOT element_offset * ceil(bitwidth/8). Using the
// byte-rounded element size (getElementSizeBytes) over-counts for sub-byte types
// (i4 rounds 4 bits up to 1 byte), which advances a tiled DMA to the wrong tile.
// Byte-aligned sub-byte tiling guarantees the product is a whole number of bytes.
static int64_t elementOffsetToBytes(int64_t elementOffset, Type elementType) {
    // TODO: Remove this constant treatment of i1 as 1 byte as soon as Torq backend
    // switches to properly materializing i1 tensors from 1 byte to 1 bit.
    int64_t bitWidth = elementType.getIntOrFloatBitWidth();
    if (bitWidth == 1) {
        bitWidth = 8; // Treat i1 as 1 byte for now
    }

    int64_t offsetBits = elementOffset * bitWidth;
    assert(offsetBits % 8 == 0 && "sub-byte element offset is not byte-aligned");
    return torq::div_ceil(offsetBits, 8);
}

bool memRefHasDynamicOffset(MemRefType memRefType) {
    if (auto stridesAttr = mlir::dyn_cast_if_present<StridedLayoutAttr>(memRefType.getLayout())) {
        return stridesAttr.getOffset() == ShapedType::kDynamic;
    }
    return false;
}

bool isContiguousRowMajor(MemRefType t) {
    if (!t.hasStaticShape())
        return false;
    if (llvm::is_contained(t.getShape(), 0))
        return true;
    SmallVector<int64_t> strides;
    int64_t offset;
    if (failed(t.getStridesAndOffset(strides, offset)))
        return false;
    return hasContiguousRowMajorStrides(t.getShape(), strides);
}

bool hasContiguousRowMajorStrides(ArrayRef<int64_t> shape, ArrayRef<int64_t> strides) {
    int64_t expected = 1;
    for (int d = (int)shape.size() - 1; d >= 0; --d) {
        if (shape[d] == 1)
            continue;
        if (strides[d] != expected)
            return false;
        expected *= shape[d];
    }
    return true;
}

int64_t getMemRefTypeOffsetBytes(MemRefType memRefType) {
    if (auto stridesAttr = mlir::dyn_cast_if_present<StridedLayoutAttr>(memRefType.getLayout())) {

        auto offset = stridesAttr.getOffset();

        if (offset == ShapedType::kDynamic) {
            llvm::report_fatal_error("Unsupported dynamic offsets");
        }

        if (offset != 0 && !hasDenseEncoding(memRefType)) {

            // we need to figure out where in memory the offset is pointing to

            auto encoding = getEncoding(memRefType);

            assert(
                memRefType.getRank() == encoding.getCounts().size() &&
                "rank changing subviews not supported"
            );

            // compute the natural strides of the original alloc using the counts on the encoding
            SmallVector<int64_t> naturalStrides(memRefType.getRank());
            naturalStrides[memRefType.getRank() - 1] = 1;
            for (int i = memRefType.getRank() - 2; i >= 0; i--) {
                naturalStrides[i] = naturalStrides[i + 1] * encoding.getCounts()[i + 1];
            }

            // find the coordinates in the backing buffer that the offset is pointing to
            SmallVector<int64_t> coords;
            coords.push_back(offset / naturalStrides[0]);

            for (int i = 1; i < memRefType.getRank(); i++) {
                coords.push_back((offset % naturalStrides[i - 1]) / naturalStrides[i]);
            }

            // compute the offset in the backing buffer memory using the strides of the encoding
            int realOffset = 0;
            for (int i = 0; i < memRefType.getRank(); i++) {
                realOffset += coords[i] * encoding.getStrides()[i];
            }

            return elementOffsetToBytes(realOffset, memRefType.getElementType());
        }

        return elementOffsetToBytes(offset, memRefType.getElementType());
    }

    return 0;
}

static const std::string LRAM_ADDRESS_ATTR_NAME = "lram_address";
static const std::string DTCM_ADDRESS_ATTR_NAME = "dtcm_address";
static const std::string ITCM_ADDRESS_ATTR_NAME = "itcm_address";
static const std::string XRAM_ADDRESS_ATTR_NAME = "xram_address";

static void setOperationAddress(Operation *op, const std::string attrName, int64_t address) {
    OpBuilder builder(op->getContext());
    return op->setAttr(attrName, builder.getI64IntegerAttr(address));
}

static std::optional<int64_t> getOperationAddress(Operation *op, const std::string attrName) {

    if (!op) {
        // return no address if this is a function argument
        return std::nullopt;
    }

    if (auto waitOp = dyn_cast<torq_hl::WaitProgramOp>(op)) {

        auto maybeAddress = waitOp.getResultAddresses();
        if (!maybeAddress) {
            return std::nullopt;
        }

        // return the address of the result
        return maybeAddress.value()[cast<OpResult>(op->getResult(0)).getResultNumber()];
    }
    else if (op->hasAttrOfType<IntegerAttr>(attrName)) {
        return op->getAttrOfType<IntegerAttr>(attrName).getInt();
    }

    return std::nullopt;
}

static std::optional<int64_t> getValueAddress(Value value, const std::string attrName) {

    if (!value.getDefiningOp()) {
        return std::nullopt;
    }

    if (auto waitOp = value.getDefiningOp<torq_hl::WaitProgramOp>()) {

        auto maybeAddress = waitOp.getResultAddresses();
        if (!maybeAddress) {
            return std::nullopt;
        }

        return maybeAddress.value()[cast<OpResult>(value).getResultNumber()];
    }

    return getOperationAddress(value.getDefiningOp(), attrName);
}

void setLramAddress(Operation *op, int64_t address) {
    setOperationAddress(op, LRAM_ADDRESS_ATTR_NAME, address);
}

std::optional<int64_t> getLramAddress(Operation *op) {

    // TODO: remove this after confirming that we never accidentally use this method
    assert(
        !isa<torq_hl::CreateInvocationOp>(op) &&
        "getLramAddress should not be called on CreateInvocationOps"
    );
    assert(
        !isa<torq_hl::DescriptorOp>(op) && "getLramAddress should not be called on DescriptorOps"
    );
    assert(
        !isa<torq_hl::WaitProgramOp>(op) && "getLramAddress should not be called on WaitProgramOps"
    );

    return getOperationAddress(op, LRAM_ADDRESS_ATTR_NAME);
}

std::optional<int64_t> getLramAddress(Value value) {

    if (auto createInvocationOp = value.getDefiningOp<torq_hl::CreateInvocationOp>()) {

        // invocation have a lram address only if they are running on a slice
        if (createInvocationOp.getProgram().getType().getExecutor() != torq_hl::Executor::Slice) {
            return std::nullopt;
        }

        if (value != createInvocationOp.getCodeSection() ||
            !createInvocationOp.getExecutorCodeAddress()) {
            return std::nullopt;
        }

        return *createInvocationOp.getExecutorCodeAddress();
    }
    else if (auto descriptorOp = value.getDefiningOp<torq_hl::DescriptorOp>()) {

        if (value != descriptorOp.getCodeSection()) {
            return std::nullopt;
        }

        return descriptorOp.getExecutorCodeAddress();
    }

    return getValueAddress(value, LRAM_ADDRESS_ATTR_NAME);
}

void setXramAddress(Operation *op, int64_t address) {
    return setOperationAddress(op, XRAM_ADDRESS_ATTR_NAME, address);
}

std::optional<int64_t> getXramAddress(Value value) {

    if (auto createInvocationOp = value.getDefiningOp<torq_hl::CreateInvocationOp>()) {
        if (value != createInvocationOp.getCodeSection() ||
            !createInvocationOp.getXramCodeAddress()) {
            return std::nullopt;
        }

        return *createInvocationOp.getXramCodeAddress();
    }
    else if (auto descriptorOp = value.getDefiningOp<torq_hl::DescriptorOp>()) {

        if (value != descriptorOp.getCodeSection()) {
            return std::nullopt;
        }

        return descriptorOp.getXramCodeAddress();
    }

    return getValueAddress(value, XRAM_ADDRESS_ATTR_NAME);
}

std::optional<int64_t> getXramAddress(Operation *op) {
    return getOperationAddress(op, XRAM_ADDRESS_ATTR_NAME);
}

void setItcmAddress(Operation *op, int64_t address) {
    setOperationAddress(op, ITCM_ADDRESS_ATTR_NAME, address);
}

std::optional<int64_t> getItcmAddress(Operation *op) {
    return getOperationAddress(op, ITCM_ADDRESS_ATTR_NAME);
}

std::optional<int64_t> getItcmAddress(Value value) {
    return getValueAddress(value, ITCM_ADDRESS_ATTR_NAME);
}

void setDtcmAddress(Operation *op, int64_t address) {
    setOperationAddress(op, DTCM_ADDRESS_ATTR_NAME, address);
}

std::optional<int64_t> getDtcmAddress(Operation *op) {
    return getOperationAddress(op, DTCM_ADDRESS_ATTR_NAME);
}

std::optional<int64_t> getDtcmAddress(Value value) {
    return getValueAddress(value, DTCM_ADDRESS_ATTR_NAME);
}

int64_t reserveXramArea(Operation *funcOp, int64_t size) {

    auto attrName = "torq-next-free-xram-address";

    // get the next free address in XRAM
    auto nextFreeXramAddressAttr = cast_if_present<IntegerAttr>(funcOp->getAttr(attrName));

    auto startAddress =
        nextFreeXramAddressAttr ? nextFreeXramAddressAttr.getValue().getZExtValue() : 0;

    // reserve the area
    funcOp->setAttr(
        attrName, IntegerAttr::get(IntegerType::get(funcOp->getContext(), 64), startAddress + size)
    );

    return startAddress;
}

LogicalResult setAddress(Operation *op, int64_t address) {

    if (!isa<memref::AllocOp>(op) && !isDerivedMemRefOperation(op)) {
        op->emitError("cannot have an address");
        return failure();
    }

    if (auto memrefType = dyn_cast<MemRefType>(op->getResult(0).getType())) {
        auto memSpace = getEncodingMemorySpace(memrefType);
        switch (memSpace) {
        case torq_hl::MemorySpace::Lram:
            setLramAddress(op, address);
            break;
        case torq_hl::MemorySpace::Dtcm:
            setDtcmAddress(op, address);
            break;
        case torq_hl::MemorySpace::Itcm:
            setItcmAddress(op, address);
            break;
        case torq_hl::MemorySpace::Xram:
            setXramAddress(op, address);
            break;
        default:
            return failure();
        }
    }

    return success();
}

LogicalResult setAddress(Value value, int64_t address) {

    if (isa<memref::AllocOp>(value.getDefiningOp())) {
        return setAddress(value.getDefiningOp(), address);
    }

    return failure();
}

bool isDerivedMemRefOperation(Operation *op) {
    auto viewOp = dyn_cast<ViewLikeOpInterface>(op);
    return viewOp && isa<MemRefType>(viewOp.getViewSource().getType()) &&
           isa<MemRefType>(viewOp.getViewDest().getType());
}

OpOperand &getDerivedMemRefBase(Operation *op) {

    if (!isDerivedMemRefOperation(op)) {
        llvm::report_fatal_error("not a derived memref operation");
    }

    Value source = cast<ViewLikeOpInterface>(op).getViewSource();
    for (OpOperand &operand : op->getOpOperands()) {
        if (operand.get() == source) {
            return operand;
        }
    }

    llvm_unreachable("view source is not an operand of the view operation");
}

Value getViewBase(Value value) {
    while (auto viewOp = value.getDefiningOp<ViewLikeOpInterface>()) {
        // a view op may produce results other than the view itself, which are not
        // aliases of the source (e.g. memref.extract_strided_metadata sizes)
        if (value != viewOp.getViewDest()) {
            break;
        }
        value = viewOp.getViewSource();
    }
    return value;
}

OpOperand *getFullViewSource(Operation *op) {
    if (auto collapseOp = dyn_cast_or_null<tensor::CollapseShapeOp>(op))
        return &collapseOp.getSrcMutable();
    if (auto expandOp = dyn_cast_or_null<tensor::ExpandShapeOp>(op))
        return &expandOp.getSrcMutable();
    if (auto reshapeOp = dyn_cast_or_null<tensor::ReshapeOp>(op))
        return &reshapeOp.getSourceMutable();
    if (auto bitcastOp = dyn_cast_or_null<torq_hl::BitcastOp>(op))
        return &bitcastOp.getSourceMutable();
    return nullptr;
}

int getAlignmentByType(int bytes, mlir::Type type) {
    return bytes / std::ceil(1.0 * type.getIntOrFloatBitWidth() / 8);
}

void copyAddressAttributes(Operation *srcOp, Operation *dstOp) {
    if (srcOp->getAttr(LRAM_ADDRESS_ATTR_NAME)) {
        dstOp->setAttr(LRAM_ADDRESS_ATTR_NAME, srcOp->getAttr(LRAM_ADDRESS_ATTR_NAME));
    }
    if (srcOp->getAttr(DTCM_ADDRESS_ATTR_NAME)) {
        dstOp->setAttr(DTCM_ADDRESS_ATTR_NAME, srcOp->getAttr(DTCM_ADDRESS_ATTR_NAME));
    }
    if (srcOp->getAttr(ITCM_ADDRESS_ATTR_NAME)) {
        dstOp->setAttr(ITCM_ADDRESS_ATTR_NAME, srcOp->getAttr(ITCM_ADDRESS_ATTR_NAME));
    }
    if (srcOp->getAttr(XRAM_ADDRESS_ATTR_NAME)) {
        dstOp->setAttr(XRAM_ADDRESS_ATTR_NAME, srcOp->getAttr(XRAM_ADDRESS_ATTR_NAME));
    }
}

SmallVector<torq_hl::AsyncAccess>
getBufferAccesses(Operation *op, std::optional<torq_hl::MemorySpace> memorySpace) {
    auto inMemorySpace = [](Value buffer, std::optional<torq_hl::MemorySpace> memorySpace) {
        auto space = getEncodingMemorySpace(cast<MemRefType>(buffer.getType()));
        return space == memorySpace.value_or(space);
    };
    SmallVector<torq_hl::AsyncAccess> accesses;

    if (auto asyncAccessOp = dyn_cast<torq_hl::AsyncAccessOpInterface>(op)) {
        asyncAccessOp.getAsyncAccesses(accesses);
        llvm::erase_if(accesses, [&](const torq_hl::AsyncAccess &access) {
            return !inMemorySpace(access.buffer, memorySpace);
        });
        return accesses;
    }

    if (auto memEffectsOp = dyn_cast<MemoryEffectOpInterface>(op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        memEffectsOp.getEffects(effects);

        // a write effect not attached to a value could touch anything: fall back
        // to the conservative path below
        bool hasUnattributedWrite = llvm::any_of(effects, [](const auto &effect) {
            return isa<MemoryEffects::Write>(effect.getEffect()) && !effect.getValue();
        });

        if (!hasUnattributedWrite) {
            SetVector<Value> accessedValues;
            for (auto &effect : effects) {
                Value value = effect.getValue();
                if (value && isa<MemRefType>(value.getType()) &&
                    inMemorySpace(value, memorySpace)) {
                    accessedValues.insert(value);
                }
            }
            for (auto value : accessedValues) {
                auto access = torq_hl::getValueAccessFromEffects(effects, value);
                if (access != torq_hl::ArgAccessBitfield::None) {
                    accesses.push_back({access, cast<TypedValue<MemRefType>>(value)});
                }
            }
            return accesses;
        }
    }

    // no usable effect information: assume the op may read and write any operand
    for (auto operand : op->getOperands()) {
        if (isa<MemRefType>(operand.getType()) && inMemorySpace(operand, memorySpace)) {
            accesses.push_back(
                {torq_hl::ArgAccessBitfield::Read | torq_hl::ArgAccessBitfield::Write,
                 cast<TypedValue<MemRefType>>(operand)}
            );
        }
    }
    return accesses;
}

SmallVector<torq_hl::AsyncAccess>
getRootAccesses(Operation *op, std::optional<torq_hl::MemorySpace> memorySpace) {
    SmallVector<torq_hl::AsyncAccess> rootAccesses;
    llvm::SmallDenseMap<Value, unsigned> indexOfRoot;
    for (auto &access : getBufferAccesses(op, memorySpace)) {
        // every view op that yields a memref takes a memref source, so the root is a memref
        auto root = cast<TypedValue<MemRefType>>(getViewBase(access.buffer));
        auto rootAccess = access.access;
        if (access.buffer != root) {
            rootAccess = rootAccess | torq_hl::ArgAccessBitfield::Read;
        }
        auto [it, inserted] = indexOfRoot.try_emplace(root, rootAccesses.size());
        if (inserted) {
            rootAccesses.push_back({rootAccess, root});
        }
        else {
            auto &known = rootAccesses[it->second].access;
            known = known | rootAccess;
        }
    }
    return rootAccesses;
}

int64_t getSliceProgramCodeSize(Operation *op) {
    // FIXME: here we should defer computing the size until we compile the Program
    // The size should be enough to store a CFG/SYN task and the required NDLs

    // torq_hl.derive_quant_params expands to ~10 slice_tasks in one body (one of which
    // carries the 256-entry reciprocal mantissa LUT), so it needs a larger code section
    // than the default single-task budget.
    return isa<torq_hl::DeriveQuantParamsOp>(op) ? 0xA00 * 4 : 0xA00 * 2;
}

} // namespace mlir::syna
