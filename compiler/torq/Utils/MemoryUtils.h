#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "torq/Dialect/TorqHL/TorqHLAttrs.h"
#include "torq/Dialect/TorqHL/TorqHLDialect.h"

#include <optional>

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::syna {

// Return the size in bytes required to store an element of the given type
int64_t getElementSizeBytes(ShapedType shapedType);

// Return the size in bytes required to store a scalar of the given type
int64_t getScalarSizeBytes(Type type);

void setLramAddress(Operation *op, int64_t address);
std::optional<int64_t> getLramAddress(Value value);
std::optional<int64_t> getLramAddress(Operation *op);

void setXramAddress(Operation *op, int64_t address);
std::optional<int64_t> getXramAddress(Value value);
std::optional<int64_t> getXramAddress(Operation *op);

void setItcmAddress(Operation *op, int64_t address);
std::optional<int64_t> getItcmAddress(Value value);
std::optional<int64_t> getItcmAddress(Operation *op);

void setDtcmAddress(Operation *op, int64_t address);
std::optional<int64_t> getDtcmAddress(Value value);
std::optional<int64_t> getDtcmAddress(Operation *op);

// Reserve an XRAM area of the given size, return the address of the reserved area
// The returned address is guaranteed not to overlap with any other reserved area
// in the same
int64_t reserveXramArea(Operation *funcOp, int64_t size);

// Set the address of the value produced by the operation (works only with single result operations)
// )
LogicalResult setAddress(Operation *op, int64_t address);

// Set the address of the value by setting the corresponding attribute on the operation generating
// the value
LogicalResult setAddress(Value value, int64_t address);

// Returns true if the operation is creating an alias of another existing memref
bool isDerivedMemRefOperation(Operation *op);

// Returns the operand of op from for which the operations is creating an alias
OpOperand &getDerivedMemRefBase(Operation *op);

// Given a memref value, return the "base" value by skipping over all
// ViewLikeOpInterface ops (if any) in the reverse use-def chain.
Value getViewBase(Value value);

// The tensor operand whose whole buffer the result of `op` is a view of: the source of a
// tensor.collapse_shape, tensor.expand_shape, tensor.reshape or torq_hl.bitcast. Null for any
// other op, for a null op, and for a tensor.extract_slice, whose result views a part of its source.
OpOperand *getFullViewSource(Operation *op);

// The buffer accesses `op` may perform in `memorySpace` (every space when nullopt),
// normalized to AsyncAccess.
SmallVector<torq_hl::AsyncAccess>
getBufferAccesses(Operation *op, std::optional<torq_hl::MemorySpace> memorySpace);

// How `op` accesses each root allocation in `memorySpace` (every space when nullopt), over
// all of its accesses that resolve to it. An access through a view leaves the rest of the
// root intact, so it counts as a read of the root as well; a root accessed as plain Write
// is overwritten whole.
SmallVector<torq_hl::AsyncAccess>
getRootAccesses(Operation *op, std::optional<torq_hl::MemorySpace> memorySpace);

// Returns the alignment possible with the bytes based on the type
int getAlignmentByType(int bytes, mlir::Type type);

// Returns the offset in bytes of the first element of the given memref type
int64_t getMemRefTypeOffsetBytes(MemRefType memRefType);

// Returns true if the memref's strided layout has a data-dependent (dynamic)
// offset, i.e. one that is only known at runtime. Torq address resolution
// requires a compile-time-constant offset, so callers must reject these.
bool memRefHasDynamicOffset(MemRefType memRefType);

/// Checks concrete row-major strides for a static shape, ignoring size-one axes.
bool hasContiguousRowMajorStrides(ArrayRef<int64_t> shape, ArrayRef<int64_t> strides);

// True if the memref has a static shape and contiguous row-major layout.
// A non-zero offset and arbitrary strides on size-one dimensions are allowed.
bool isContiguousRowMajor(MemRefType memRefType);

// Copy address attributes from an operation to another
void copyAddressAttributes(Operation *srcOp, Operation *dstOp);

} // namespace mlir::syna
