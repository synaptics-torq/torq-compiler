#pragma once

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"

#include "torq/Dialect/TorqHL/TorqHLAttrs.h"
#include "torq/Dialect/TorqHL/TorqHLDialect.h"

#include <optional>

#include "mlir/Dialect/Func/IR/FuncOps.h"

namespace mlir::syna {

/// Return the size in bytes required to store an element of the given type
int64_t getElementSizeBytes(ShapedType shapedType);

/// Return the size in bytes required to store a scalar of the given type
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

/// Reserves size bytes from the XRAM cursor stored on funcOp and returns
/// the previous cursor. Reservations on the same operation advance that
/// cursor. The caller must provide a nonnegative size and check capacity.
int64_t reserveXramArea(Operation *funcOp, int64_t size);

/// Sets the address for the memory space of result zero of a memref
/// allocation or view. Fails for unsupported operations or memory spaces.
LogicalResult setAddress(Operation *op, int64_t address);

/// Sets the address on the memref.alloc defining value, which must be an
/// operation result. Fails if another operation defines value or its memory
/// space is unsupported.
LogicalResult setAddress(Value value, int64_t address);

/// Returns true if the operation is creating an alias of another existing memref
bool isDerivedMemRefOperation(Operation *op);

/// Returns the operand that supplies the source of a derived memref.
/// The caller must first establish isDerivedMemRefOperation().
OpOperand &getDerivedMemRefBase(Operation *op);

/// Traces a value back through view destinations to their sources. Stops at
/// a value that is not a view destination, including a different result of
/// a view operation.
Value getViewBase(Value value);

/// The tensor operand whose whole buffer the result of `op` is a view of: the source of a
/// tensor.collapse_shape, tensor.expand_shape, tensor.reshape or torq_hl.bitcast. Null for any
/// other op, for a null op, and for a tensor.extract_slice, whose result views a part of its
/// source.
OpOperand *getFullViewSource(Operation *op);

/// The buffer accesses `op` may perform in `memorySpace` (every space when nullopt),
/// normalized to AsyncAccess.
SmallVector<torq_hl::AsyncAccess>
getBufferAccesses(Operation *op, std::optional<torq_hl::MemorySpace> memorySpace);

/// How `op` accesses each root allocation in `memorySpace` (every space when nullopt), over
/// all of its accesses that resolve to it. An access through a view leaves the rest of the
/// root intact, so it counts as a read of the root as well; a root accessed as plain Write
/// is overwritten whole.
SmallVector<torq_hl::AsyncAccess>
getRootAccesses(Operation *op, std::optional<torq_hl::MemorySpace> memorySpace);

/// Returns the alignment possible with the bytes based on the type
int getAlignmentByType(int bytes, mlir::Type type);

/// Returns the offset in bytes of the first element of the given memref type
int64_t getMemRefTypeOffsetBytes(MemRefType memRefType);

/// Returns true if the memref's strided layout has a data-dependent (dynamic)
/// offset, i.e. one that is only known at runtime. Torq address resolution
/// requires a compile-time-constant offset, so callers must reject these.
bool memRefHasDynamicOffset(MemRefType memRefType);

/// Checks row-major strides for a static shape. The shape and stride arrays
/// must have the same rank. Strides on size-one axes are ignored.
bool hasContiguousRowMajorStrides(ArrayRef<int64_t> shape, ArrayRef<int64_t> strides);

/// Returns true for a static memref with no elements or with contiguous
/// row-major strides. Ignores the offset and the strides of size-one axes.
bool isContiguousRowMajor(MemRefType memRefType);

/// Copy address attributes from an operation to another
void copyAddressAttributes(Operation *srcOp, Operation *dstOp);

// The size of the LRAM code section of the slice program that runs `op`
int64_t getSliceProgramCodeSize(Operation *op);

} // namespace mlir::syna
