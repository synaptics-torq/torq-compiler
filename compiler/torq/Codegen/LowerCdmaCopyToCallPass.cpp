// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "torq/Dialect/TorqHL/TorqHLOps.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/SymbolTable.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "torq-lower-cdma-copy-to-call"

namespace mlir::syna::torq {
namespace {

// The copy function of the CSS kernel: void cdmaCopy(uint32_t dst, uint32_t src, uint32_t size),
// see css_bootstrap/css_kernel.c.
constexpr llvm::StringLiteral kCdmaCopyFunctionName = "cdmaCopy";

// One end of a copy: the address of its first element in bytes, and its sizes and strides in
// elements.
struct CopyEnd {
    Value address;
    SmallVector<Value> sizes;
    SmallVector<Value> strides;
};

// The number of innermost dims that are contiguous in both memrefs. One CDMA transfer copies them.
static int64_t getCommonContiguousSuffixRank(MemRefType dstType, MemRefType srcType) {
    SmallVector<int64_t> dstStrides;
    SmallVector<int64_t> srcStrides;
    int64_t dstOffset;
    int64_t srcOffset;
    if (failed(dstType.getStridesAndOffset(dstStrides, dstOffset)) ||
        failed(srcType.getStridesAndOffset(srcStrides, srcOffset))) {
        return 0;
    }

    int64_t contiguousRank = 0;
    int64_t expectedStride = 1;
    for (int64_t dim = srcType.getRank() - 1; dim >= 0; --dim) {
        // the stride of a dim with one element has no effect
        if (srcType.getDimSize(dim) == 1) {
            ++contiguousRank;
            continue;
        }
        if (dstStrides[dim] != expectedStride || srcStrides[dim] != expectedStride) {
            break;
        }
        ++contiguousRank;
        // the stride of the next dim is unknown at compile time
        if (srcType.isDynamicDim(dim)) {
            break;
        }
        expectedStride *= srcType.getDimSize(dim);
    }
    return contiguousRank;
}

static CopyEnd getCopyEnd(OpBuilder &builder, Location loc, Value memref, Value elementBytes) {
    auto metadata = memref::ExtractStridedMetadataOp::create(builder, loc, memref);
    Value base = memref::ExtractAlignedPointerAsIndexOp::create(builder, loc, memref);
    Value offsetBytes = arith::MulIOp::create(builder, loc, metadata.getOffset(), elementBytes);
    Value address = arith::AddIOp::create(builder, loc, base, offsetBytes);
    return {
        address, SmallVector<Value>(metadata.getSizes()), SmallVector<Value>(metadata.getStrides())
    };
}

// The address of the chunk at `ivs`: each outer dim moves the address by its stride.
static Value getChunkAddress(
    OpBuilder &builder, Location loc, const CopyEnd &end, ValueRange ivs, Value elementBytes
) {
    Value address = end.address;
    for (auto [iv, stride] : llvm::zip(ivs, end.strides)) {
        Value elements = arith::MulIOp::create(builder, loc, iv, stride);
        Value bytes = arith::MulIOp::create(builder, loc, elements, elementBytes);
        address = arith::AddIOp::create(builder, loc, address, bytes);
    }
    return address;
}

// Call cdmaCopy for the chunk at `ivs`. CSS pointers and sizes have 32 bits.
static void createChunkCopy(
    OpBuilder &builder, Location loc, LLVM::LLVMFuncOp function, const CopyEnd &dst,
    const CopyEnd &src, ValueRange ivs, Value elementBytes, Value chunkBytes
) {
    Value dstAddress = getChunkAddress(builder, loc, dst, ivs, elementBytes);
    Value srcAddress = getChunkAddress(builder, loc, src, ivs, elementBytes);
    SmallVector<Value> args;
    for (Value arg : {dstAddress, srcAddress, chunkBytes}) {
        args.push_back(arith::IndexCastOp::create(builder, loc, builder.getI32Type(), arg));
    }
    LLVM::CallOp::create(builder, loc, function, args);
}

// Lower a bufferized torq_hl.cdma_copy to calls of cdmaCopy: one call for each run of contiguous
// elements, in loops over the outer dims that are not contiguous.
static void lowerCdmaCopy(torq_hl::CdmaCopyOp op, LLVM::LLVMFuncOp function) {
    OpBuilder builder(op);
    Location loc = op.getLoc();

    auto dstType = cast<MemRefType>(op.getDest().getType());
    auto srcType = cast<MemRefType>(op.getSrc().getType());
    int64_t rank = srcType.getRank();
    int64_t outerRank = rank - getCommonContiguousSuffixRank(dstType, srcType);
    if (rank > 0 && outerRank == rank) {
        LLVM_DEBUG(
            llvm::dbgs() << "LowerCdmaCopyToCall: element-by-element copy for " << op << "\n"
        );
    }

    Value elementBytes =
        arith::ConstantIndexOp::create(builder, loc, srcType.getElementTypeBitWidth() / 8);
    CopyEnd dst = getCopyEnd(builder, loc, op.getDest(), elementBytes);
    CopyEnd src = getCopyEnd(builder, loc, op.getSrc(), elementBytes);

    Value chunkBytes = elementBytes;
    for (int64_t dim = outerRank; dim < rank; ++dim) {
        chunkBytes = arith::MulIOp::create(builder, loc, chunkBytes, src.sizes[dim]);
    }

    if (outerRank == 0) {
        createChunkCopy(builder, loc, function, dst, src, ValueRange{}, elementBytes, chunkBytes);
    }
    else {
        SmallVector<Value> lbs(outerRank, arith::ConstantIndexOp::create(builder, loc, 0));
        SmallVector<Value> steps(outerRank, arith::ConstantIndexOp::create(builder, loc, 1));
        ArrayRef<Value> ubs = ArrayRef<Value>(src.sizes).take_front(outerRank);
        scf::buildLoopNest(
            builder, loc, lbs, ubs, steps,
            [&](OpBuilder &nested, Location nestedLoc, ValueRange ivs) {
                createChunkCopy(
                    nested, nestedLoc, function, dst, src, ivs, elementBytes, chunkBytes
                );
            }
        );
    }

    op.erase();
}

// Declare cdmaCopy in the module. `hal.import.static` keeps the call a direct call through IREE's
// LLVM conversion; the CSS linker resolves it to the kernel function.
static FailureOr<LLVM::LLVMFuncOp> getOrCreateCdmaCopyFunction(ModuleOp module) {
    OpBuilder builder(module.getContext());
    Type i32Type = builder.getI32Type();
    auto functionType = LLVM::LLVMFunctionType::get(
        LLVM::LLVMVoidType::get(module.getContext()), {i32Type, i32Type, i32Type}
    );

    Operation *symbol = SymbolTable::lookupSymbolIn(module, kCdmaCopyFunctionName);
    auto function = dyn_cast_or_null<LLVM::LLVMFuncOp>(symbol);
    if (symbol && (!function || function.getFunctionType() != functionType)) {
        return module.emitError("conflicting symbol declaration for ") << kCdmaCopyFunctionName;
    }
    if (function) {
        return function;
    }

    builder.setInsertionPointToStart(module.getBody());
    function =
        LLVM::LLVMFuncOp::create(builder, module.getLoc(), kCdmaCopyFunctionName, functionType);
    function->setAttr("hal.import.static", builder.getUnitAttr());
    function.setPassthroughAttr(builder.getArrayAttr({builder.getStringAttr("nounwind")}));
    return function;
}

class LowerCdmaCopyToCallPass : public impl::LowerCdmaCopyToCallBase<LowerCdmaCopyToCallPass> {
  public:
    using impl::LowerCdmaCopyToCallBase<LowerCdmaCopyToCallPass>::LowerCdmaCopyToCallBase;

    void runOnOperation() override {
        ModuleOp module = getOperation();

        llvm::MapVector<ModuleOp, SmallVector<torq_hl::CdmaCopyOp>> copiesByModule;
        module.walk([&](torq_hl::CdmaCopyOp op) {
            copiesByModule[op->getParentOfType<ModuleOp>()].push_back(op);
        });
        if (copiesByModule.empty()) {
            return;
        }

        for (auto &[ownerModule, copyOps] : copiesByModule) {
            FailureOr<LLVM::LLVMFuncOp> function = getOrCreateCdmaCopyFunction(ownerModule);
            if (failed(function)) {
                return signalPassFailure();
            }
            for (auto op : copyOps) {
                if (op.getNumResults()) {
                    op.emitError("cdma_copy must be bufferized before LLVM lowering");
                    return signalPassFailure();
                }
                lowerCdmaCopy(op, *function);
            }
        }
    }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createLowerCdmaCopyToCallPass() {
    return std::make_unique<LowerCdmaCopyToCallPass>();
}

} // namespace mlir::syna::torq
