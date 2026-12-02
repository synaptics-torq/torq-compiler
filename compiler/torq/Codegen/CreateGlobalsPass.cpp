// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Pass/PassManager.h"

#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/MemoryUtils.h"
#include "llvm/ADT/SmallVector.h"

#define DEBUG_TYPE "torq-create-globals"

namespace mlir::syna::torq {

namespace {

class CreateGlobalsPass : public impl::CreateGlobalsBase<CreateGlobalsPass> {
  public:
    using CreateGlobalsBase<CreateGlobalsPass>::CreateGlobalsBase;

    void runOnOperation() override;
};

static void replaceAllocations(IRRewriter &rewriter, SmallVector<memref::AllocOp> &allocOps) {

    // Replace each allocation with a memref.get_global and create a corresponding
    // memref.global in the module we are processing
    unsigned globalCounter = 0;

    for (memref::AllocOp allocOp : allocOps) {

        // Setup an insertion guard to ensure that the rewriter insertion point is reset
        // after we are done inserting the global and replacing the alloc with get_global.
        // This is important because we are inserting the global at the start of the module,
        // but we want to replace the alloc with get_global at the same location as the original
        // alloc.
        IRRewriter::InsertionGuard ig(rewriter);

        auto memrefType = allocOp.getMemref().getType();

        // Create a unique name for the global
        std::string globalName =
            (llvm::Twine("__intermediate_") + llvm::Twine(globalCounter++)).str();

        // Create memref.global operation
        auto globalOp = memref::GlobalOp::create(
            rewriter, allocOp.getLoc(),
            /*sym_name=*/globalName,
            /*sym_visibility=*/rewriter.getStringAttr("private"),
            /*type=*/memrefType,
            /*initial_value=*/rewriter.getUnitAttr(),
            /*constant=*/false,
            /*alignment=*/nullptr
        );

        rewriter.modifyOpInPlace(globalOp, [&]() { copyAddressAttributes(allocOp, globalOp); });

        // Replace memref.alloc with memref.get_global
        rewriter.setInsertionPoint(allocOp);
        rewriter.replaceOpWithNewOp<memref::GetGlobalOp>(allocOp, memrefType, globalName);
    }
}

static void
replaceConstOpsWithGlobals(IRRewriter &rewriter, SmallVector<torq_hl::ConstOp> &constOps) {

    // Find all torq_hl.const operations in the module and replace them with memref.get_global
    // and create corresponding memref.global for each of them
    unsigned globalCounter = 0;

    // AssignAddresses gives identical XRAM constants of different functions one address; they
    // share one global so the data is stored once.
    llvm::DenseMap<std::tuple<int64_t, Type, Attribute>, memref::GlobalOp> xramGlobals;

    for (auto constOp : constOps) {

        // Setup an insertion guard to ensure that the rewriter insertion point is reset
        // after we are done inserting the global and replacing the const with get_global.
        IRRewriter::InsertionGuard ig(rewriter);

        auto value = constOp.getValue();

        auto memrefType = cast<MemRefType>(constOp.getOutput().getType());

        auto xramAddress = getXramAddress(constOp.getOperation());
        auto key = std::make_tuple(xramAddress.value_or(-1), Type(memrefType), value);
        if (auto shared = xramGlobals.find(key); xramAddress && shared != xramGlobals.end()) {
            rewriter.setInsertionPoint(constOp);
            rewriter.replaceOpWithNewOp<memref::GetGlobalOp>(
                constOp, memrefType, shared->second.getSymName()
            );
            continue;
        }

        // Create a unique name for the global
        std::string globalName =
            (llvm::Twine("__const_global_") + llvm::Twine(globalCounter++)).str();

        // Create memref.global operation
        auto globalOp = memref::GlobalOp::create(
            rewriter, constOp.getLoc(),
            /*sym_name=*/globalName,
            /*sym_visibility=*/rewriter.getStringAttr("private"),
            /*type=*/memrefType,
            /*initial_value=*/value,
            /*constant=*/true,
            /*alignment=*/nullptr
        );

        rewriter.modifyOpInPlace(globalOp, [&]() { copyAddressAttributes(constOp, globalOp); });
        if (xramAddress)
            xramGlobals[key] = globalOp;

        rewriter.setInsertionPoint(constOp);
        rewriter.replaceOpWithNewOp<memref::GetGlobalOp>(constOp, memrefType, globalName);
    }
}

static DenseElementsAttr convertCodeDataToElementsAttr(
    IRRewriter &rewriter, DenseI8ArrayAttr codeData, MemRefType memrefType
) {
    SmallVector<Attribute> elements;
    elements.reserve(codeData.size());

    for (int8_t byte : codeData.getRawData()) {
        elements.push_back(rewriter.getI8IntegerAttr(byte));
    }

    auto tensorType = RankedTensorType::get(memrefType.getShape(), memrefType.getElementType());
    return DenseElementsAttr::get(tensorType, elements);
}

static LogicalResult replaceDescriptorOpsWithGlobals(
    IRRewriter &rewriter, SmallVector<torq_hl::DescriptorOp> &descriptorOps
) {

    // Find all torq_hl.descriptor operations in the module and replace them with memref.get_global
    // and create corresponding memref.global for each of them
    unsigned globalCounter = 0;

    llvm::DenseMap<Attribute, memref::GlobalOp> globalOps;

    // The code placed at each XRAM address, see the check below.
    llvm::DenseMap<uint64_t, Attribute> codeAtAddress;

    for (auto descriptorOp : descriptorOps) {

        // Setup an insertion guard to ensure that the rewriter insertion point is reset
        // after we are done inserting the global and replacing the descriptor with get_global.
        IRRewriter::InsertionGuard ig(rewriter);

        auto codeSection = descriptorOp.getCodeSection();
        auto memrefType = cast<MemRefType>(codeSection.getType());
        auto initialValue =
            convertCodeDataToElementsAttr(rewriter, descriptorOp.getCodeAttr(), memrefType);

        // AssignAddresses gives slice invocations one code section when it decides they compile
        // to the same code. Different code at one address would overwrite each other at runtime.
        auto [placed, inserted] =
            codeAtAddress.try_emplace(descriptorOp.getXramCodeAddress(), initialValue);
        if (!inserted && placed->second != initialValue) {
            return descriptorOp.emitOpError("has different code than another descriptor at XRAM "
                                            "address ")
                   << descriptorOp.getXramCodeAddress();
        }

        if (!globalOps.contains(initialValue)) {

            // Create a unique name for the global
            std::string globalName =
                (llvm::Twine("__const_descriptor_") + llvm::Twine(descriptorOp.getName()) +
                 llvm::Twine("_") + llvm::Twine(globalCounter))
                    .str();

            // Create memref.global operation
            auto globalOp = memref::GlobalOp::create(
                rewriter, descriptorOp.getLoc(),
                /*sym_name=*/globalName,
                /*sym_visibility=*/rewriter.getStringAttr("private"),
                /*type=*/memrefType,
                /*initial_value=*/initialValue,
                /*constant=*/true,
                /*alignment=*/nullptr
            );

            rewriter.modifyOpInPlace(globalOp, [&]() {
                setXramAddress(globalOp, descriptorOp.getXramCodeAddress());
            });

            globalOps[initialValue] = globalOp;
        }

        memref::GlobalOp globalOp = globalOps.at(initialValue);

        // Point this descriptor (and its address attribute, which
        // ResolveInvocationArguments copies into InvocationAttrs) at the
        // content's global.
        rewriter.modifyOpInPlace(descriptorOp, [&]() {
            descriptorOp.setXramCodeAddress(*getXramAddress(globalOp));
        });

        rewriter.setInsertionPoint(descriptorOp);

        auto getGlobalOp = memref::GetGlobalOp::create(
            rewriter, descriptorOp.getLoc(), memrefType, globalOp.getSymName()
        );

        rewriter.replaceAllUsesWith(codeSection, getGlobalOp.getResult());

        globalCounter++;
    }
    return success();
}

// Creates two globals in LRAM used to store NSS program being executed and next program
void addNssProgramSlots(IRRewriter &rewriter, Location loc) {

    auto programSectionType = MemRefType::get({HwInfo::nss_max_program_size}, rewriter.getI8Type());
    auto lramProgramSectionType =
        createMemRefTypeWithMemorySpace(programSectionType, torq_hl::MemorySpace::Lram);

    // allocate two memrefs that will be used to load the current and next program
    // the address has been reserved during the address allocation pass so we can just
    // set them here
    for (int i = 0; i < 2; i++) {

        std::string globalName = (llvm::Twine("__program_slot") + llvm::Twine(i)).str();

        auto globalOp = memref::GlobalOp::create(
            rewriter, loc,
            /*sym_name=*/globalName,
            /*sym_visibility=*/rewriter.getStringAttr("private"),
            /*type=*/lramProgramSectionType,
            /*initial_value=*/rewriter.getUnitAttr(),
            /*constant=*/false,
            /*alignment=*/nullptr
        );

        setLramAddress(globalOp, i * HwInfo::nss_max_program_size);
    }
}

void CreateGlobalsPass::runOnOperation() {
    auto moduleOp = getOperation();

    // Collect all memref.alloc, memref.dealloc and torq_hl.const operations in dispatch
    // function defined by the module

    SmallVector<memref::AllocOp> allocOps;
    SmallVector<memref::DeallocOp> deallocOps;
    SmallVector<torq_hl::ConstOp> constOps;
    SmallVector<torq_hl::DescriptorOp> descriptorOps;

    for (auto funcOp : moduleOp.getOps<FunctionOpInterface>()) {
        for (auto &op : funcOp.getFunctionBody().getOps()) {
            if (auto allocOp = dyn_cast<memref::AllocOp>(op)) {
                allocOps.push_back(allocOp);
            }
            else if (auto deallocOp = dyn_cast<memref::DeallocOp>(op)) {
                deallocOps.push_back(deallocOp);
            }
            else if (auto constOp = dyn_cast<torq_hl::ConstOp>(op)) {
                constOps.push_back(constOp);
            }
            else if (auto descriptorOp = dyn_cast<torq_hl::DescriptorOp>(op)) {
                descriptorOps.push_back(descriptorOp);
            }
        }
    }

    IRRewriter rewriter(moduleOp.getContext());
    rewriter.setInsertionPointToStart(moduleOp.getBody());

    // Insert two LRAM globals where we load and execute NSS programs in a ping pong fashion
    // these will be used when calling NSS programs in the NSS outline program pass
    addNssProgramSlots(rewriter, moduleOp.getLoc());

    // Replace memref.alloc with memref.get_global and create corresponding memref.global
    replaceAllocations(rewriter, allocOps);

    // Erase all memref.dealloc operations since the memory will now be globally allocated
    for (memref::DeallocOp deallocOp : deallocOps) {
        rewriter.eraseOp(deallocOp);
    }

    // Replace all the torq_hl.const operations with memref.get_global and create corresponding
    // memref.global
    replaceConstOpsWithGlobals(rewriter, constOps);

    // Replace all the torq_hl.descriptor operations with memref.get_global and create corresponding
    // memref.global for the descriptor
    if (failed(replaceDescriptorOpsWithGlobals(rewriter, descriptorOps))) {
        return signalPassFailure();
    }
}

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createCreateGlobalsPass() {
    return std::make_unique<CreateGlobalsPass>();
}

} // namespace mlir::syna::torq
