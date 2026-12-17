// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinDialect.h"
#include "mlir/IR/DialectResourceBlobManager.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Support/CommandLine.h"

namespace mlir::syna::torq_hl {

static llvm::cl::opt<bool> clDisableResourceBlobRelease(
    "torq-disable-resource-blob-release",
    llvm::cl::desc("Keep the data of the resource blobs that no attribute references; use it with "
                   "--mlir-pass-pipeline-crash-reproducer"),
    llvm::cl::init(false)
);

namespace {

// The blob entries stay in the MLIRContext with empty data, because DialectResourceBlobManager
// cannot erase entries. The pass assumes that the module is the only IR in its MLIRContext that
// uses these blobs. This does not hold with --mlir-pass-pipeline-crash-reproducer: the pass manager
// clones the input module when the pipeline starts, and that clone still references the original
// dense_resource keys, so the reproducer would print the released blobs without data.
class ReleaseUnreferencedResourceBlobsPass
    : public impl::ReleaseUnreferencedResourceBlobsBase<ReleaseUnreferencedResourceBlobsPass> {
  public:
    using ReleaseUnreferencedResourceBlobsBase::ReleaseUnreferencedResourceBlobsBase;

    void runOnOperation() override {
        if (clDisableResourceBlobRelease)
            return;

        ModuleOp module = getOperation();
        llvm::StringSet<> referenced;
        module->walk([&](Operation *op) {
            op->getAttrDictionary().walk([&](DenseResourceElementsAttr attr) {
                referenced.insert(attr.getRawHandle().getKey());
            });
        });

        auto &manager = DenseResourceElementsHandle::getManagerInterface(module.getContext());
        SmallVector<std::string> unreferenced;
        manager.getBlobManager().getBlobMap([&](const auto &blobs) {
            for (const auto &entry : blobs) {
                const AsmResourceBlob *blob = entry.getValue().getBlob();
                if (blob && !blob->getData().empty() && !referenced.contains(entry.getKey()))
                    unreferenced.push_back(entry.getKey().str());
            }
        });
        for (const std::string &name : unreferenced)
            manager.update(name, AsmResourceBlob());
        numReleasedBlobs += unreferenced.size();
    }
};

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createReleaseUnreferencedResourceBlobsPass() {
    return std::make_unique<ReleaseUnreferencedResourceBlobsPass>();
}

} // namespace mlir::syna::torq_hl
