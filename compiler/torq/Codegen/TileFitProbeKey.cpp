// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "TileFitProbeKey.h"

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/Operation.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/xxhash.h"

namespace mlir::syna::torq {

namespace {

// The fuse-group ids of a module, replaced by their rank: two modules whose groups differ only by
// their numbering get the same ids, in the same order (the code reads the first id of a list).
class FuseGroupRanks {
  public:
    explicit FuseGroupRanks(ModuleOp moduleOp) {
        moduleOp.walk([&](Operation *op) {
            if (auto group = op->getAttrOfType<ArrayAttr>(TORQ_FUSE_GROUP))
                for (auto id : group.getAsRange<IntegerAttr>())
                    ids_.push_back(id.getInt());
            if (auto id = op->getAttrOfType<IntegerAttr>(TORQ_FUSE_GROUP_ID))
                ids_.push_back(id.getInt());
        });
        llvm::sort(ids_);
        ids_.erase(std::unique(ids_.begin(), ids_.end()), ids_.end());
    }

    uint64_t rank(int64_t id) const { return llvm::lower_bound(ids_, id) - ids_.begin(); }

  private:
    SmallVector<int64_t> ids_;
};

// The words of the key of a probe module, op by op in pre-order.
class KeyStream {
  public:
    explicit KeyStream(ModuleOp moduleOp) : ranks_(moduleOp) {}

    void add(uint64_t word) { words_.push_back(word); }
    void add(const void *pointer) { add(reinterpret_cast<uintptr_t>(pointer)); }

    void addOp(Operation *op) {
        add(op->getName().getAsOpaquePointer());
        addAttributes(op);
        // Properties that are not attributes (getAttrDictionary leaves them out). A symbol's
        // properties hold its name, and its others are attributes.
        if (!isa<SymbolOpInterface>(op))
            add(static_cast<uint64_t>(op->hashProperties()));
        add(op->getNumOperands());
        for (Value operand : op->getOperands())
            add(idOf(operand));
        add(op->getNumResults());
        for (Value result : op->getResults()) {
            add(result.getType().getAsOpaquePointer());
            idOf(result);
        }
        add(op->getNumSuccessors());
        for (Block *successor : op->getSuccessors())
            add(idOf(successor));
        for (Region &region : op->getRegions()) {
            add(llvm::range_size(region));
            for (Block &block : region) {
                idOf(&block);
                add(block.getNumArguments());
                for (BlockArgument argument : block.getArguments()) {
                    add(argument.getType().getAsOpaquePointer());
                    idOf(argument);
                }
            }
        }
    }

    std::pair<uint64_t, uint64_t> hash() const {
        llvm::XXH128_hash_t hash = llvm::xxh3_128bits(
            reinterpret_cast<const uint8_t *>(words_.data()), words_.size() * sizeof(uint64_t)
        );
        return {hash.low64, hash.high64};
    }

  private:
    // The attributes, inherent ones included, but the symbol name (module and function names
    // hold instance counters), with the fuse-group ids replaced by their ranks.
    void addAttributes(Operation *op) {
        for (NamedAttribute attribute : op->getAttrDictionary()) {
            StringAttr name = attribute.getName();
            if (name == SymbolTable::getSymbolAttrName())
                continue;
            add(name.getAsOpaquePointer());
            if (name == TORQ_FUSE_GROUP) {
                for (auto id : cast<ArrayAttr>(attribute.getValue()).getAsRange<IntegerAttr>())
                    add(ranks_.rank(id.getInt()));
            }
            else if (name == TORQ_FUSE_GROUP_ID) {
                add(ranks_.rank(cast<IntegerAttr>(attribute.getValue()).getInt()));
            }
            else {
                add(attribute.getValue().getAsOpaquePointer());
            }
        }
    }

    // Values and blocks by order of appearance.
    uint64_t idOf(Value value) {
        return ids_.try_emplace(value.getAsOpaquePointer(), ids_.size()).first->second;
    }
    uint64_t idOf(Block *block) { return ids_.try_emplace(block, ids_.size()).first->second; }

    FuseGroupRanks ranks_;
    llvm::DenseMap<const void *, uint64_t> ids_;
    SmallVector<uint64_t> words_;
};

} // namespace

std::optional<std::pair<uint64_t, uint64_t>>
getTileFitProbeKey(ModuleOp moduleOp, llvm::ArrayRef<int64_t> settings, int64_t maxOps) {
    int64_t numOps = 0;
    moduleOp.walk([&](Operation *) { ++numOps; });
    if (numOps > maxOps)
        return std::nullopt;

    KeyStream stream(moduleOp);
    for (int64_t setting : settings)
        stream.add(static_cast<uint64_t>(setting));
    moduleOp->walk<WalkOrder::PreOrder>([&](Operation *op) { stream.addOp(op); });
    return stream.hash();
}

} // namespace mlir::syna::torq
