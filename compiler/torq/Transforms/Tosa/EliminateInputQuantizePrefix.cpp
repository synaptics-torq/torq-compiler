// Copyright 2026 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Passes.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/ADT/SmallPtrSet.h"

#include <cmath>
#include <optional>

namespace mlir::syna::torq {

#define GEN_PASS_DEF_ELIMINATEINPUTQUANTIZEPREFIX
#include "torq/Transforms/Tosa/Passes.h.inc"

namespace {

static std::optional<int64_t> getSplatInteger(Value v) {
    auto op = v.getDefiningOp<tosa::ConstOp>();
    auto attr = op ? dyn_cast<DenseIntElementsAttr>(op.getValuesAttr()) : nullptr;
    if (!attr || !attr.isSplat())
        return std::nullopt;
    return attr.getSplatValue<APInt>().getSExtValue();
}

static bool isPixelScale(Value v) {
    auto op = v.getDefiningOp<tosa::ConstOp>();
    auto attr = op ? dyn_cast<DenseFPElementsAttr>(op.getValuesAttr()) : nullptr;
    return attr && attr.isSplat() &&
           std::abs(attr.getSplatValue<APFloat>().convertToDouble() - 255.0) < 0.0001;
}

struct PrefixMatch {
    BlockArgument arg;
    tosa::TransposeOp transpose;
    Type newArgType;
    SmallVector<Operation *> dead;
    SmallVector<Value> consts;
};

static std::optional<PrefixMatch> matchInputQuantizePrefix(tosa::Conv2DOp conv) {
    auto transpose = dyn_cast_or_null<tosa::TransposeOp>(conv.getInput().getDefiningOp());
    if (!transpose || !transpose.getResult().hasOneUse())
        return std::nullopt;
    auto perms = transpose.getPerms();
    if (perms != ArrayRef<int32_t>({0, 2, 3, 1}))
        return std::nullopt;

    auto castI8 = transpose.getInput1().getDefiningOp<tosa::CastOp>();
    if (!castI8 || !castI8.getResult().hasOneUse())
        return std::nullopt;
    auto castI8Src = dyn_cast<RankedTensorType>(castI8.getInput().getType());
    auto castI8Dst = dyn_cast<RankedTensorType>(castI8.getResult().getType());
    if (!castI8Src || !castI8Dst || castI8Dst.getRank() != 4 ||
        !castI8Src.getElementType().isSignlessInteger(32) ||
        !castI8Dst.getElementType().isSignlessInteger(8))
        return std::nullopt;

    auto add = castI8.getInput().getDefiningOp<tosa::AddOp>();
    if (!add || !add.getResult().hasOneUse() || getSplatInteger(add.getInput2()) != -128)
        return std::nullopt;

    auto castI32 = add.getInput1().getDefiningOp<tosa::CastOp>();
    if (!castI32 || !castI32.getResult().hasOneUse())
        return std::nullopt;
    auto castI32Src = dyn_cast<RankedTensorType>(castI32.getInput().getType());
    if (!castI32Src || !castI32Src.getElementType().isFloat(32))
        return std::nullopt;

    auto mul = castI32.getInput().getDefiningOp<tosa::MulOp>();
    if (!mul || !mul.getResult().hasOneUse() || !isPixelScale(mul.getInput2()) ||
        getSplatInteger(mul.getShift()) != 0)
        return std::nullopt;

    auto arg = dyn_cast<BlockArgument>(mul.getInput1());
    if (!arg || !arg.hasOneUse() || arg.getType() != castI32Src)
        return std::nullopt;
    auto func = dyn_cast_or_null<func::FuncOp>(arg.getOwner()->getParentOp());
    if (!func || arg.getOwner() != &func.getBody().front())
        return std::nullopt;

    auto newArgType = castI8Dst;
    if (newArgType.getShape() != castI32Src.getShape())
        return std::nullopt;

    PrefixMatch match;
    match.arg = arg;
    match.transpose = transpose;
    match.newArgType = newArgType;
    match.dead = {castI8, add, castI32, mul};
    match.consts = {mul.getInput2(), mul.getShift(), add.getInput2()};
    return match;
}

class EliminateInputQuantizePrefixPass
    : public impl::EliminateInputQuantizePrefixBase<EliminateInputQuantizePrefixPass> {
  public:
    void runOnOperation() override {
        auto func = cast<func::FuncOp>(getOperation());
        if (func.isExternal())
            return;

        SmallVector<PrefixMatch> matches;
        func.walk([&](tosa::Conv2DOp conv) {
            if (auto match = matchInputQuantizePrefix(conv))
                matches.push_back(*match);
        });
        if (matches.empty())
            return;

        for (PrefixMatch &match : matches) {
            unsigned argIndex = cast<BlockArgument>(match.arg).getArgNumber();
            func.getBody().front().getArgument(argIndex).setType(match.newArgType);
            auto oldType = func.getFunctionType();
            SmallVector<Type> argTypes(oldType.getInputs().begin(), oldType.getInputs().end());
            argTypes[argIndex] = match.newArgType;
            func.setFunctionType(FunctionType::get(&getContext(), argTypes, oldType.getResults()));

            match.transpose.getInput1Mutable().assign(match.arg);
            for (Operation *op : match.dead)
                op->erase();
        }

        llvm::SmallPtrSet<Operation *, 8> constants;
        for (const PrefixMatch &match : matches) {
            for (Value v : match.consts)
                constants.insert(v.getDefiningOp());
        }
        for (Operation *cst : constants)
            if (cst->use_empty())
                cst->erase();
    }
};

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>> createEliminateInputQuantizePrefixPass() {
    return std::make_unique<EliminateInputQuantizePrefixPass>();
}

} // namespace mlir::syna::torq