// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "torq/Codegen/CompileInvocationUtils.h"
#include "torq/Dialect/TorqHL/TorqHLDialect.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"

#include "torq/Dialect/TorqHW/TorqHWOps.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/InvocationUtils.h"
#include "torq/Utils/MemoryUtils.h"
#include "torq/Utils/TorqHw.h"

#include "mlir/Pass/Pass.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include "torq/Serialization/DescGen.h"
#include "torq/Utils/TorqUtils.h"

#include "torq_nss_regs_struct.h"

#define DEBUG_TYPE "torq-compile-nss-invocations"

using namespace mlir::iree_compiler;

namespace mlir::syna::torq {

// Defined in Serialization.cpp; selects synchronous (wait-after-start) slice
// emission for HW test-vector generation.
extern llvm::cl::opt<bool> clDisableAsyncSliceWait;

// Defined in Serialization.cpp; enables the relocation format
// (runtime_version 3), which the chain-stub tail is part of.
extern llvm::cl::opt<bool> clEmitRelocations;

// Bytes reserved at the end of an NSS program's last block for the chain-link
// word appended compiler-side after the chain terminator (the runtime turns
// it into a jump when it chains the next program).
static constexpr int64_t kChainStubTailBytes = 4;

// Set on an invocation whose last block leaves no room for the chain-link word
// in the LRAM code slot: the program is left unchained instead of failing the
// compile, since chaining is an optimisation and compiling is not.
static constexpr const char *kNoChainStubAttr = "torq-no-chain-stub";

// the cross-dispatch preload tail on the dispatch-last program's chain end:
// DMA_XR register dump (1 header + 12 words), NSS CTRL/STATUS/START dump
// (1 + 3), XR drain sync (1) — 18 words between the chain terminator and the
// chain-link word, dead code unless the runtime stitches the boundary to a
// successor executable
static constexpr int64_t kXdispTailBytes = 18 * 4;

// Writes the cross-dispatch preload tail at tailStart: a flat DMA_XR copy of
// preloadBytes from the successor executable's code section into this
// program's free LRAM slot, then start + drain of the XR channel so the
// successor's first block is resident when the chain-link word jumps to it.
// The two words the compiler cannot know (successor section, free slot) are
// zero placeholders; their blob offsets relative to tailStart come back in
// srcWordOffset / laddrWordOffset for relocation recording.
static void buildCrossDispatchPreloadTail(
    int8_t *tailStart, uint32_t preloadBytes, uint32_t &srcWordOffset, uint32_t &laddrWordOffset
) {
    torq_nss_regs_t regs{};
    auto &xr = regs.DMA.DMA_XR;
    constexpr uint32_t xrWords = sizeof(xr) / 4;
    static_assert(xrWords == 12, "cross-dispatch preload tail assumes a 12-word DMA_XR block");
    constexpr uint32_t xrBlock = offsetof(torq_nss_regs_t, DMA.DMA_XR);
    // DMA_XR.CFG.laddr is word 3 of the block, DMA_XR.SRC.HEAD.a word 5
    constexpr uint32_t laddrWord = (offsetof(torq_nss_regs_t, DMA.DMA_XR.CFG) - xrBlock) / 4 + 3;
    constexpr uint32_t srcWord = (offsetof(torq_nss_regs_t, DMA.DMA_XR.SRC.HEAD) - xrBlock) / 4;

    xr.CFG.mtu = 2; // default 4 beats
    xr.CFG.llen = preloadBytes;
    xr.CFG.laddr = 0; // placeholder: free slot, resolved at stitch
    xr.CFG.xlen = preloadBytes;
    xr.CFG.nd = 1;
    xr.SRC.HEAD.a = 0; // placeholder: successor code section, resolved at stitch
    xr.SRC.DIMS[0].DIM_SIZE.n = 1;
    xr.SRC.DIMS[0].DIM_STRIDE.s = 0;

    uint32_t *out = reinterpret_cast<uint32_t *>(tailStart);
    uint32_t pos = 0;
    out[pos++] = 0x10000000u | (xrWords << 16) | xrBlock;
    memcpy(out + pos, &xr, xrWords * 4);
    laddrWordOffset = (pos + laddrWord) * 4;
    srcWordOffset = (pos + srcWord) * 4;
    pos += xrWords;
    // start the XR channel (NSS CTRL/STATUS/START dump at register offset 8)
    out[pos++] = 0x10000000u | (3 << 16) | 8;
    out[pos++] = 1;   // CTRL: ien_nss
    out[pos++] = 0x4; // STATUS: xr
    out[pos++] = 0x4; // START: xr
    // drain the XR channel so the link target is resident, and the XW
    // channel so the predecessor's output writes have landed before the
    // successor's engine reads them (the unchained path got this ordering
    // for free from the host's wait between dispatches)
    out[pos++] = 0x60000000u | 0xC;
    assert(pos * 4 == (uint32_t)kXdispTailBytes && "preload tail layout mismatch");
}

llvm::cl::opt<unsigned> clDmaInMtu(
    "torq-dma-in-mtu",
    llvm::cl::desc("DMA In (XRAM read) burst length as MTU value: burst = (1 << mtu) beats."),
    llvm::cl::init(4)
);

llvm::cl::opt<unsigned> clDmaOutMtu(
    "torq-dma-out-mtu",
    llvm::cl::desc("DMA Out (XRAM write) burst length as MTU value: burst = (1 << mtu) beats."),
    llvm::cl::init(4)
);

namespace {

class CompileNSSInvocationsPass
    : public impl::CompileNSSInvocationsBase<CompileNSSInvocationsPass> {
  public:
    CompileNSSInvocationsPass() = default;
    CompileNSSInvocationsPass(const CompileNSSInvocationsPass &pass) {}

    void runOnOperation() override;
};

} // namespace

static void convert(const torq_hw::DmaNdlAttr attr, DmaNdl &ndl) {
    for (auto dim : attr.getDims())
        ndl.addDim(dim.getCount(), dim.getStride());
}

template <typename T>
bool convert(T &cfgOp, mlir::syna::torq::DmaNdl &readNdl, mlir::syna::torq::DmaNdl &writeNdl) {

    if (!cfgOp.getRead() || !cfgOp.getReadAddress() || !cfgOp.getReadNdl()) {
        cfgOp.emitError("Missing read value, address or NDL");
        return false;
    }

    convert(cfgOp.getReadNdl(), readNdl);
    readNdl.setBaseAddress(*cfgOp.getReadAddress());

    if (!cfgOp.getWrite() || !cfgOp.getWriteAddress() || !cfgOp.getWriteNdl()) {
        cfgOp.emitError("Missing write value, address or NDL");
        return false;
    }

    convert(cfgOp.getWriteNdl(), writeNdl);
    writeNdl.setBaseAddress(*cfgOp.getWriteAddress());

    return true;
}

// Verify and update CSS/CDMA channel 0 exclusivity across NSS tasks. CSS programs own CDMA
// channel 0 exclusively while running, so an NSS CDMA transfer must not overlap an active CSS
// program.
static LogicalResult checkAndUpdateCssCdmaState(
    syna::torq_hw::NssTaskOp taskOp, const CssParams &cssParams, const CDmaParams &cdmaParams,
    bool &cssActive, bool &cdmaActive
) {
    if ((cdmaParams.start && (cssActive || cssParams.start)) || (cssParams.start && cdmaActive)) {
        return taskOp->emitError("NSS CDMA transfer cannot overlap an active CSS program");
    }
    if (cssParams.start) {
        cssActive = true;
    }
    if (cssParams.wait) {
        cssActive = false;
    }
    if (cdmaParams.start) {
        cdmaActive = true;
    }
    if (cdmaParams.wait) {
        cdmaActive = false;
    }
    return success();
}

static LogicalResult
toNssTask(syna::torq_hw::NssTaskOp taskOp, NssTask &task, bool &cssActive, bool &cdmaActive) {
    DmaParams dmaParams{};
    CssParams cssParams{};
    CDmaParams cdmaParams{};
    const int64_t sliceCount = TorqHw::get().getSliceCount();
    SmallVector<SliceParams> sparams(sliceCount, SliceParams{});

    for (auto &op : taskOp.getBody().front().getOperations()) {
        if (auto cfgOp = dyn_cast<syna::torq_hw::DmaInCfgOp>(op)) {

            if (!convert(cfgOp, task.dixr, task.dilw)) {
                return cfgOp->emitError("Failed to convert DmaInCfgOp");
            }
        }
        else if (isa<syna::torq_hw::DmaInStartOp>(op)) {
            dmaParams.xrStart = true;
        }
        else if (isa<syna::torq_hw::DmaInWaitOp>(op)) {
            dmaParams.xrWait = true;
        }
        else if (auto cfgOp = dyn_cast<syna::torq_hw::DmaOutCfgOp>(op)) {

            if (!convert(cfgOp, task.dolr, task.doxw)) {
                return cfgOp->emitError("Failed to convert DmaOutCfgOp");
            }
        }
        else if (isa<syna::torq_hw::DmaOutStartOp>(op)) {
            dmaParams.xwStart = true;
        }
        else if (isa<syna::torq_hw::DmaOutWaitOp>(op)) {
            dmaParams.xwWait = true;
        }
        else if (auto sStartOp = dyn_cast<syna::torq_hw::SliceStartOp>(op)) {

            auto sid = sStartOp.getId().getSExtValue();
            if (sid < 0 || sid >= sliceCount) {
                return sStartOp->emitError("SliceId >= slice count");
            }

            sparams[sid].start = true;

            if (clDisableAsyncSliceWait) {
                sparams[sid].wait = true;
            }

            auto maybeCfgAddr = sStartOp.getProgramAddress();

            if (!maybeCfgAddr) {
                return sStartOp->emitError("Missing program address");
            }

            sparams[sid].cfgAddr = maybeCfgAddr.value();
        }
        else if (auto sWaitOp = dyn_cast<syna::torq_hw::SliceWaitOp>(op)) {

            auto sid = sWaitOp.getId().getSExtValue();
            if (sid < 0 || sid >= sliceCount) {
                return sWaitOp->emitError("SliceId >= slice count");
            }
            if (!clDisableAsyncSliceWait) {
                sparams[sid].wait = true;
            }
        }
        else if (auto cssStartOp = dyn_cast<syna::torq_hw::CSSStartOp>(op)) {
            cssParams.start = true;

            auto maybeProgramAddress = cssStartOp.getProgramAddress();

            if (!maybeProgramAddress) {
                return cssStartOp->emitError("Missing CSS program address");
            }

            // FIXME: currently we support only CSS programs at address 0x0
            assert(maybeProgramAddress.value() == 0 && "CSS program address must be zero");

            cssParams.startAddr = maybeProgramAddress.value();

            auto maybeArgsAddressAddress = cssStartOp.getArgAddressesAddress();

            if (!maybeArgsAddressAddress) {
                return cssStartOp->emitError("Missing CSS args addresses address");
            }

            cssParams.mbx[0] = maybeArgsAddressAddress.value();
        }
        else if (auto cssWaitOp = dyn_cast<syna::torq_hw::CSSWaitOp>(op)) {
            cssParams.wait = true;
        }
        else if (auto cdmaStartOp = dyn_cast<syna::torq_hw::CDMAStartOp>(op)) {
            cdmaParams.start = true;

            if (!cdmaStartOp.getSrcAddress()) {
                return cdmaStartOp.emitError("Missing source address");
            }

            cdmaParams.srcAddr = cdmaStartOp.getSrcAddress().value();

            if (!cdmaStartOp.getDestAddress()) {
                return cdmaStartOp.emitError("Missing destination address");
            }

            cdmaParams.dstAddr = cdmaStartOp.getDestAddress().value();

            auto srcType = cdmaStartOp.getSrc().getType();
            cdmaParams.len = getEncodedDataSizeBytes(srcType);
        }
        else if (auto cdmaWaitOp = dyn_cast<syna::torq_hw::CDMAWaitOp>(op)) {
            cdmaParams.wait = true;
        }
        else {
            return op.emitError("Unsupported operation in NSS task");
        }
    }
    if (failed(checkAndUpdateCssCdmaState(taskOp, cssParams, cdmaParams, cssActive, cdmaActive))) {
        return failure();
    }

    task.setCssParams(cssParams);
    task.setCdmaParams(cdmaParams);
    dmaParams.mtuXr = clDmaInMtu;
    dmaParams.mtuXw = clDmaOutMtu;
    task.setDmaParams(dmaParams);
    for (int64_t i = 0; i < sliceCount; ++i)
        task.setSliceParams(i, sparams[i]);

    return success();
}

static LogicalResult processNssTask(
    DescGen &_npu, torq_hw::NssTaskOp nssTaskOp, int lramAddress, int xramAddress,
    size_t &remainingBlockSize, bool &cssActive, bool &cdmaActive
) {

    NssTask task;
    if (failed(toNssTask(nssTaskOp, task, cssActive, cdmaActive))) {
        return failure();
    }

    LLVM_DEBUG({
        llvm::dbgs() << llvm::formatv("*** NSS task ***\n");
        llvm::dbgs() << task.toLogStr() << "\n";
    });

    int size = task.compile(_npu.get(), lramAddress, xramAddress);

    if (size < 0) {
        // Task with negative length is an error
        return failure();
    }

    if (remainingBlockSize < size) {
        return nssTaskOp->emitOpError("NSS task overflows block size");
    }

    remainingBlockSize -= size;

    return success();
}

static LogicalResult compileInvocation(
    torq_hl::CreateInvocationOp createInvocationOp, SmallVector<int32_t> &blockSizes,
    SmallVector<int8_t> *code = nullptr, SmallVector<torq_addr_word_t> *addrWords = nullptr,
    bool isDispatchLast = false
) {

    auto programOp = createInvocationOp.getProgram().getDefiningOp<torq_hl::ProgramOp>();

    if (!programOp) {
        return createInvocationOp->emitOpError("program is not a torq_hl::ProgramOp");
    }

    auto maybeStartProgramOp = findStartProgramOp(createInvocationOp);

    if (failed(maybeStartProgramOp)) {
        return failure();
    }

    if (!createInvocationOp.getXramCodeAddress() || !createInvocationOp.getExecutorCodeAddress()) {
        return createInvocationOp->emitOpError("NSS program must have XRAM and LRAM code addresses"
        );
    }

    int64_t xramCodeAddress = *createInvocationOp.getXramCodeAddress();
    int64_t lramStartAddress = *createInvocationOp.getExecutorCodeAddress();

    if (programOp.getBody().getBlocks().empty()) {
        return programOp->emitOpError("NSS program must have at least one block");
    }

    auto maybeBlockSizes = programOp.getBlockSizes();

    if (!maybeBlockSizes) {
        return programOp->emitOpError("NSS program must have block sizes");
    }

    // the sizes the layout was computed with; the compile below shrinks each to what is used
    blockSizes.assign(maybeBlockSizes->begin(), maybeBlockSizes->end());

    auto blockOffsets = programOp.getBlockOffsets();

    DescGen _npu;

    std::string dump_path = "";

    if (!_npu.open(dump_path.c_str())) {
        return createInvocationOp->emitError("Failed to open DescGen for NSS compilation");
    }

    if (!_npu.nssBegin(lramStartAddress, xramCodeAddress)) {
        return failure();
    }

    int64_t nextLramAddress = AddressConstants::APPEND;
    int64_t nextXramAddress = AddressConstants::APPEND;
    bool cssActive = false;
    bool cdmaActive = false;

    for (auto [idx, block] : llvm::enumerate(programOp.getBody().getBlocks())) {

        size_t remainingBlockSize = blockSizes[idx];

        for (auto &nestedOp : block.getOperations()) {

            if (isa<torq_hl::ReturnOp, torq_hl::NextOp, torq_hl::GetBlockOp, memref::AllocOp,
                    memref::DeallocOp, memref::GetGlobalOp>(nestedOp)) {
                continue;
            }

            if (isDerivedMemRefOperation(&nestedOp)) {
                continue;
            }

            auto nssTaskOp = dyn_cast<torq_hw::NssTaskOp>(nestedOp);

            if (!nssTaskOp) {
                return nestedOp.emitOpError("not supported in a NSS program");
            }

            if (failed(processNssTask(
                    _npu, nssTaskOp, nextLramAddress, nextXramAddress, remainingBlockSize,
                    cssActive, cdmaActive
                ))) {
                return failure();
            }

            // always append after the first iteration
            nextLramAddress = AddressConstants::APPEND;
            nextXramAddress = AddressConstants::APPEND;
        }

        // find the next LRAM address for the block from the next op
        if (auto nextOp = dyn_cast<torq_hl::NextOp>(block.getTerminator())) {

            auto maybeLramAddress = nextOp.getLramAddress();

            if (!maybeLramAddress) {
                return nextOp.emitError() << "Missing next LRAM address";
            }

            nextLramAddress = maybeLramAddress.value();

            // find the next XRAM address
            nextXramAddress = xramCodeAddress + blockOffsets[idx + 1];

            // add the 4 bytes of the NEXT instruction that are not counted above
            remainingBlockSize -= 4;
        }

        // update the block size to the effective used size
        blockSizes[idx] = blockSizes[idx] - remainingBlockSize;
    }

    if (_npu.nssEnd() < 0) {
        return failure();
    }

    if (code) {
        if (failed(updateCode(_npu, xramCodeAddress, *code))) {
            return failure();
        }
        if (addrWords) {
            // Scan the assembled bitstream for address-carrying words and
            // translate the records to code-blob offsets; verify each one by
            // reading the blob word back. The scanner also enforces the
            // grammar the chain-link word relies on: the terminating wait with
            // last-command set (0xE) has to be the last word of its segment,
            // because the link word is placed directly after it.
            auto scanned = _npu.getAddrWords();
            if (!scanned) {
                return createInvocationOp.emitError()
                       << "malformed NSS CFG bitstream: " << _npu.addrWordsError();
            }
            for (auto &w : *scanned) {
                int64_t blobOffset = (int64_t)w.xram_addr - xramCodeAddress + w.offset_bytes;
                if (blobOffset < 0 || blobOffset + 4 > (int64_t)code->size()) {
                    return createInvocationOp.emitError(
                        "recorded address word outside the code blob"
                    );
                }
                uint32_t readback;
                memcpy(&readback, code->data() + blobOffset, 4);
                if (readback != w.value) {
                    return createInvocationOp.emitError(
                        "recorded address word mismatch in the code blob"
                    );
                }
                torq_addr_word_t rec = w;
                rec.xram_addr = 0;
                rec.offset_bytes = (uint32_t)blobOffset;
                addrWords->push_back(rec);
                LLVM_DEBUG(llvm::dbgs() << "addr word: blob+0x"
                                        << llvm::utohexstr((uint32_t)blobOffset) << " tag=" << w.tag
                                        << " value=0x" << llvm::utohexstr(w.value) << "\n";);
            }

            if (clEmitRelocations && !createInvocationOp->hasAttr(kNoChainStubAttr)) {
                // Append the reserved chain-link word right after the chain
                // terminator: the last block's DMA load carries it into LRAM
                // (measureBlockSizes reserved the tail unless the block had no
                // room for it, in which case the program is not chained), and
                // the engine never reads it while the terminator's
                // last-command bit is set. The dispatch-last program
                // additionally carries the cross-dispatch preload tail between
                // terminator and link.
                int64_t termOffset = -1;
                for (auto &w : *addrWords) {
                    if (w.tag != TORQ_AW_CHAIN_TERM) {
                        continue;
                    }
                    if (termOffset >= 0) {
                        return createInvocationOp.emitError(
                            "multiple NSS CFG chain terminators in one program"
                        );
                    }
                    termOffset = w.offset_bytes;
                }
                if (termOffset < 0) {
                    return createInvocationOp.emitError(
                        "NSS CFG chain terminator not found; cannot place the chain-link stub"
                    );
                }
                int64_t tailBytes = isDispatchLast ? kXdispTailBytes : 0;
                if (termOffset + 8 + tailBytes != (int64_t)code->size()) {
                    return createInvocationOp.emitError(
                        "NSS chain terminator is not at the end of the code blob"
                    );
                }
                if (isDispatchLast) {
                    uint32_t srcWordOffset, laddrWordOffset;
                    buildCrossDispatchPreloadTail(
                        code->data() + termOffset + 4, HwInfo::nss_max_program_size, srcWordOffset,
                        laddrWordOffset
                    );
                    addrWords->push_back(
                        {0, (uint32_t)(termOffset + 4 + srcWordOffset), TORQ_AW_XDISP_SRC, 0}
                    );
                    addrWords->push_back(
                        {0, (uint32_t)(termOffset + 4 + laddrWordOffset), TORQ_AW_XDISP_LADDR, 0}
                    );
                }
                uint32_t stub = 0x70000000; // link word, placeholder target 0
                memcpy(code->data() + termOffset + 4 + tailBytes, &stub, 4);
                addrWords->push_back(
                    {0, (uint32_t)(termOffset + 4 + tailBytes), TORQ_AW_CHAIN_LINK, stub}
                );
            }
        }
    }

    _npu.close();

    return success();
}

static SmallVector<OpOperand *> appendGetBlockOpsUses(torq_hl::GetBlockOp getBlockOp) {

    SmallVector<OpOperand *> getBlockOpsUses;
    SmallVector<Value> worklist;

    worklist.push_back(getBlockOp.getResult());

    while (!worklist.empty()) {

        auto currentValue = worklist.pop_back_val();

        for (auto &use : currentValue.getUses()) {
            if (auto nextOp = dyn_cast<torq_hl::NextOp>(use.getOwner())) {
                int argIndex =
                    use.getOperandNumber() - nextOp.getArguments().getBeginOperandIndex();
                auto nextBlockArg = nextOp.getSuccessor()->getArgument(argIndex);
                worklist.push_back(nextBlockArg);
            }
            else {
                getBlockOpsUses.push_back(&use);
            }
        }
    }

    return getBlockOpsUses;
}

static FailureOr<SmallVector<std::pair<torq_hl::GetBlockOp, SmallVector<OpOperand *>>>>
findGetBlockOpsUses(torq_hl::CreateInvocationOp createInvocationOp) {

    SmallVector<Value> worklist;
    SmallVector<std::pair<torq_hl::GetBlockOp, SmallVector<OpOperand *>>> getBlockOpsUses;

    worklist.push_back(createInvocationOp.getInvocation());

    while (!worklist.empty()) {

        auto currentValue = worklist.pop_back_val();

        for (auto &use : currentValue.getUses()) {

            // if it's a start program op, we need to track all the uses inside the program
            if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(use.getOwner())) {

                int argIndex = use.getOperandNumber() - startOp.getArgs().getBeginOperandIndex();

                // skip uses that are not arguments of the start op
                if (startOp.getArgs().getBeginOperandIndex() > use.getOperandNumber() ||
                    argIndex >= startOp.getArgs().size()) {
                    continue;
                }

                auto otherCreateInvocation =
                    startOp.getInvocation().getDefiningOp<torq_hl::CreateInvocationOp>();

                if (!otherCreateInvocation) {
                    continue;
                }

                auto otherProgramOp =
                    otherCreateInvocation.getProgram().getDefiningOp<torq_hl::ProgramOp>();

                if (!otherProgramOp) {
                    continue;
                }

                worklist.push_back(otherProgramOp.getBody().getArgument(argIndex));
            }

            // if it is a next op, we need to track all the uses inside the next block
            else if (auto nextOp = dyn_cast<torq_hl::NextOp>(use.getOwner())) {

                int argIndex =
                    use.getOperandNumber() - nextOp.getArguments().getBeginOperandIndex();

                auto nextBlockArg = nextOp.getSuccessor()->getArgument(argIndex);

                worklist.push_back(nextBlockArg);
            }

            // if the use is a get_block op, we find all the uses
            else if (auto getBlockOp = dyn_cast<torq_hl::GetBlockOp>(use.getOwner())) {
                getBlockOpsUses.push_back(
                    std::make_pair(getBlockOp, appendGetBlockOpsUses(getBlockOp))
                );
            }
            else if (isa<torq_hl::WaitProgramOp>(use.getOwner())) {
                continue;
            }
            else {
                return use.getOwner()->emitOpError("Unsupported usage of NSS invocation");
            }
        }
    }

    return getBlockOpsUses;
}

LogicalResult updateGetBlockOperations(torq_hl::CreateInvocationOp createInvocationOp) {

    // find all places where the invocation is used as input to a get_block op
    auto maybeGetBlockOps = findGetBlockOpsUses(createInvocationOp);

    if (failed(maybeGetBlockOps)) {
        return failure();
    }

    OpBuilder builder(createInvocationOp);

    auto programOp = createInvocationOp.getProgram().getDefiningOp<torq_hl::ProgramOp>();
    auto blockSizes = programOp.getBlockSizes().value();
    auto blockOffsets = programOp.getBlockOffsets();

    for (auto [getBlockOp, uses] : *maybeGetBlockOps) {

        int blockIndex = getBlockOp.getBlockIndex().getSExtValue();

        if (blockIndex < 0 || static_cast<size_t>(blockIndex) >= blockSizes.size()) {
            return getBlockOp->emitOpError("Block index out of range");
        }

        auto codeSectionType =
            MemRefType::get({static_cast<int64_t>(blockSizes[blockIndex])}, builder.getI8Type());

        getBlockOp.getResult().setType(codeSectionType);

        for (auto use : uses) {
            if (auto hostCopyOp = dyn_cast<torq_hl::HostCopyOp>(use->getOwner())) {

                if (use->getOperandNumber() != hostCopyOp.getInputMutable().getOperandNumber()) {
                    return hostCopyOp->emitOpError("Unsupported usage of get block result");
                }

                builder.setInsertionPoint(hostCopyOp);

                // create a subview of the destination with the correct size where to copy the code
                auto subviewOp = memref::SubViewOp::create(
                    builder, hostCopyOp.getLoc(), hostCopyOp.getOutput(), SmallVector<int64_t>{0},
                    SmallVector<int64_t>{blockSizes[blockIndex]}, SmallVector<int64_t>{1}
                );

                // we need to manually set the address on the subview because the pass that
                // sets it was already executed
                auto maybeLramAddress = getAddress(hostCopyOp.getOutput());
                if (!maybeLramAddress) {
                    return hostCopyOp->emitOpError("Missing LRAM address on host copy output");
                }
                setLramAddress(subviewOp, maybeLramAddress.value());

                // update the destination of the host copy to be the subview and set the element
                // size
                hostCopyOp.getOutputMutable().set(subviewOp);
                hostCopyOp.setElementSizeBytes(blockSizes[blockIndex]);
            }
            else if (auto dmaInCfg = dyn_cast<torq_hw::DmaInCfgOp>(use->getOwner())) {

                builder.setInsertionPoint(dmaInCfg->getParentOp());

                // create a subview of the destination with the correct size where to copy the code
                auto subviewOp = memref::SubViewOp::create(
                    builder, dmaInCfg.getLoc(), dmaInCfg.getWrite(), SmallVector<int64_t>{0},
                    SmallVector<int64_t>{blockSizes[blockIndex]}, SmallVector<int64_t>{1}
                );

                // update the write buffer of the dma in cfg to be the subview and set the address
                // and size
                dmaInCfg.getWriteMutable().set(subviewOp);

                SmallVector<torq_hw::DmaDimAttr> dims = {torq_hw::DmaDimAttr::get(
                    dmaInCfg.getContext(), static_cast<int32_t>(blockSizes[blockIndex]), 1
                )};
                auto ndl = torq_hw::DmaNdlAttr::get(dmaInCfg.getContext(), dims);
                dmaInCfg.setReadNdlAttr(ndl);
                dmaInCfg.setWriteNdlAttr(ndl);

                dmaInCfg.setReadAddress(
                    *createInvocationOp.getXramCodeAddress() + blockOffsets[blockIndex]
                );
            }
            else {
                return use->getOwner()->emitOpError("Unsupported usage of get block result");
            }
        }
    }

    return success();
}

// Resolve only the XRAM read addresses of the DMA configs that load the
// invocation's code blocks. This is what the size-measuring compile needs to
// serialize the programs; the full resolution (result types, destination subviews,
// NDLs) happens exactly once, with the final addresses, in updateGetBlockOperations.
LogicalResult resolveGetBlockReadAddresses(torq_hl::CreateInvocationOp createInvocationOp) {

    auto maybeGetBlockOps = findGetBlockOpsUses(createInvocationOp);

    if (failed(maybeGetBlockOps)) {
        return failure();
    }

    auto programOp = createInvocationOp.getProgram().getDefiningOp<torq_hl::ProgramOp>();
    int64_t xramCodeAddress = *createInvocationOp.getXramCodeAddress();
    auto blockOffsets = programOp.getBlockOffsets();
    auto blockCount = blockOffsets.size() - 1;

    for (auto [getBlockOp, uses] : *maybeGetBlockOps) {

        int blockIndex = getBlockOp.getBlockIndex().getSExtValue();

        if (blockIndex < 0 || static_cast<size_t>(blockIndex) >= blockCount) {
            return getBlockOp->emitOpError("Block index out of range");
        }

        for (auto use : uses) {
            if (auto dmaInCfg = dyn_cast<torq_hw::DmaInCfgOp>(use->getOwner())) {
                dmaInCfg.setReadAddress(xramCodeAddress + blockOffsets[blockIndex]);
            }
        }
    }

    return success();
}

LogicalResult
measureBlockSizes(torq_hl::CreateInvocationOp createInvocationOp, bool isDispatchLast) {

    SmallVector<int32_t> blockSizes;

    // compile the program to determine the actual used sizes (this updates blockSizes)
    if (failed(compileInvocation(createInvocationOp, blockSizes, nullptr, nullptr, isDispatchLast)
        )) {
        return failure();
    }

    for (auto blockSize : blockSizes) {
        assert(blockSize % 4 == 0 && "Unexpected non-aligned block size");
    }

    if (clEmitRelocations && !createInvocationOp->hasAttr(kNoChainStubAttr)) {
        // the chain-link word is appended compiler-side after the chain
        // terminator, so it is not covered by the per-task accounting;
        // reserve its room on the final block (it rides into LRAM with the
        // last block's DMA load). The dispatch-last program additionally
        // carries the cross-dispatch preload tail.
        int64_t tailBytes = kChainStubTailBytes + (isDispatchLast ? kXdispTailBytes : 0);
        if (blockSizes.back() + tailBytes <= (int32_t)HwInfo::nss_max_program_size) {
            blockSizes.back() += tailBytes;
        }
        else {
            // No room for the link word and the dispatch tail: leave the
            // program unchained rather than reject a model that fits the slot
            // without them. Its code is recompiled below without the tails,
            // and the serializer marks no boundary where there is no link word.
            createInvocationOp->setAttr(
                kNoChainStubAttr, UnitAttr::get(createInvocationOp.getContext())
            );
            createInvocationOp->emitWarning()
                << "NSS program's last block leaves no room for the chain-link word in the "
                   "LRAM code slot; the program will not be chained";
        }
    }

    createInvocationOp.getProgram().getDefiningOp<torq_hl::ProgramOp>().setBlockSizes(blockSizes);

    return success();
}

static LogicalResult
createDescriptors(torq_hl::CreateInvocationOp createInvocationOp, bool isDispatchLast) {

    auto programOp = createInvocationOp.getProgram().getDefiningOp<torq_hl::ProgramOp>();

    int64_t totalSize = programOp.getBlockOffsets().back();

    SmallVector<int32_t> blockSizes;
    SmallVector<int8_t> code(totalSize, 0);
    SmallVector<torq_addr_word_t> addrWords;

    // compile the invocation to get the bitstream
    if (failed(compileInvocation(createInvocationOp, blockSizes, &code, &addrWords, isDispatchLast)
        )) {
        return failure();
    }

    LLVM_DEBUG({
        llvm::dbgs() << "*** " << createInvocationOp.getName() << ": " << addrWords.size()
                     << " XRAM address words recorded\n";
        for (auto &w : addrWords) {
            llvm::dbgs() << "    blob+0x" << llvm::utohexstr(w.offset_bytes) << " tag=" << w.tag
                         << " value=0x" << llvm::utohexstr(w.value) << "\n";
        }
    });

    IRRewriter rewriter(createInvocationOp);

    auto jobId = createInvocationOp->getAttr("torq-job-id");

    // The blocks are packed contiguously in XRAM, so the whole program forms a
    // single code section starting at the first block.
    auto codeSectionType = MemRefType::get({totalSize}, rewriter.getI8Type());

    auto descriptorOp = torq_hl::DescriptorOp::create(
        rewriter, createInvocationOp.getLoc(),
        TypeRange{createInvocationOp.getInvocation().getType(), codeSectionType},
        createInvocationOp.getNameAttr(), rewriter.getIndexAttr(0), createInvocationOp.getProgram(),
        createInvocationOp.getExecutorCodeAddressAttr(),
        createInvocationOp.getXramCodeAddressAttr(), rewriter.getDenseI8ArrayAttr(code)
    );

    descriptorOp->setAttr("torq-job-id", jobId);

    // Attach the recorded XRAM address words (blob offset, tag, baked value)
    // so the serializer can emit relocation records for them.
    if (!addrWords.empty()) {
        SmallVector<Attribute> words;
        words.reserve(addrWords.size());
        for (auto &w : addrWords) {
            words.push_back(torq_hl::AddrWordAttr::get(
                createInvocationOp.getContext(), w.offset_bytes, w.tag, w.value
            ));
        }
        descriptorOp->setAttr("torq_addr_words", rewriter.getArrayAttr(words));
    }

    rewriter.replaceAllUsesWith(createInvocationOp.getInvocation(), descriptorOp.getInvocation());
    rewriter.eraseOp(createInvocationOp);

    return success();
}

namespace {

void CompileNSSInvocationsPass::runOnOperation() {
    auto funcOp = getOperation();

    // find all NSS invocation
    SmallVector<torq_hl::CreateInvocationOp> invocationOps;
    for (auto createInvocationOp : funcOp.getFunctionBody().getOps<torq_hl::CreateInvocationOp>()) {
        if (createInvocationOp.getInvocation().getType().getExecutor() == torq_hl::Executor::NSS) {
            invocationOps.push_back(createInvocationOp);
        }
    }

    for (auto createInvocationOp : invocationOps) {
        // the dispatch-last program (IR order is execution order, so it is
        // the last NSS invocation) carries the cross-dispatch preload tail
        // on its chain end
        bool isDispatchLast = createInvocationOp == invocationOps.back();
        if (failed(createDescriptors(createInvocationOp, isDispatchLast))) {
            signalPassFailure();
            return;
        }
    }
}

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>> createCompileNSSInvocationsPass() {
    return std::make_unique<CompileNSSInvocationsPass>();
}

} // namespace mlir::syna::torq
