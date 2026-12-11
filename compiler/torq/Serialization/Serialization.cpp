// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "Serialization.h"

#include "DescGen.h"

#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/InvocationUtils.h"
#include "torq/Utils/MemoryUtils.h"
#include "torq/Utils/TorqHw.h"
#include "torq/Utils/TorqUtils.h"

#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq_executable_def_builder.h"

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Utils/FlatbufferUtils.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/APInt.h"
#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FormatVariadic.h"

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <memory>
#include <sstream>

using namespace std;
using namespace mlir::syna::torq_hw;

#define DEBUG_TYPE "torq-serialization"

namespace mlir::syna::torq {

// Kept to generate HW test vectors: disables the asynchronous slice wait so the
// emitted NSS program inserts an explicit wait after each slice start. Shared with
// CompileNSSInvocationsPass, which reads the same flag to decide wait emission.
llvm::cl::opt<bool> clDisableAsyncSliceWait(
    "torq-disable-async-slice-wait", llvm::cl::desc("Disable Asynchronous Slice Wait"),
    llvm::cl::init(false)
);

static llvm::cl::opt<bool> clEnableBufferDebugInfo(
    "torq-enable-buffer-debug-info", llvm::cl::desc("Add buffer debug information to the model"),
    llvm::cl::init(false)
);

// Emit relocation metadata: every XRAM address word inside NSS CFG
// blobs is poisoned (0xDEAD0000|offset) and recorded in the relocation table
// so the runtime can patch it at load/record time.
llvm::cl::opt<bool> clEmitRelocations(
    "torq-emit-relocations", llvm::cl::desc("Emit relocation records for XRAM address words"),
    llvm::cl::init(true)
);

// Poison pattern written into every relocation-covered word (an
// unpatched word must fault loudly, not silently hold a stale address).
static constexpr uint32_t kRelocPoisonBase = 0xDEAD0000;

// LRAM-carrying words live in 24-bit low fields; the poison for them keeps
// the top byte (command bits) intact and stays beyond any real LRAM offset.
static constexpr uint32_t kLramAddrMask = 0x00FFFFFF;
static constexpr uint32_t kRelocPoisonLram = 0xDEAD00;

// The LRAM slot a program's chain leaves free for the next program: the two
// slots alternate block by block, so the free slot is the entry slot plus the
// program's block count, modulo the two slots.
static uint32_t freeLramSlot(uint32_t entrySlot, size_t blockCount) {
    const uint32_t stride = (uint32_t)HwInfo::nss_max_program_size;
    return ((entrySlot / stride + (uint32_t)blockCount) % 2) * stride;
}

// i2/i4 bit-packed (4/2 per byte). Keep in sync with getStorageBitWidth.
static bool shouldPackSubByteIntegerBitWidth(int64_t bitWidth) {
    return bitWidth == 4 || bitWidth == 2;
}

static int64_t computePackedSubByteIntegerSize(int64_t elementCount, int64_t bitWidth) {
    return (elementCount * bitWidth + 7) / 8;
}

static void packSubByteIntegerValue(
    uint64_t value, int64_t elementIndex, int64_t bitWidth, SmallVectorImpl<uint8_t> &dataVec
) {
    // Keep only the low bits that belong to this element type.
    value &= (uint64_t{1} << bitWidth) - 1;

    // Pack elements consecutively in little-bit order. For i4, element 0 uses
    // bits [0..3], element 1 uses bits [4..7], element 2 starts the next byte.
    int64_t bitOffset = elementIndex * bitWidth;
    for (int64_t bit = 0; bit < bitWidth; ++bit) {
        if ((value >> bit) & 1) {
            // Convert the packed bit position into a byte index and bit index.
            int64_t packedBitOffset = bitOffset + bit;
            dataVec[packedBitOffset / 8] |= static_cast<uint8_t>(1u << (packedBitOffset % 8));
        }
    }
}

/// TorqHW serialization class
class Serializer {
  public:
    Serializer(iree_compiler::FlatbufferBuilder &builder);

    // Serializes the dispatch functions of an executable, one entry point each, in export
    // ordinal order.
    LogicalResult serialize(ArrayRef<func::FuncOp> funcOps);

  private:
    // Serializes the sections of `funcOp` that are not module globals.
    LogicalResult serializeSections(func::FuncOp funcOp);

    // The schedule of one entry point
    struct EntryPointRefs {
        flatbuffers_vec_ref_t bindings, actions, buffersDebugInfo, relocations = 0;
        flatbuffers_vec_ref_t chainBoundaries = 0;
        flatbuffers_uint8_vec_ref_t hostCode;
    };
    FailureOr<EntryPointRefs> serializeEntryPoint(func::FuncOp funcOp);

    LogicalResult addSegment(uint32_t xramAddress, mlir::DenseTypedElementsAttr data, bool isCode);

    LogicalResult addUninitializedSegment(uint32_t xramAddress, int size);

    FailureOr<flatbuffers_vec_ref_t> serializeRuntimeProgram(FunctionOpInterface funcOp);

    LogicalResult serializeInvocation(torq_hl::CreateInvocationOp &op);

    LogicalResult serializeDescriptor(torq_hl::DescriptorOp op);

    LogicalResult serializeCssInvocation(torq_hl::CreateInvocationOp &op);

    LogicalResult serializeProgramCode(torq_hl::ProgramCodeOp op);

    LogicalResult serializeHostInvocation(torq_hl::CreateInvocationOp &op);

    FailureOr<flatbuffers_uint8_vec_ref_t> serializeHostCode(func::FuncOp funcOp);

    // Resolve all pending relocations (once every segment/binding/alloc range
    // is known) and append the relocation table entries. Fails loudly when a
    // baked address matches no known range.
    LogicalResult resolveRelocations();

    LogicalResult processConstOp(torq_hl::ConstOp &op);

    LogicalResult processGlobalOp(memref::GlobalOp &globalOp);

    flatbuffers_uint32_vec_ref_t createUI32Vector(std::optional<ArrayRef<int64_t>> vec);

    flatbuffers_uint64_vec_ref_t createUI64Vector(std::optional<ArrayRef<int64_t>> vec);

    iree_hal_torq_BufferDebugInfo_ref_t createBufferDebugInfo(
        int64_t bufferId, uint64_t allocationAction, uint64_t lastUseAction,
        uint64_t deallocationAction, TypedValue<MemRefType> buffer
    );

    flatbuffers_vec_ref_t createBuffersDebugInfoVector(mlir::FunctionOpInterface funcOp);

    iree_compiler::FlatbufferBuilder &_builder;
    SmallVector<iree_hal_torq_Segment_ref_t> _segments;
    AddressResolver _addressResolver;

    // relocation emission state (active only with
    // --torq-emit-relocations):
    // parallel to _segments: (xram_address, size) of each emitted segment
    SmallVector<std::pair<uint32_t, uint32_t>> _segmentRanges;
    // XRAM addresses of the initialized globals already emitted: AssignAddresses gives identical
    // constants one address, and their globals (one per type) are stored once
    DenseSet<uint32_t> _emittedGlobalAddresses;
    // a relocation whose target is resolved once all ranges are known
    struct PendingRelocation {
        uint32_t sectionIndex; // segment the patched word lives in
        uint32_t byteOffset;   // word offset within that segment's data
        uint32_t value;        // baked address the compiler wrote there
    };
    // per NSS descriptor: blob offsets of its chain terminator (the word
    // carrying last_cmd) and its reserved chain-link word right after it.
    // On the dispatch-last program the chain end also carries the
    // cross-dispatch preload tail: xdispSrcOffset is the DMA_XR source word
    // (the successor's code section, resolved at stitch time) and
    // xdispLaddrOffset is the DMA_XR laddr word (the free slot, resolved
    // here to its baked base)
    struct ChainStubInfo {
        uint32_t sectionIndex = 0;
        uint32_t terminatorOffset = 0;
        uint32_t linkOffset = 0;
        int64_t xdispSrcOffset = -1;
        int64_t xdispLaddrOffset = -1;
    };
    // the relocations and NSS chaining state of one entry point
    struct EntryRelocations {
        SmallVector<PendingRelocation> pending;
        SmallVector<iree_hal_torq_Relocation_ref_t> resolved;
        // MapVector: stub relocations are emitted in iteration order, which must
        // be deterministic across processes — pointer-keyed DenseMap order is not
        llvm::MapVector<Operation *, ChainStubInfo> chainStubs;
        // program K -> entry slot of the program started right after K's wait,
        // filled during the action-list walk (program K's chain-link target)
        llvm::DenseMap<Operation *, uint32_t> chainLinkTargets;
        // chainable boundaries found while serializing the action list
        SmallVector<iree_hal_torq_ChainBoundary_ref_t> chainBoundaries;
        // program K -> the invocations it carries as start_program args, i.e. the
        // programs it loads into its free LRAM slot (filled during the walk)
        llvm::DenseMap<Operation *, SmallVector<Operation *>> preloadedPrograms;
    };
    // per entry point, and the one being serialized
    std::vector<EntryRelocations> _entryRelocations;
    EntryRelocations *_entry = nullptr;
    // (binding vector position, xram address, size) for target resolution
    SmallVector<std::tuple<uint32_t, uint32_t, uint32_t>> _bindingRanges;
    // (alloc id, xram address, size) for target resolution
    SmallVector<std::tuple<uint32_t, uint32_t, uint32_t>> _allocRanges;

    int _nssBlockSize = 0;
    int _nssProgramCount = 0;

    template <typename T>
    LogicalResult createISegment(
        DenseTypedElementsAttr &data, iree_compiler::FlatbufferBuilder &builder,
        flatbuffers_uint8_vec_ref_t &dataRef, int32_t xramAddress
    ) {

        auto bitWidth = data.getType().getElementTypeBitWidth();
        auto value = data.getSplatValue<IntegerAttr>();
        int byteWidth = torq::div_ceil(bitWidth, 8);
        SmallVector<T> dataVec(data.getNumElements(), value.getInt());
        dataRef = flatbuffers_uint8_vec_create(
            builder, (const uint8_t *)dataVec.data(), data.getNumElements() * byteWidth
        );
        return success();
    }

    LogicalResult createPackedSubByteIntegerSegment(
        DenseTypedElementsAttr &data, iree_compiler::FlatbufferBuilder &builder,
        flatbuffers_uint8_vec_ref_t &dataRef, int32_t xramAddress
    ) {
        auto numElements = data.getNumElements();
        auto bitWidth = data.getType().getElementTypeBitWidth();
        if (bitWidth <= 0 || bitWidth >= 8) {
            return failure();
        }

        auto dataSize = computePackedSubByteIntegerSize(numElements, bitWidth);

        SmallVector<uint8_t> dataVec(dataSize, 0);

        if (data.isSplat()) {
            auto value = data.getSplatValue<IntegerAttr>().getValue().getZExtValue();
            for (int64_t i = 0; i < numElements; ++i) {
                packSubByteIntegerValue(value, i, bitWidth, dataVec);
            }
        }
        else if (auto resourceAttr =
                     dyn_cast<detail::DenseResourceElementsAttrBase<int8_t>>(data)) {
            auto maybeValues = resourceAttr.tryGetAsArrayRef();
            if (!maybeValues || static_cast<int64_t>(maybeValues->size()) != numElements) {
                return failure();
            }

            int64_t i = 0;
            for (int8_t value : *maybeValues) {
                packSubByteIntegerValue(static_cast<uint8_t>(value), i++, bitWidth, dataVec);
            }
        }
        else {
            int64_t i = 0;
            for (APInt value : data.getValues<APInt>()) {
                if (i >= numElements) {
                    return failure();
                }
                packSubByteIntegerValue(value.getZExtValue(), i++, bitWidth, dataVec);
            }
            if (i != numElements) {
                return failure();
            }
        }

        dataRef = flatbuffers_uint8_vec_create(builder, dataVec.data(), dataVec.size());
        return success();
    }

    template <typename T>
    LogicalResult createFSegment(
        DenseTypedElementsAttr &data, iree_compiler::FlatbufferBuilder &builder,
        flatbuffers_uint8_vec_ref_t &dataRef, int32_t xramAddress
    ) {
        int dtypeSize = sizeof(T);
        auto totalSize = dtypeSize * data.size();
        T value = static_cast<T>(data.getSplatValue<APFloat>().bitcastToAPInt().getZExtValue());
        vector<T> dataVec(totalSize);
        std::fill(dataVec.begin(), dataVec.end(), value);
        dataRef = flatbuffers_uint8_vec_create(builder, (const uint8_t *)dataVec.data(), totalSize);
        return success();
    }
};

static auto getDispatchName(Operation *moduleOp) {
    SmallVector<mlir::iree_compiler::IREE::HAL::ExecutableExportOp> exportOps =
        llvm::to_vector(moduleOp
                            ->getParentOfType<mlir::iree_compiler::IREE::HAL::ExecutableVariantOp>()
                            .getOps<mlir::iree_compiler::IREE::HAL::ExecutableExportOp>());
    return exportOps.front().getName().str();
}

LogicalResult serializeTorqHW(mlir::ModuleOp moduleOp, DenseIntElementsAttr &binaryAttr) {

    auto dispatchName = getDispatchName(moduleOp);

    if (clDisableAsyncSliceWait) {
        llvm::dbgs() << "\n***** Asynchronous Slice Wait is disabled *****\n\n";
    }

    LLVM_DEBUG({ llvm::dbgs() << "****** " << dispatchName << " ******\n"; });

    iree_compiler::FlatbufferBuilder builder;

    Serializer serializer(builder);

    auto funcOps = getDispatchFunctions(moduleOp);

    if (failed(funcOps)) {
        return failure();
    }

    // the fixed-address format has no entry points
    if (funcOps->size() > 1 && !clEmitRelocations) {
        return moduleOp.emitError("an executable with several exports cannot be emitted with "
                                  "--torq-emit-relocations=false");
    }

    if (failed(serializer.serialize(*funcOps)))
        return failure();

    binaryAttr = builder.getBufferAttr(moduleOp.getContext());

    return success();
}

Serializer::Serializer(iree_compiler::FlatbufferBuilder &builder) : _builder(builder) {}

LogicalResult Serializer::processGlobalOp(memref::GlobalOp &globalOp) {

    auto maybeXramAddress = getXramAddress(globalOp.getOperation());

    // if there is no xram address we don't need to serialize this global,
    // for the moment LRAM/DTCM/ITCM buffers are not described in the model file
    // (except in the debug information)
    if (!maybeXramAddress) {
        return success();
    }

    auto xramAddress = maybeXramAddress.value();

    if (globalOp.isUninitialized()) {
        return addUninitializedSegment(xramAddress, getEncodedTotalSizeBytes(globalOp.getType()));
    }
    else {

        auto maybeData = globalOp.getInitialValue();

        if (!maybeData) {
            return globalOp.emitError("Global is initialized but has no initial value");
        }

        if (!_emittedGlobalAddresses.insert(xramAddress).second)
            return success();

        return addSegment(xramAddress, cast<DenseTypedElementsAttr>(*maybeData), false);
    }
}

LogicalResult Serializer::serializeInvocation(torq_hl::CreateInvocationOp &createInvocationOp) {

    switch (createInvocationOp.getProgram().getType().getExecutor()) {
    case torq_hl::Executor::CSS:
        return serializeCssInvocation(createInvocationOp);
    case torq_hl::Executor::Host:
        return serializeHostInvocation(createInvocationOp);
    default:
        return createInvocationOp->emitOpError("unsupported executor type for invocation");
    }
}

LogicalResult
Serializer::addSegment(uint32_t xramAddress, mlir::DenseTypedElementsAttr data, bool isCode) {

    if (data.isSplat()) {

        flatbuffers_uint8_vec_ref_t dataRef;

        auto elementType = data.getElementType();
        auto bitWidth = data.getType().getElementTypeBitWidth();
        if (elementType.isInteger()) {
            // This only triggers for i4
            if (shouldPackSubByteIntegerBitWidth(bitWidth)) {
                if (createPackedSubByteIntegerSegment(data, _builder, dataRef, xramAddress)
                        .failed()) {
                    return failure();
                }
            }
            // Todo: integrate i1 into previous case.
            else if (bitWidth == 1 || bitWidth == 8) {
                if (createISegment<uint8_t>(data, _builder, dataRef, xramAddress).failed()) {
                    return failure();
                }
            }
            else if (bitWidth == 16) {
                if (createISegment<uint16_t>(data, _builder, dataRef, xramAddress).failed()) {
                    return failure();
                }
            }
            else if (bitWidth == 32) {
                if (createISegment<uint32_t>(data, _builder, dataRef, xramAddress).failed()) {
                    return failure();
                }
            }
            else if (bitWidth == 64) {
                if (createISegment<uint64_t>(data, _builder, dataRef, xramAddress).failed()) {
                    return failure();
                }
            }
            else {
                llvm::errs() << "Unsupported bit width: " << bitWidth << "\n";
                return failure();
            }
        }
        else if (elementType.isBF16()) {
            if (createFSegment<uint16_t>(data, _builder, dataRef, xramAddress)
                    .failed()) { // Create FSegment with 2 byte data
                return failure();
            }
        }
        else if (elementType.isF32()) {
            if (createFSegment<uint32_t>(data, _builder, dataRef, xramAddress)
                    .failed()) { // Create FSegment with 4 bytes data
                return failure();
            }
        }
        else {
            llvm::errs() << "Unsupported data type\n";
            return failure();
        }

        // NOTE: torq::div_ceil() returns int32_t type which might overflow when we have a huge
        // tensor. We should switch to llvm::divideCeil() which returns int64_t
        auto dataSize = shouldPackSubByteIntegerBitWidth(bitWidth)
                            ? computePackedSubByteIntegerSize(data.getNumElements(), bitWidth)
                            : torq::div_ceil(bitWidth, 8) * data.getNumElements();

        _segments.push_back(iree_hal_torq_Segment_create(
            _builder, xramAddress, dataSize, dataRef,
            isCode ? iree_hal_torq_SectionKind_Relocatable : iree_hal_torq_SectionKind_ReadOnly
        ));
        _segmentRanges.emplace_back(xramAddress, dataSize);

        return success();
    }
    else {

        auto bitWidth = data.getType().getElementTypeBitWidth();
        if (!isCode && data.getElementType().isInteger() &&
            shouldPackSubByteIntegerBitWidth(bitWidth)) {
            flatbuffers_uint8_vec_ref_t dataRef;
            if (failed(createPackedSubByteIntegerSegment(data, _builder, dataRef, xramAddress))) {
                return failure();
            }

            auto size = computePackedSubByteIntegerSize(data.getNumElements(), bitWidth);

            _segments.push_back(iree_hal_torq_Segment_create(
                _builder, xramAddress, size, dataRef, iree_hal_torq_SectionKind_ReadOnly
            ));
            _segmentRanges.emplace_back(xramAddress, size);
            return success();
        }

        auto size = data.getRawData().size();

        auto dataRef =
            flatbuffers_uint8_vec_create(_builder, (const uint8_t *)data.getRawData().data(), size);

        _segments.push_back(iree_hal_torq_Segment_create(
            _builder, xramAddress, size, dataRef,
            isCode ? iree_hal_torq_SectionKind_Relocatable : iree_hal_torq_SectionKind_ReadOnly
        ));
        _segmentRanges.emplace_back(xramAddress, size);

        return success();
    }
}

LogicalResult Serializer::addUninitializedSegment(uint32_t xramAddress, int size) {

    if (iree_hal_torq_Segment_start(_builder) ||
        iree_hal_torq_Segment_xram_address_add(_builder, xramAddress) ||
        iree_hal_torq_Segment_size_add(_builder, size) ||
        iree_hal_torq_Segment_kind_add(_builder, iree_hal_torq_SectionKind_Uninitialized)) {
        return failure();
    }

    auto segmentRef = iree_hal_torq_Segment_end(_builder);

    _segments.push_back(segmentRef);
    _segmentRanges.emplace_back(xramAddress, size);

    return success();
}

// Serialize the program binary into XRAM once per program. The code section is
// shared across all invocations via torq_hl.program_code, so the binary is
// emitted here rather than per invocation. See
// synaptics-torq/torq-compiler-dev#1615.
LogicalResult Serializer::serializeProgramCode(torq_hl::ProgramCodeOp programCodeOp) {

    auto cssProgram = programCodeOp.getProgram().getDefiningOp<torq_hl::ImportProgramOp>();

    if (!cssProgram) {
        return programCodeOp->emitOpError("program is not a torq_hl::ImportProgramOp");
    }

    auto cssExecutable =
        SymbolTable::lookupNearestSymbolFrom<iree_compiler::IREE::HAL::ExecutableOp>(
            cssProgram, cssProgram.getNameAttr()
        );

    if (!cssExecutable) {
        return cssProgram.emitError() << "CSS executable not found:" << cssProgram.getName();
    }

    auto executableBinaryOp =
        SymbolTable::lookupNearestSymbolFrom<iree_compiler::IREE::HAL::ExecutableBinaryOp>(
            cssExecutable, StringAttr::get(cssProgram.getContext(), "code")
        );

    if (!executableBinaryOp) {
        return cssExecutable.emitError()
               << "Executable binary css_task in " << cssExecutable.getName() << " not found";
    }

    auto xramAddress = getXramAddress(programCodeOp.getCode());

    if (!xramAddress) {
        return programCodeOp.emitError() << "Missing xram address for program code";
    }

    auto text = executableBinaryOp.getData();

    auto textAttr = dyn_cast<DenseTypedElementsAttr>(text);
    if (!textAttr) {
        return programCodeOp.emitError() << "CSS text is not a DenseElementsAttr";
    }

    // The program_code memref type is derived from the binary at lowering time and
    // drives the XRAM reservation; make sure the binary we serialize here still
    // matches it, so a recompiled/resized binary can never overrun its reservation.
    auto codeType = mlir::cast<ShapedType>(programCodeOp.getCode().getType());
    int64_t reservedBytes = getEncodedTotalSizeBytes(codeType);
    int64_t actualBytes = textAttr.getRawData().size();
    if (reservedBytes != actualBytes) {
        return programCodeOp.emitError()
               << "CSS binary size (" << actualBytes << " bytes) does not match the program_code "
               << "memref size (" << reservedBytes << " bytes)";
    }

    LLVM_DEBUG({
        llvm::dbgs() << "*** CSS text: size = " << textAttr.getRawData().size() << " ***\n";
    });

    return addSegment(xramAddress.value(), textAttr, true);
}

LogicalResult Serializer::serializeCssInvocation(torq_hl::CreateInvocationOp &createInvocationOp) {

    if (!createInvocationOp.getCodeSection()) {
        return createInvocationOp->emitOpError(
            "Expected a code section (args-addresses) for CSS program"
        );
    }

    // The program binary is shared via torq_hl.program_code and serialized once
    // per program in serializeProgramCode; here we only emit the per-invocation
    // arguments segment.

    SmallVector<uint32_t> args;

    if (auto maybeArgsAttr = createInvocationOp.getInvocationArgs()) {

        args.push_back(maybeArgsAttr->size());

        for (auto arg : *maybeArgsAttr) {
            auto argValue = dyn_cast<torq_hl::BufferAttr>(arg);
            if (!argValue) {
                return createInvocationOp.emitError() << "Expected BufferAttr in invocation args";
            }

            auto memSpace = getEncodingMemorySpace(argValue.getMemrefType());

            switch (memSpace) {
            case torq_hl::MemorySpace::Dtcm:
                args.push_back(argValue.getAddress() + HwInfo::css_dtcm_base_address);
                break;
            case torq_hl::MemorySpace::Itcm:
                args.push_back(argValue.getAddress() + HwInfo::css_itcm_base_address);
                break;
            case torq_hl::MemorySpace::Lram:
                args.push_back(argValue.getAddress() + HwInfo::css_lram_base_address);
                break;
            default:
                return createInvocationOp.emitError() << "Unsupported memory space in CSS arg";
            }
        }
    }
    else {
        args.push_back(0); // No arguments, just the size
    }

    auto argsType = MemRefType::get(
        {(int64_t)args.size()}, IntegerType::get(createInvocationOp.getContext(), 32)
    );
    auto argsAttr =
        DenseIntElementsAttr::get(argsType, llvm::ArrayRef<uint32_t>(args.data(), args.size()));

    auto argsXramAddress = getXramAddress(createInvocationOp.getCodeSection());

    if (!argsXramAddress) {
        return createInvocationOp.emitError() << "Missing xram address for args section";
    }

    LLVM_DEBUG({
        llvm::dbgs() << "*** CSS args: size = " << argsAttr.getRawData().size() << " ***\n";

        llvm::dbgs() << "args:";
        for (auto arg : args) {
            llvm::dbgs() << " " << arg << "\n";
        }
    });

    if (failed(addSegment(argsXramAddress.value(), argsAttr, false))) {
        return failure();
    }

    return success();
}

LogicalResult Serializer::serializeHostInvocation(torq_hl::CreateInvocationOp &createInvocationOp) {

    // for the host invocations we don't need to serialize anything. The code is loaded once for
    // all dispatches and the arguments are specified in the host start action itself

    return success();
}

LogicalResult Serializer::serializeDescriptor(torq_hl::DescriptorOp descriptorOp) {

    // only process NSS descriptors here, the other ones have already been
    // moved to globals
    if (descriptorOp.getInvocation().getType().getExecutor() != torq_hl::Executor::NSS) {
        return success();
    }

    auto codeAddr = descriptorOp.getXramCodeAddress();
    auto codeDataRef = descriptorOp.getCode();

    const uint8_t *codePtr = reinterpret_cast<const uint8_t *>(codeDataRef.data());

    uint32_t segmentIndex = _segments.size();

    ArrayAttr addrWords;
    if (clEmitRelocations) {
        addrWords = descriptorOp->getAttrOfType<ArrayAttr>("torq_addr_words");
    }

    if (!addrWords) {
        auto dataRef = flatbuffers_uint8_vec_create(_builder, codePtr, codeDataRef.size());

        _segments.push_back(iree_hal_torq_Segment_create(
            _builder, codeAddr, codeDataRef.size(), dataRef, iree_hal_torq_SectionKind_Relocatable
        ));
        _segmentRanges.emplace_back(codeAddr, codeDataRef.size());

        return success();
    }

    // Poison every relocation-covered word (0xDEAD0000|offset): an unpatched
    // word must fault loudly at runtime instead of silently holding a stale
    // address. Targets are resolved later (resolveRelocations) once all
    // ranges are known.
    SmallVector<uint8_t> data(codePtr, codePtr + codeDataRef.size());

    // Every LRAM word that names one of the two NSS descriptor slots gets an
    // LramDescriptor relocation, so the runtime can move the program to the
    // other slot at a chain boundary. The two slots are reserved at the bottom
    // of LRAM (AssignAddressesPass) and the LRAM allocator never places data or
    // slice code there, so a slot-base value identifies a descriptor reference;
    // the tags (which the scanner derives from the register layout) say whether
    // the word is an address at all. The chain-link stub is emitted after the
    // action-order walk and recorded separately.
    for (Attribute attr : addrWords) {
        auto word = dyn_cast<torq_hl::AddrWordAttr>(attr);
        if (!word) {
            return descriptorOp.emitError("torq_addr_words must hold #torq_hl.addr_word attributes"
            );
        }
        uint32_t offset = word.getOffset();
        uint32_t tag = word.getTag();
        uint32_t value = word.getValue();
        if (offset + 4 > data.size()) {
            return descriptorOp.emitError("torq_addr_words offset out of range");
        }
        uint32_t readback;
        memcpy(&readback, data.data() + offset, 4);
        if (readback != value) {
            return descriptorOp.emitError("torq_addr_words value does not match the blob word");
        }

        if (tag == TORQ_AW_DMA_XR_SRC || tag == TORQ_AW_DMA_XW_DST) {
            uint32_t poison = kRelocPoisonBase | (offset & 0xFFFF);
            memcpy(data.data() + offset, &poison, 4);
            _entry->pending.push_back({segmentIndex, offset, value});
            continue;
        }

        if (tag == TORQ_AW_CHAIN_TERM) {
            // chain terminator: recorded only — the runtime needs the baked
            // word intact to clear last_cmd when it chains the boundary
            _entry->chainStubs[descriptorOp].sectionIndex = segmentIndex;
            _entry->chainStubs[descriptorOp].terminatorOffset = offset;
            continue;
        }
        if (tag == TORQ_AW_CHAIN_LINK) {
            // reserved chain-link word: poison like any LRAM word; the
            // relocation is emitted after the action-list walk fixes the
            // execution order (the jump target is the next program's entry)
            _entry->chainStubs[descriptorOp].sectionIndex = segmentIndex;
            _entry->chainStubs[descriptorOp].linkOffset = offset;
            uint32_t poisoned = (value & ~kLramAddrMask) | (kRelocPoisonLram | (offset & 0xFF));
            memcpy(data.data() + offset, &poisoned, 4);
            continue;
        }

        // cross-dispatch preload words on the dispatch-last program's chain
        // end. The source (the successor executable's code section) is
        // resolved at command-buffer stitch time via a NextExecutable
        // relocation; the laddr (the free-slot base) is resolved here once
        // the action-list walk fixes the execution order. Both stay
        // poisoned until then.
        if (tag == TORQ_AW_XDISP_SRC) {
            _entry->chainStubs[descriptorOp].sectionIndex = segmentIndex;
            _entry->chainStubs[descriptorOp].xdispSrcOffset = offset;
            uint32_t poison = kRelocPoisonBase | (offset & 0xFFFF);
            memcpy(data.data() + offset, &poison, 4);
            continue;
        }
        if (tag == TORQ_AW_XDISP_LADDR) {
            _entry->chainStubs[descriptorOp].sectionIndex = segmentIndex;
            _entry->chainStubs[descriptorOp].xdispLaddrOffset = offset;
            uint32_t poisoned = (value & ~kLramAddrMask) | (kRelocPoisonLram | (offset & 0xFF));
            memcpy(data.data() + offset, &poisoned, 4);
            continue;
        }

        // The LRAM words a chained successor may need re-pointed: the block
        // links, and the load/store destinations that name one of the two NSS
        // program slots. Only the two slot bases move; a chunk is always loaded
        // whole at a base, and the chain link and preload destinations carry a
        // base. Anything else -- a data or slice address, or a register word the
        // scanner cannot attribute -- stays baked. The slots are reserved at the
        // bottom of LRAM (AssignAddressesPass, kReservedLramBytes), so no data
        // buffer carries one of these addresses.
        bool slotField = tag == TORQ_AW_LINK_LADDR || tag == TORQ_AW_DMA_XR_LADDR ||
                         tag == TORQ_AW_DMA_XW_LADDR || tag == TORQ_AW_SLC_CFG;
        uint32_t lramAddress = value & kLramAddrMask;
        if (!slotField) {
            continue;
        }
        const uint32_t slotSize = (uint32_t)HwInfo::nss_max_program_size;
        if (lramAddress != 0 && lramAddress != slotSize) {
            // Only a slot base moves at a chain boundary. A field pointing inside a
            // slot would stay where it is while the program around it moves, and
            // give a wrong result: fail the compile instead.
            if (lramAddress < 2 * slotSize) {
                return descriptorOp.emitError()
                       << "LRAM field at offset " << offset << " points at 0x"
                       << llvm::utohexstr(lramAddress)
                       << ", inside an NSS program slot but not at its base: a chained "
                          "dispatch moved to the other slot would keep this address";
            }
            continue;
        }
        // addend carries the baked LRAM address; at load it resolves to
        // itself, and a cross-dispatch stitch can shift it by one slot
        _entry->resolved.push_back(iree_hal_torq_Relocation_create(
            _builder, segmentIndex, offset, kLramAddrMask, iree_hal_torq_RelocTarget_LramDescriptor,
            0, lramAddress
        ));
        uint32_t poisoned = (value & ~kLramAddrMask) | (kRelocPoisonLram | (offset & 0xFF));
        memcpy(data.data() + offset, &poisoned, 4);
    }

    auto dataRef = flatbuffers_uint8_vec_create(_builder, data.data(), data.size());

    _segments.push_back(iree_hal_torq_Segment_create(
        _builder, codeAddr, codeDataRef.size(), dataRef, iree_hal_torq_SectionKind_Relocatable
    ));
    _segmentRanges.emplace_back(codeAddr, codeDataRef.size());

    return success();
}

flatbuffers_uint32_vec_ref_t Serializer::createUI32Vector(std::optional<ArrayRef<int64_t>> vec) {

    flatbuffers_uint32_vec_start(_builder);

    if (vec) {
        for (uint32_t v : vec.value()) {
            flatbuffers_uint32_vec_push_create(_builder, v);
        }
    }

    return flatbuffers_uint32_vec_end(_builder);
}

flatbuffers_uint64_vec_ref_t Serializer::createUI64Vector(std::optional<ArrayRef<int64_t>> vec) {

    flatbuffers_uint64_vec_start(_builder);

    if (vec) {
        for (uint64_t v : vec.value()) {
            flatbuffers_uint64_vec_push_create(_builder, v);
        }
    }

    return flatbuffers_uint64_vec_end(_builder);
}

static iree_hal_torq_BufferType_enum_t toBufferType(torq_hl::MemorySpace memorySpace) {
    switch (memorySpace) {
    case torq_hl::MemorySpace::Xram:
        return iree_hal_torq_BufferType_XRAM;
    case torq_hl::MemorySpace::Lram:
        return iree_hal_torq_BufferType_LRAM;
    case torq_hl::MemorySpace::Dtcm:
        return iree_hal_torq_BufferType_DTCM;
    case torq_hl::MemorySpace::Itcm:
        return iree_hal_torq_BufferType_ITCM;
    default:
        return iree_hal_torq_BufferType_OTHER;
    }
}

iree_hal_torq_BufferDebugInfo_ref_t Serializer::createBufferDebugInfo(
    int64_t bufferId, uint64_t allocationAction, uint64_t lastUseAction,
    uint64_t deallocationAction, TypedValue<MemRefType> buffer
) {

    auto memorySpace = getEncodingMemorySpace(buffer.getType());

    iree_hal_torq_BufferType_enum_t bufferType = toBufferType(memorySpace);
    auto maybeAddress = _addressResolver.getDataStartAddress(buffer);

    uint32_t address = maybeAddress.value_or(-1);

    int32_t size = getEncodedTotalSizeBytes(buffer.getType());
    auto shape = createUI32Vector(buffer.getType().getShape());
    auto strides = createUI32Vector(getEncodedStridesElements(buffer.getType()));

    iree_hal_torq_ElementType_enum_t elementType;

    if (buffer.getType().getElementType().isInteger(1)) {
        elementType = iree_hal_torq_ElementType_I1;
    }
    else if (buffer.getType().getElementType().isInteger(2)) {
        elementType = iree_hal_torq_ElementType_I2;
    }
    else if (buffer.getType().getElementType().isInteger(6)) {
        assert(false && "i6 dtype requires support to materialize this data type");
    }
    else if (buffer.getType().getElementType().isInteger(4)) {
        elementType = iree_hal_torq_ElementType_I4;
    }
    else if (buffer.getType().getElementType().isInteger(8)) {
        elementType = iree_hal_torq_ElementType_I8;
    }
    else if (buffer.getType().getElementType().isInteger(16)) {
        elementType = iree_hal_torq_ElementType_I16;
    }
    else if (buffer.getType().getElementType().isInteger(32)) {
        elementType = iree_hal_torq_ElementType_I32;
    }
    else if (buffer.getType().getElementType().isInteger(64)) {
        elementType = iree_hal_torq_ElementType_I64;
    }
    else if (buffer.getType().getElementType().isBF16()) {
        elementType = iree_hal_torq_ElementType_BF16;
    }
    else if (buffer.getType().getElementType().isF32()) {
        elementType = iree_hal_torq_ElementType_F32;
    }
    else {
        elementType = iree_hal_torq_ElementType_OTHER;
    }

    return iree_hal_torq_BufferDebugInfo_create(
        _builder, bufferId, allocationAction, deallocationAction, lastUseAction, bufferType,
        address, size, shape, elementType, strides
    );
}

flatbuffers_vec_ref_t Serializer::createBuffersDebugInfoVector(mlir::FunctionOpInterface funcOp) {

    SmallVector<iree_hal_torq_BufferDebugInfo_ref_t> debugInfoVec;

    for (auto &op : funcOp.getFunctionBody().getOps()) {

        auto bufferIds = op.getAttrOfType<DenseI64ArrayAttr>("torq-buffer-ids");

        if (!bufferIds) {
            continue;
        }

        auto definingActionId = 0;
        Operation *definingOpAction = &op;

        do {
            if (auto maybeDefiningActionId =
                    definingOpAction->getAttrOfType<IntegerAttr>("torq-action-id")) {
                definingActionId = maybeDefiningActionId.getInt();
                break;
            }
            definingOpAction = definingOpAction->getPrevNode();
        } while (definingOpAction);

        int idx = 0;

        int64_t deallocationId = -1;

        for (auto result : op.getResults()) {

            auto memref = dyn_cast<TypedValue<MemRefType>>(result);

            if (!memref) {
                continue; // skip non-memref results
            }

            int64_t lastUseId = definingActionId;

            // Use a worklist to follow uses transitively through
            // memref.subview and other view-like ops that don't carry
            // a torq-action-id themselves.
            SmallVector<Value> worklist;
            worklist.push_back(memref);

            while (!worklist.empty()) {
                Value current = worklist.pop_back_val();
                for (auto &use : current.getUses()) {
                    Operation *owner = use.getOwner();
                    auto maybeActionId = owner->getAttrOfType<IntegerAttr>("torq-action-id");

                    if (maybeActionId) {
                        if (isa<memref::DeallocOp>(owner)) {
                            deallocationId = maybeActionId.getInt();
                        }
                        else {
                            lastUseId = std::max(lastUseId, maybeActionId.getInt());
                        }
                    }
                    else if (isa<memref::SubViewOp>(owner)) {
                        // Follow through the subview to its users
                        for (auto result : owner->getResults()) {
                            worklist.push_back(result);
                        }
                    }
                }
            }

            if (memref.getType().getElementType().isIndex()) {
                // Indexes used for Reshape operations are not real buffers
                continue;
            }

            debugInfoVec.push_back(createBufferDebugInfo(
                bufferIds[idx], definingActionId, lastUseId, deallocationId, memref
            ));

            idx++;
        }
    }

    return flatcc_builder_create_offset_vector_direct(
        _builder, debugInfoVec.data(), debugInfoVec.size()
    );
}

FailureOr<flatbuffers_uint8_vec_ref_t> Serializer::serializeHostCode(func::FuncOp funcOp) {

    auto hostCodeExecutableOp =
        SymbolTable::lookupNearestSymbolFrom<iree_compiler::IREE::HAL::ExecutableOp>(
            funcOp.getOperation(),
            StringAttr::get(funcOp.getContext(), getCpuProgramPrefix(funcOp) + "host_code")
        );

    // no host code in this dispatch
    if (!hostCodeExecutableOp) {
        return flatbuffers_uint8_vec_create(_builder, nullptr, 0);
    }

    auto hostCodeExecutableBinaryOp =
        SymbolTable::lookupNearestSymbolFrom<iree_compiler::IREE::HAL::ExecutableBinaryOp>(
            hostCodeExecutableOp, StringAttr::get(funcOp.getContext(), "code")
        );

    if (!hostCodeExecutableBinaryOp) {
        return hostCodeExecutableOp.emitError("Missing host_code binary in host_code executable");
    }

    auto data = hostCodeExecutableBinaryOp.getData();
    if (!data) {
        return hostCodeExecutableBinaryOp.emitError("Missing data in host_code binary");
    }
    auto denseAttr = dyn_cast<DenseTypedElementsAttr>(data);
    if (!denseAttr) {
        return hostCodeExecutableBinaryOp.emitError("Expected DenseTypedElementsAttr for data");
    }
    auto rawData = denseAttr.getRawData();

    return flatbuffers_uint8_vec_create(_builder, (const uint8_t *)rawData.data(), rawData.size());
}

FailureOr<flatbuffers_vec_ref_t>
Serializer::serializeRuntimeProgram(mlir::FunctionOpInterface funcOp) {

    DenseMap<Value, uint64_t> allocIdMap;

    SmallVector<iree_hal_torq_HostAction_ref_t> actions;

    // chain-boundary detection state: an NSS wait immediately followed (in
    // the action list) by the next program's NSS start is a chainable
    // boundary — the waited program's chain has preloaded the started
    // program's first block into the free slot
    int prevNssWaitActionIdx = -1;
    torq_hl::DescriptorOp prevNssWaitProgram;
    // the dispatch-last program (the last NSS wait in the action list) is
    // the cross-dispatch candidate; track it
    int lastNssWaitActionIdx = -1;
    torq_hl::DescriptorOp lastNssWaitProgram;

    for (auto &op : funcOp.getFunctionBody().getOps()) {

        // add the memref result ids to the map
        if (auto bufferIds = op.getAttrOfType<DenseI64ArrayAttr>("torq-buffer-ids")) {
            int idx = 0;
            for (auto result : op.getResults()) {
                if (auto memrefType = dyn_cast<MemRefType>(result.getType())) {
                    allocIdMap[result] = bufferIds[idx];
                    idx++;
                }
            }
        }

        if (isa<torq_hl::ProgramOp, torq_hl::CreateInvocationOp, torq_hl::ConstOp,
                torq_hl::DescriptorOp, torq_hl::MapBindingOp, func::ReturnOp,
                torq_hl::ImportProgramOp, torq_hl::ProgramCodeOp, torq_hl::GetBlockOp,
                torq_hw::DispatchProfilingOp, memref::GetGlobalOp>(op) ||
            isDerivedMemRefOperation(&op)) {
            continue; // skip these ops
        }

        if (isa<arith::ConstantOp>(op)) {
            // Ignore all constants in the runtime program - they are values used
            // by actions, not actions themselves.
            continue;
        }
        else if (auto toMemrefOp = dyn_cast<bufferization::ToBufferOp>(op);
                 toMemrefOp && isa<arith::ConstantOp>(toMemrefOp.getTensor().getDefiningOp())) {
            // Ignore ToMemrefOp whose source is an arith.constant
            continue;
        }

        iree_hal_torq_HostActionParams_union_ref_t params;

        if (auto actionIdAttr = op.getAttrOfType<IntegerAttr>("torq-action-id")) {
            if (actionIdAttr.getInt() != actions.size()) {
                return op.emitOpError("Action IDs must be sequential starting from 0");
            }
        }
        else {
            return op.emitOpError("All actions must have a torq-action-id attribute");
        }

        if (auto hostActionOp = dyn_cast<torq_hl::HostCopyOp>(op)) {

            auto inputMemSpace = getEncodingMemorySpace(hostActionOp.getInput().getType());
            auto outputMemSpace = getEncodingMemorySpace(hostActionOp.getOutput().getType());

            auto inputAddress = _addressResolver.getDataStartAddress(hostActionOp.getInput());
            if (!inputAddress) {
                op.emitOpError("Input buffer address is not set");
                return failure();
            }

            auto outputAddress = _addressResolver.getDataStartAddress(hostActionOp.getOutput());
            if (!outputAddress) {
                op.emitOpError("Output buffer address is not set");
                return failure();
            }

            auto hostCopyParams = iree_hal_torq_HostCopyParams_create(
                _builder, toBufferType(inputMemSpace), toBufferType(outputMemSpace),
                inputAddress.value(), outputAddress.value(),
                createUI32Vector(hostActionOp.getInputStridesBytes()),
                createUI32Vector(hostActionOp.getOutputStridesBytes()),
                createUI32Vector(hostActionOp.getShape()), hostActionOp.getElementSizeBytes(),
                /*input_byte_offset_constant_index=*/-1,
                /*input_byte_offset_binding_index=*/-1,
                /*index_unit_bytes=*/1,
                /*direction=*/iree_hal_torq_ByteCopyDirection_PreDispatchRead
            );

            params = iree_hal_torq_HostActionParams_as_HostCopyParams(hostCopyParams);
        }
        else if (auto dynamicHostCopyOp = dyn_cast<torq_hl::DynamicHostCopyOp>(op)) {

            auto inputMemSpace = getEncodingMemorySpace(dynamicHostCopyOp.getInput().getType());
            auto outputMemSpace = getEncodingMemorySpace(dynamicHostCopyOp.getOutput().getType());

            auto inputAddress = _addressResolver.getDataStartAddress(dynamicHostCopyOp.getInput());
            if (!inputAddress) {
                op.emitOpError("Input buffer address is not set");
                return failure();
            }

            auto outputAddress =
                _addressResolver.getDataStartAddress(dynamicHostCopyOp.getOutput());
            if (!outputAddress) {
                op.emitOpError("Output buffer address is not set");
                return failure();
            }

            auto direction = dynamicHostCopyOp.getDirection() ==
                                     torq_hl::DynamicHostCopyDirection::PreDispatchRead
                                 ? iree_hal_torq_ByteCopyDirection_PreDispatchRead
                                 : iree_hal_torq_ByteCopyDirection_PostDispatchWrite;

            auto hostCopyParams = iree_hal_torq_HostCopyParams_create(
                _builder, toBufferType(inputMemSpace), toBufferType(outputMemSpace),
                inputAddress.value(), outputAddress.value(),
                createUI32Vector(dynamicHostCopyOp.getInputStridesBytes()),
                createUI32Vector(dynamicHostCopyOp.getOutputStridesBytes()),
                createUI32Vector(dynamicHostCopyOp.getShape()),
                dynamicHostCopyOp.getElementSizeBytes(),
                dynamicHostCopyOp.getInputByteOffsetConstantIndex().value_or(-1),
                dynamicHostCopyOp.getInputByteOffsetBindingIndex().value_or(-1),
                dynamicHostCopyOp.getIndexUnitBytes(), direction
            );

            params = iree_hal_torq_HostActionParams_as_HostCopyParams(hostCopyParams);
        }
        else if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(op)) {

            if (startOp.getInvocation().getType().getExecutor() == torq_hl::Executor::NSS) {

                auto descriptorOp = startOp.getInvocation().getDefiningOp<torq_hl::DescriptorOp>();

                if (!descriptorOp) {
                    op.emitOpError("must start an invocation created with descriptor");
                    return failure();
                }

                auto programOp = descriptorOp.getProgram().getDefiningOp<torq_hl::ProgramOp>();

                if (!programOp) {
                    op.emitOpError("program is not a torq_hl::ProgramOp");
                    return failure();
                }

                // What this program preloads into its free LRAM slot is the
                // invocations among its start args.
                {
                    SmallVector<Operation *> preloaded;
                    for (Value arg : startOp.getArgs()) {
                        if (auto argDescriptor = arg.getDefiningOp<torq_hl::DescriptorOp>()) {
                            preloaded.push_back(argDescriptor.getOperation());
                        }
                    }
                    _entry->preloadedPrograms[descriptorOp.getOperation()] = std::move(preloaded);
                }

                auto maybeCodeAddress = _addressResolver.getAddress(startOp.getCodeSections()[0]);

                if (!maybeCodeAddress) {
                    op.emitOpError("Missing lram code address for start program");
                    return failure();
                }

                bool startsSlice1 = false;
                bool startsSlice2 = false;
                bool startsDmaOut = false;
                bool startsDmaIn = false;

                for (auto op : programOp.getBody().getOps<torq_hw::NssTaskOp>()) {
                    for (auto &innerOp : op.getBody().getOps()) {
                        if (auto dmaInOp = dyn_cast<torq_hw::DmaInStartOp>(innerOp)) {
                            startsDmaIn = true;
                        }
                        else if (auto dmaOutOp = dyn_cast<torq_hw::DmaOutStartOp>(innerOp)) {
                            startsDmaOut = true;
                        }
                        else if (auto sliceOp = dyn_cast<torq_hw::SliceStartOp>(innerOp)) {
                            if (sliceOp.getId() == 1) {
                                startsSlice1 = true;
                            }
                            else if (sliceOp.getId() == 2) {
                                startsSlice2 = true;
                            }
                        }
                    }
                }

                auto startNssParams = iree_hal_torq_StartNSSParams_create(
                    _builder, *maybeCodeAddress, startsSlice1, startsSlice2, startsDmaIn,
                    startsDmaOut
                );

                params = iree_hal_torq_HostActionParams_as_StartNSSParams(startNssParams);
            }
            else if (startOp.getInvocation().getType().getExecutor() == torq_hl::Executor::Host) {

                auto createInvocationOp =
                    startOp.getInvocation().getDefiningOp<torq_hl::CreateInvocationOp>();

                if (!createInvocationOp) {
                    op.emitOpError("must start an invocation created with create_invocation");
                    return failure();
                }

                auto importProgramOp =
                    createInvocationOp.getProgram().getDefiningOp<torq_hl::ImportProgramOp>();

                if (!importProgramOp) {
                    return op.emitOpError("program is not a torq_hl::ImportProgramOp");
                }

                auto programName = _builder.createString(importProgramOp.getName());

                assert(createInvocationOp.getInvocationArgs().has_value());

                auto args = createInvocationOp.getInvocationArgs().value();

                flatbuffers_uint64_vec_start(_builder);
                for (auto arg : args) {

                    auto argValue = dyn_cast<torq_hl::BufferAttr>(arg);
                    if (!argValue) {
                        return startOp.emitError("expected BufferAttr arguments only");
                    }

                    auto memSpace = getEncodingMemorySpace(argValue.getMemrefType());

                    if (memSpace != torq_hl::MemorySpace::Xram) {
                        return startOp.emitError("expected XRAM memory space for host arguments");
                    }

                    flatbuffers_uint64_vec_push_create(_builder, argValue.getAddress());
                }
                auto argsRef = flatbuffers_uint64_vec_end(_builder);

                flatbuffers_uint64_vec_start(_builder);
                for (auto arg : startOp.getArgs()) {
                    auto memrefType = dyn_cast<MemRefType>(arg.getType());
                    if (!memrefType) {
                        return startOp.emitError("expected memref arguments only");
                    }
                    auto memrefSize = getEncodedTotalSizeBytes(memrefType);
                    flatbuffers_uint64_vec_push_create(_builder, memrefSize);
                }
                auto sizesRef = flatbuffers_uint64_vec_end(_builder);

                // Serialize per-arg strides (bytes), shapes, ndims and element sizes from
                // the BufferAttr memref types which carry the actual XRAM layout
                // (including strided subview information).
                SmallVector<int64_t> allStrides, allShapes, allNdims, allElementSizes;
                for (auto arg : args) {
                    auto argValue = cast<torq_hl::BufferAttr>(arg);
                    auto memrefType = argValue.getMemrefType();
                    auto stridesBytes = getEncodedStridesBytes(memrefType);
                    allStrides.append(stridesBytes);
                    allShapes.append(SmallVector<int64_t>(memrefType.getShape()));
                    allNdims.push_back(memrefType.getRank());
                    allElementSizes.push_back(getElementSizeBytes(memrefType));
                }
                auto stridesRef = createUI32Vector(ArrayRef<int64_t>(allStrides));
                auto shapesRef = createUI32Vector(ArrayRef<int64_t>(allShapes));
                auto ndimsRef = createUI32Vector(ArrayRef<int64_t>(allNdims));
                auto elementSizesRef = createUI32Vector(ArrayRef<int64_t>(allElementSizes));

                // Record how the program uses each argument so the runtime can skip the
                // copies it does not need. Without access information the vector is left
                // empty and the runtime falls back to reading and writing every argument.
                iree_hal_torq_ArgAccess_vec_start(_builder);
                if (auto argAccesses = startOp.getArgAccessesAttr()) {
                    for (auto accessAttr : argAccesses) {
                        auto access = cast<torq_hl::ArgAccessBitfieldAttr>(accessAttr).getValue();
                        iree_hal_torq_ArgAccess_enum_t bits = 0;
                        if (bitEnumContainsAny(access, torq_hl::ArgAccessBitfield::Read)) {
                            bits |= iree_hal_torq_ArgAccess_Read;
                        }
                        if (bitEnumContainsAny(access, torq_hl::ArgAccessBitfield::Write)) {
                            bits |= iree_hal_torq_ArgAccess_Write;
                        }
                        iree_hal_torq_ArgAccess_vec_push_create(_builder, bits);
                    }
                }
                auto argAccessesRef = iree_hal_torq_ArgAccess_vec_end(_builder);

                auto startHostParams = iree_hal_torq_StartHostParams_create(
                    _builder, programName, argsRef, sizesRef, stridesRef, shapesRef, ndimsRef,
                    argAccessesRef, elementSizesRef
                );

                params = iree_hal_torq_HostActionParams_as_StartHostParams(startHostParams);
            }
            else {
                return op.emitError("Unsupported executor");
            }
        }
        else if (auto waitOp = dyn_cast<torq_hl::WaitProgramOp>(op)) {

            auto maybeBufferIds = waitOp->getAttrOfType<DenseI64ArrayAttr>("torq-buffer-ids");

            auto bufferIds = createUI64Vector(
                maybeBufferIds ? maybeBufferIds.asArrayRef() : ArrayRef<int64_t>()
            );

            if (waitOp.getInvocation().getType().getExecutor() == torq_hl::Executor::NSS) {
                auto waitNssParams = iree_hal_torq_WaitNSSParams_create(_builder, bufferIds);
                params = iree_hal_torq_HostActionParams_as_WaitNSSParams(waitNssParams);
            }
            else if (waitOp.getInvocation().getType().getExecutor() == torq_hl::Executor::Host) {
                auto waitHostParams = iree_hal_torq_WaitHostParams_create(_builder, bufferIds);
                params = iree_hal_torq_HostActionParams_as_WaitHostParams(waitHostParams);
            }
            else {
                return op.emitError("Unsupported executor");
            }
        }
        else if (auto allocOp = dyn_cast<memref::AllocOp>(op)) {
            auto maybeAddress = _addressResolver.getAddress(allocOp.getResult());

            if (!maybeAddress) {
                return op.emitOpError("Missing xram address for alloc operation");
            }

            auto memSpace = getEncodingMemorySpace(allocOp.getType());
            auto size = getEncodedTotalSizeBytes(allocOp.getResult().getType());

            auto allocParams = iree_hal_torq_AllocParams_create(
                _builder, allocIdMap[allocOp.getMemref()], maybeAddress.value(), size,
                toBufferType(memSpace)
            );

            params = iree_hal_torq_HostActionParams_as_AllocParams(allocParams);
        }
        else if (auto deallocOp = dyn_cast<memref::DeallocOp>(op)) {

            auto maybeId = allocIdMap.find(deallocOp.getOperand());

            if (maybeId == allocIdMap.end()) {
                return op.emitOpError("Deallocating a buffer that was not allocated");
            }

            auto deallocParams = iree_hal_torq_DeallocParams_create(_builder, maybeId->second);

            params = iree_hal_torq_HostActionParams_as_DeallocParams(deallocParams);
        }
        else {
            // unsupported operation
            return op.emitOpError("unsupported in function body");
        }

        if (clEmitRelocations) {
            // track action-list adjacency: an NSS wait right before an NSS
            // start marks a chainable boundary between the two programs
            if (auto waitOp = dyn_cast<torq_hl::WaitProgramOp>(op);
                waitOp &&
                waitOp.getInvocation().getType().getExecutor() == torq_hl::Executor::NSS) {
                prevNssWaitActionIdx = actions.size();
                prevNssWaitProgram = waitOp.getInvocation().getDefiningOp<torq_hl::DescriptorOp>();
                lastNssWaitActionIdx = prevNssWaitActionIdx;
                lastNssWaitProgram = prevNssWaitProgram;
            }
            else {
                auto startOp = dyn_cast<torq_hl::StartProgramOp>(op);
                bool isNssStart = startOp && startOp.getInvocation().getType().getExecutor() ==
                                                 torq_hl::Executor::NSS;
                if (isNssStart && prevNssWaitProgram) {
                    auto stubIt = _entry->chainStubs.find(prevNssWaitProgram);
                    auto nextProgram =
                        startOp.getInvocation().getDefiningOp<torq_hl::DescriptorOp>();
                    // no link word means no chain stub: the program's last
                    // block had no room for it, so the boundary stays a stop
                    if (stubIt != _entry->chainStubs.end() && stubIt->second.linkOffset != 0 &&
                        nextProgram && nextProgram != prevNssWaitProgram) {
                        // Two halves built by different passes meet here: the
                        // preload (from outlining, via the start args) and the
                        // link target (from the action order). A boundary is
                        // only sound when they agree, otherwise the engine
                        // would jump into a slot holding stale code and nothing
                        // would notice. Leave such a boundary unchained: the
                        // host keeps its wait/start pair and the model runs.
                        const uint32_t nextEntry =
                            nextProgram.getExecutorCodeAddress() & kLramAddrMask;
                        auto prevProgramOp =
                            prevNssWaitProgram.getProgram().getDefiningOp<torq_hl::ProgramOp>();
                        const bool preloadedByPrev = [&] {
                            auto it = _entry->preloadedPrograms.find(prevNssWaitProgram);
                            if (it == _entry->preloadedPrograms.end()) {
                                return false;
                            }
                            for (Operation *candidate : it->second) {
                                if (candidate == nextProgram.getOperation()) {
                                    return true;
                                }
                            }
                            return false;
                        }();
                        const bool entersFreeSlot =
                            prevProgramOp && prevProgramOp.getBlockSizes() &&
                            nextEntry ==
                                freeLramSlot(
                                    prevNssWaitProgram.getExecutorCodeAddress() & kLramAddrMask,
                                    prevProgramOp.getBlockSizes()->size()
                                );
                        if (!preloadedByPrev || !entersFreeSlot) {
                            op.emitWarning()
                                << "not chaining the boundary after program '"
                                << prevNssWaitProgram.getName() << "': program '"
                                << nextProgram.getName() << "' "
                                << (preloadedByPrev ? "" : "is not one it preloads, ")
                                << (entersFreeSlot ? "" : "does not enter its free LRAM slot");
                        }
                        else {
                            _entry->chainBoundaries.push_back(iree_hal_torq_ChainBoundary_create(
                                _builder, prevNssWaitActionIdx, stubIt->second.sectionIndex,
                                stubIt->second.terminatorOffset, /*cross_dispatch=*/false
                            ));
                            // the waited program's chain link jumps to the
                            // started program's entry slot
                            _entry->chainLinkTargets[prevNssWaitProgram] = nextEntry;
                        }
                    }
                }
                prevNssWaitProgram = nullptr;
            }
        }

        auto action = iree_hal_torq_HostAction_create(_builder, params);

        actions.push_back(action);
    }

    // mark the dispatch boundary: the dispatch-last program (the last NSS
    // wait in the action list) carries the preload tail; its link and
    // preload destination resolve to the free slot, and the preload source
    // gets a NextExecutable relocation the runtime patches at stitch time.
    if (clEmitRelocations && lastNssWaitProgram) {
        auto stubIt = _entry->chainStubs.find(lastNssWaitProgram);
        if (stubIt != _entry->chainStubs.end() && stubIt->second.xdispSrcOffset >= 0 &&
            !_entry->chainLinkTargets.count(lastNssWaitProgram)) {
            // The preload tail lands in the descriptor slot right after this
            // program's last chain chunk. The program-level next-program area
            // is NOT that slot when the program spans an even number of
            // chunks: preloading into the chunk the engine is walking makes
            // the CFG walker run away, so compute the parity-true free slot
            // from the entry slot and the chunk count.
            auto programOp = lastNssWaitProgram.getProgram().getDefiningOp<torq_hl::ProgramOp>();
            if (!programOp || !programOp.getBlockSizes()) {
                return lastNssWaitProgram.emitError(
                    "cross-dispatch preload needs the program's block layout"
                );
            }
            uint32_t freeSlot = freeLramSlot(
                lastNssWaitProgram.getExecutorCodeAddress() & kLramAddrMask,
                programOp.getBlockSizes()->size()
            );
            _entry->chainLinkTargets[lastNssWaitProgram] = freeSlot;
            _entry->resolved.push_back(iree_hal_torq_Relocation_create(
                _builder, stubIt->second.sectionIndex, stubIt->second.xdispLaddrOffset,
                kLramAddrMask, iree_hal_torq_RelocTarget_LramDescriptor, 0, freeSlot
            ));
            _entry->resolved.push_back(iree_hal_torq_Relocation_create(
                _builder, stubIt->second.sectionIndex, stubIt->second.xdispSrcOffset, 0xFFFFFFFFu,
                iree_hal_torq_RelocTarget_NextExecutable, 0, 0
            ));
            _entry->chainBoundaries.push_back(iree_hal_torq_ChainBoundary_create(
                _builder, lastNssWaitActionIdx, stubIt->second.sectionIndex,
                stubIt->second.terminatorOffset, /*cross_dispatch=*/true
            ));
        }
    }

    return flatcc_builder_create_offset_vector_direct(_builder, actions.data(), actions.size());
}

LogicalResult Serializer::resolveRelocations() {

    for (auto &pending : _entry->pending) {

        uint32_t value = pending.value;
        bool resolved = false;

        // Bindings first: they are the HAL-visible slots the runtime remaps
        // per submission, so they win over any overlapping range.
        for (auto [index, addr, size] : _bindingRanges) {
            if (value >= addr && value < addr + size) {
                _entry->resolved.push_back(iree_hal_torq_Relocation_create(
                    _builder, pending.sectionIndex, pending.byteOffset, 0xFFFFFFFF,
                    iree_hal_torq_RelocTarget_Binding, index, value - addr
                ));
                resolved = true;
                break;
            }
        }
        if (resolved) {
            continue;
        }

        for (auto [index, range] : llvm::enumerate(_segmentRanges)) {
            auto [addr, size] = range;
            if (value >= addr && value < addr + size) {
                _entry->resolved.push_back(iree_hal_torq_Relocation_create(
                    _builder, pending.sectionIndex, pending.byteOffset, 0xFFFFFFFF,
                    iree_hal_torq_RelocTarget_Section, index, value - addr
                ));
                resolved = true;
                break;
            }
        }
        if (resolved) {
            continue;
        }

        for (auto [id, addr, size] : _allocRanges) {
            if (value >= addr && value < addr + size) {
                _entry->resolved.push_back(iree_hal_torq_Relocation_create(
                    _builder, pending.sectionIndex, pending.byteOffset, 0xFFFFFFFF,
                    iree_hal_torq_RelocTarget_Alloc, id, value - addr
                ));
                resolved = true;
                break;
            }
        }
        if (!resolved) {
            llvm::errs() << "unresolved relocation: section " << pending.sectionIndex
                         << " offset 0x" << llvm::utohexstr(pending.byteOffset) << " value 0x"
                         << llvm::utohexstr(value) << "\n";
            return failure();
        }
    }

    // chain-link stubs: the jump target is the entry slot of the program
    // started right after this program's wait (0 when nothing follows — the
    // word is then a never-read terminator tail)
    for (auto &[descOp, stub] : _entry->chainStubs) {
        if (stub.linkOffset == 0) {
            // no chain-link word: the program's last block had no room for it
            continue;
        }
        uint32_t target = 0;
        auto targetIt = _entry->chainLinkTargets.find(descOp);
        if (targetIt != _entry->chainLinkTargets.end()) {
            target = targetIt->second;
        }
        _entry->resolved.push_back(iree_hal_torq_Relocation_create(
            _builder, stub.sectionIndex, stub.linkOffset, kLramAddrMask,
            iree_hal_torq_RelocTarget_LramDescriptor, 0, target
        ));
    }

    return success();
}

LogicalResult Serializer::serializeSections(func::FuncOp funcOp) {

    LLVM_DEBUG({ llvm::dbgs() << "---- serializing programs\n"; });
    // Walk the whole body (not just top-level ops): a program_code is expected at
    // function entry, but walking ensures a nested one is never silently skipped,
    // which would drop its binary from XRAM. serializeProgramCode then fails loudly
    // if such an op lacks an assigned XRAM address.
    if (funcOp
            .walk([&](torq_hl::ProgramCodeOp op) {
                return failed(serializeProgramCode(op)) ? WalkResult::interrupt()
                                                        : WalkResult::advance();
            })
            .wasInterrupted()) {
        return failure();
    }

    for (auto op : funcOp.getFunctionBody().getOps<torq_hl::CreateInvocationOp>()) {
        if (failed(serializeInvocation(op))) {
            return failure();
        }
    }

    for (auto op : funcOp.getFunctionBody().getOps<torq_hl::DescriptorOp>()) {
        if (failed(serializeDescriptor(op))) {
            return failure();
        }
    }

    return success();
}

FailureOr<Serializer::EntryPointRefs> Serializer::serializeEntryPoint(func::FuncOp funcOp) {

    auto maybeRuntimeProgram = serializeRuntimeProgram(funcOp);

    if (failed(maybeRuntimeProgram)) {
        return failure();
    }

    LLVM_DEBUG({ llvm::dbgs() << "---- serializing binding data\n"; });
    SmallVector<iree_hal_torq_Binding_ref_t> bindingRefs;
    _bindingRanges.clear();
    funcOp.walk([&](syna::torq_hl::MapBindingOp mapBindingOp) {
        auto sizeBytes = getEncodedTotalSizeBytes(mapBindingOp.getResult().getType());

        auto xramAddress = getXramAddress(mapBindingOp.getOperation()).value();
        _bindingRanges.emplace_back(bindingRefs.size(), xramAddress, sizeBytes);

        bindingRefs.push_back(iree_hal_torq_Binding_create(
            _builder, mapBindingOp.getBindingIndex().getZExtValue(), xramAddress,
            mapBindingOp.getOffset().getZExtValue(), sizeBytes, mapBindingOp.getIsReadOnly(),
            mapBindingOp.getIsWriteOnly(), mapBindingOp.getAddressConstantIndex(),
            static_cast<uint32_t>(mapBindingOp.getAddressIndexUnitBytes()),
            static_cast<uint32_t>(mapBindingOp.getAddressIndexMax())
        ));
    });

    // Scratch allocation ranges, for relocation target resolution
    if (clEmitRelocations) {
        _allocRanges.clear();
        funcOp.walk([&](memref::AllocOp allocOp) {
            auto maybeAddress = _addressResolver.getAddress(allocOp.getResult());
            if (!maybeAddress) {
                return;
            }
            auto bufferIds = allocOp->getAttrOfType<DenseI64ArrayAttr>("torq-buffer-ids");
            if (!bufferIds || bufferIds.empty()) {
                return;
            }
            _allocRanges.emplace_back(
                bufferIds[0], maybeAddress.value(),
                getEncodedTotalSizeBytes(allocOp.getResult().getType())
            );
        });
        if (failed(resolveRelocations())) {
            return failure();
        }
    }

    EntryPointRefs refs;
    refs.bindings = flatcc_builder_create_offset_vector_direct(
        _builder, bindingRefs.data(), bindingRefs.size()
    );
    refs.actions = *maybeRuntimeProgram;

    if (clEnableBufferDebugInfo) {
        refs.buffersDebugInfo = createBuffersDebugInfoVector(funcOp);
    }
    else {
        refs.buffersDebugInfo = iree_hal_torq_BufferDebugInfo_vec_create(_builder, nullptr, 0);
    }

    auto maybeHostCode = serializeHostCode(funcOp);

    if (failed(maybeHostCode)) {
        return failure();
    }
    refs.hostCode = *maybeHostCode;

    if (clEmitRelocations) {
        refs.relocations = flatcc_builder_create_offset_vector_direct(
            _builder, _entry->resolved.data(), _entry->resolved.size()
        );
        // NSS program boundaries the runtime may chain (empty: no chaining);
        // the generated create fails on a null reference, so pass an empty vector
        refs.chainBoundaries = iree_hal_torq_ChainBoundary_vec_create(_builder, nullptr, 0);
        if (!_entry->chainBoundaries.empty()) {
            refs.chainBoundaries = flatcc_builder_create_offset_vector_direct(
                _builder, _entry->chainBoundaries.data(), _entry->chainBoundaries.size()
            );
        }
    }

    return refs;
}

LogicalResult Serializer::serialize(ArrayRef<func::FuncOp> funcOps) {

    _entryRelocations.resize(funcOps.size());

    for (auto [funcOp, entry] : llvm::zip_equal(funcOps, _entryRelocations)) {
        _entry = &entry;
        if (failed(serializeSections(funcOp))) {
            return failure();
        }
    }

    LLVM_DEBUG({ llvm::dbgs() << "---- serializing global sections\n"; });
    auto moduleOp = funcOps.front()->getParentOfType<ModuleOp>();
    for (auto globalOp : moduleOp.getOps<memref::GlobalOp>()) {
        if (failed(processGlobalOp(globalOp))) {
            return failure();
        }
    }

    // version 2: one schedule in the image fields, baked addresses; version 4:
    // an entry point table with relocation records (poisoned placeholders)
    // per entry point
    SmallVector<EntryPointRefs> entryPoints;
    SmallVector<iree_hal_torq_EntryPoint_ref_t> entryPointRefs;
    for (auto [ordinal, funcOp] : llvm::enumerate(SmallVector<func::FuncOp>(funcOps))) {
        _entry = &_entryRelocations[ordinal];
        auto refs = serializeEntryPoint(funcOp);
        if (failed(refs)) {
            return failure();
        }
        entryPoints.push_back(*refs);
        if (clEmitRelocations) {
            auto name = funcOps.size() == 1 ? getDispatchName(moduleOp) : funcOp.getName().str();
            entryPointRefs.push_back(iree_hal_torq_EntryPoint_create(
                _builder, _builder.createString(name), ordinal, refs->bindings, refs->actions,
                refs->buffersDebugInfo, refs->hostCode, refs->relocations, refs->chainBoundaries
            ));
        }
    }

    // creates the top-level object
    auto codeRef =
        flatcc_builder_create_offset_vector_direct(_builder, _segments.data(), _segments.size());
    flatbuffers_vec_ref_t entryPointsRef = 0;
    if (clEmitRelocations) {
        entryPointsRef = flatcc_builder_create_offset_vector_direct(
            _builder, entryPointRefs.data(), entryPointRefs.size()
        );
    }
    auto executableName = _builder.createString(
        clEmitRelocations
            ? moduleOp->getParentOfType<iree_compiler::IREE::HAL::ExecutableOp>().getSymName()
            : StringRef(getDispatchName(moduleOp))
    );

    auto hwId = TorqHw::get().getHwId();
    uint32_t lramSize = TorqHw::get().getLramSize();

    iree_hal_torq_ExecutableDef_start_as_root(_builder);
    iree_hal_torq_ExecutableDef_executable_name_add(_builder, executableName);
    iree_hal_torq_ExecutableDef_code_add(_builder, codeRef);
    iree_hal_torq_ExecutableDef_hw_id_add(_builder, hwId);
    iree_hal_torq_ExecutableDef_lram_size_add(_builder, lramSize);
    if (clEmitRelocations) {
        iree_hal_torq_ExecutableDef_runtime_version_add(_builder, 4);
        iree_hal_torq_ExecutableDef_entry_points_add(_builder, entryPointsRef);
    }
    else {
        auto &refs = entryPoints.front();
        iree_hal_torq_ExecutableDef_runtime_version_add(_builder, 2);
        iree_hal_torq_ExecutableDef_bindings_add(_builder, refs.bindings);
        iree_hal_torq_ExecutableDef_actions_add(_builder, refs.actions);
        iree_hal_torq_ExecutableDef_buffers_debug_info_add(_builder, refs.buffersDebugInfo);
        iree_hal_torq_ExecutableDef_host_code_add(_builder, refs.hostCode);
    }
    iree_hal_torq_ExecutableDef_end_as_root(_builder);

    return success();
}

} // namespace mlir::syna::torq
