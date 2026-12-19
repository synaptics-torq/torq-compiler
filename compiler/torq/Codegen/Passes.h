// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#pragma once

#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "mlir/Dialect/Bufferization/IR/BufferizableOpInterface.h"
#include "mlir/Dialect/Tosa/IR/TosaOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/StringRef.h"

namespace mlir::syna::torq {

// This message is emitted by AssignLramAddressesPass and recognized by
// TileAndFusePass as an indicating that a smaller tile is needed.
extern const std::string OUT_OF_MEMORY_MESSAGE;

// Set by TileAndFusePass on every tile-fit probe module. AssignLramAddressesPass then
// records the bytes an LRAM plan relocates (kLramPlanRelocatesAttr). When true, it also
// rejects an LRAM plan that relocates buffers, as if the tile did not fit.
inline constexpr llvm::StringLiteral kTileFitProbeAttr = "torq.tile_fit_probe";

// Set by AssignLramAddressesPass on a function of a tile-fit probe whose LRAM plan
// relocates buffers, to the number of bytes it relocates. Never set outside a probe.
inline constexpr llvm::StringLiteral kLramPlanRelocatesAttr = "torq.lram_plan_relocates";

// Set by TileAndFusePass on the module of a full-position tile check (see
// --torq-validate-tile-positions). AssignLramAddressesPass then re-plans its LRAM like in a
// real compile: the check asks whether the real compile can place the tile, and the peeled
// copies of every tile position can fragment LRAM in a way that only re-planning resolves.
inline constexpr llvm::StringLiteral kTileFitReplanAttr = "torq.tile_fit_replan";

// Set by TileAndFusePass on a tile-fit probe module (see --torq-probe-avoid-spills). With it,
// AssignLramAddressesPass counts the computed buffers that an LRAM plan spills (stores and
// loads back at a later op) as relocated.
inline constexpr llvm::StringLiteral kTileFitProbeCountSpillsAttr =
    "torq.tile_fit_probe_count_spills";

//===---------------------------------------------------------------------===//
// TORQ passes
//===---------------------------------------------------------------------===//

std::unique_ptr<OperationPass<ModuleOp>> createAnalyzeTensorSizesPass();

std::unique_ptr<OperationPass<func::FuncOp>> createConvertTensorPadToLinalgPass();

std::unique_ptr<OperationPass<func::FuncOp>> createDecomposeTensorConcatPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createAlignStride2ConvPoolPaddingPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createLegalizeStride2ConvPaddingPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createEvenStride2ConvPoolInputsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createConvPoolSamePaddingPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createConvPoolKernelLayoutPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createCheckCssStackSizePass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createSortInPlacePass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createFoldBindingCastsIntoGenericPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createNarrowFloatSelectPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createSwapSelectsToIfPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createCoalesceElementwiseChainsPass();
std::unique_ptr<InterfacePass<FunctionOpInterface>> createFuseTransposeIntoGroupPass();

std::unique_ptr<OperationPass<ModuleOp>> createTORQLowerExecutableTargetPass();
std::unique_ptr<OperationPass<iree_compiler::IREE::HAL::ExecutableVariantOp>>
createAnnotateBatchSizesPass();
std::unique_ptr<OperationPass<iree_compiler::IREE::HAL::ExecutableVariantOp>>
createFinalizeBatchSizesPass();
std::unique_ptr<OperationPass<ModuleOp>> createReflectBatchSizesPass();

std::unique_ptr<OperationPass<func::FuncOp>>
createExecutorAssignmentPass(StringRef executorMapPath = "");

std::unique_ptr<InterfacePass<FunctionOpInterface>> createMapBindingsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createLowerArithConstantsPass();

std::unique_ptr<OperationPass<ModuleOp>> createLowerCdmaCopyToCallPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createLowerDispatchLoadStoreToCdmaCopyPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createPrefetchConstantLoadsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createAssignLramAddressesPass(bool replan = false, int64_t lramSize = 0);

std::unique_ptr<OperationPass<ModuleOp>> createAssignDtcmItcmXramAddressesPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createOutlineSliceProgramsPass();

// Block: reuse repeated loads within each block. BlockAndTagSliceLoops: also tag the loads of
// scf.forall bodies for a later AcrossSliceLoops run, which, after UnrollForallLoops, reuses the
// loads of one slice loop in the next ones (see the pass).
enum class RedundantLramLoadsMode { Block, BlockAndTagSliceLoops, AcrossSliceLoops };

// Unit attribute an AcrossSliceLoops run sets on a function where it reused loads.
inline constexpr llvm::StringLiteral kSliceLoopLoadsReusedAttr = "torq.slice_loop_loads_reused";

// An AcrossSliceLoops run keeps loads only when they save at least this part (in percent) of the
// function's DMA-in bytes: with stream-schedule prefetching, TORQLowerExecutableTarget lowers
// each function that keeps some a second time without them, which costs compile time.
inline constexpr int64_t kMinSliceLoopReuseSavedPercent = 10;

// Unit attribute a BlockAndTagSliceLoops run without prefetchRoom sets on a function
// where a kept buffer leaves less LRAM free than the largest buffer of its block: with
// stream-schedule prefetching, TORQLowerExecutableTarget lowers it a second time with
// prefetchRoom, and keeps the faster version.
inline constexpr llvm::StringLiteral kPrefetchRoomDiffersAttr = "torq.prefetch_room_differs";

// With `prefetchRoom`, every buffer kept for a later load leaves room for the largest buffer of
// its block, so that the next tile can be loaded while the slices compute.
std::unique_ptr<InterfacePass<FunctionOpInterface>> createEliminateRedundantLramLoadsPass(
    RedundantLramLoadsMode mode = RedundantLramLoadsMode::Block, bool prefetchRoom = false
);

std::unique_ptr<InterfacePass<FunctionOpInterface>> createMergeEmptyTensorPairsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createUnrollForallLoopsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createBufferizePeeledForallInPlacePass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createScheduleSliceProgramsPass();

std::unique_ptr<OperationPass<ModuleOp>>
createAssignOperationsToCpuProgramsPass(bool disableCss = false, bool disableHost = false);

std::unique_ptr<OperationPass<ModuleOp>> createOutlineCpuProgramsPass();

std::unique_ptr<OperationPass<ModuleOp>> createLowerCssExternalFunctionsPass();

std::unique_ptr<OperationPass<ModuleOp>> createCompileCpuProgramsPass();

std::unique_ptr<OperationPass<iree_compiler::IREE::HAL::ExecutableOp>>
createAttachX86CpuObjectsPass();

std::unique_ptr<OperationPass<ModuleOp>> createCreateGlobalsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createCompileSliceInvocationsPass();
std::unique_ptr<InterfacePass<FunctionOpInterface>> createSizeSliceCodeSectionsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createCompileNSSInvocationsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createLowerCallProgramToStartWaitPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createLowerHostCopiesToNpuPass(int64_t lramSize = 0);

std::unique_ptr<InterfacePass<FunctionOpInterface>> createOutlineNSSProgramsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createSegmentNSSProgramsPass();
std::unique_ptr<InterfacePass<FunctionOpInterface>> createOverlapNSSCodeLoadsPass();

std::unique_ptr<OperationPass<ModuleOp>> createAssignNSSProgramsAddressesPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createLinalgSlicingPass(int64_t sliceCount = 0);
std::unique_ptr<InterfacePass<FunctionOpInterface>> createPrefetchInputsPass(int64_t lramSize = 0);

std::unique_ptr<InterfacePass<FunctionOpInterface>> createAddDeallocationPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createAnnotateDmaAndSliceCyclesPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createProfilingPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createResolveAddressesPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createReductionTilingPass(bool longReductionsOnly = false);

// The weight tiles TileAndFuse chose in the first export of an executable, reused by its other
// exports, so that split constants cut the same pieces of each weight in every export (ADR0012).
struct SharedWeightTiles {
    // Set while TileAndFuse runs on the export whose tiles the others reuse.
    bool record = true;
    // The tile of each weight operand, keyed by its shape and the weight constants it is computed
    // from (see WeightOperand in TileAndFusePass.cpp); its whole shape if the first export reads
    // it whole.
    DenseMap<Attribute, SmallVector<int64_t>> tiles;
    // The LRAM budget each tile was fitted against (percent, -1 for the whole LRAM).
    DenseMap<Attribute, int> budgets;
};

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createTileAndFusePass(int64_t sliceCount = 0, SharedWeightTiles *sharedWeightTiles = nullptr);

std::unique_ptr<InterfacePass<FunctionOpInterface>> createPeelTileLoopsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createReplaceForLoopsWithMidIterationPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createTorqHLTileLargeInputsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createSwapConvertExtractSlicePass();
// With checkOnly the pass does not tile: it only sends to the host the CSS operations that cannot
// be tiled to fit the CSS stack. The dispatch function uses this mode, the CSS program tiles.
std::unique_ptr<InterfacePass<FunctionOpInterface>> createDtcmTilePass(bool checkOnly = false);

std::unique_ptr<InterfacePass<FunctionOpInterface>> createResolveInvocationArgumentsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createAssignObjectsIdentifiersPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createPairDmaChannelsPass();

// Which buffers the slices of an scf.forall share (see FoldConvert). Real pipeline only.
// InputsAndOutputsAcrossLoops also keeps a load made in one scf.forall for a later scf.forall that
// loads the same data, instead of loading it again (see EliminateRedundantLramLoads). The slices
// share LRAM, so a later loop can read it from any slice.
enum class SliceBufferSharing { None, Inputs, InputsAndOutputs, InputsAndOutputsAcrossLoops };

std::unique_ptr<InterfacePass<FunctionOpInterface>> createFoldConvertPass(
    int64_t lramSize = 0, SliceBufferSharing sliceBufferSharing = SliceBufferSharing::None
);

std::unique_ptr<InterfacePass<FunctionOpInterface>> createEncodeTensorsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createScalarsToTensorsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createCompileTimeConstComputePass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createCompileTimeConstOutlinePass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createCompileTimeConstStubsPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createUnrollLoopPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createSplitConstantsPass();

void addTorqComprehensiveBufferizePasses(
    OpPassManager &funcPassManager,
    std::optional<bufferization::BufferizationOptions::AllocationFn> allocationFn,
    std::optional<bufferization::BufferizationOptions::MemCpyFn> memCpyFn,
    std::optional<bufferization::BufferizationOptions::DefaultMemorySpaceFn> memSpaceFn
);

std::unique_ptr<InterfacePass<FunctionOpInterface>> createMarkHostExecutorPass();

std::unique_ptr<InterfacePass<FunctionOpInterface>> createSinkDispatchLoadStoresPass();

/// How DMA is moved to overlap compute: --torq-prefetch-algorithm. The default, auto, is
/// stream-schedule on every chip.
enum class PrefetchAlgorithm { Auto, None, ConstantLoads, StreamSchedule };
PrefetchAlgorithm prefetchAlgorithm();

/// Whether the stream schedule (PrefetchInputs) is on. The matmul tile budget only
/// applies then.
bool prefetchInputsEnabled();

// When optimizeForTileAndFuse is true the pipeline is being executed inside
// Tile & Fuse, to check if the extracted IR fits in LRAM. Hence, we don't care
// so much about the result of the computation. For example, if all the
// iterations of an scf::ForOp have the same memory requirements, we can reduce
// it to a single iteration.
// Builds the tile-fit probe pipeline by default. `isRealPipeline` says the result is
// kept rather than thrown away: only then do the LRAM plan's re-planning and the
// constant-load prefetch run, since a probe that used them would report a tile as
// fitting when it only fits by their DMA. `sliceBufferSharing` is for the real pipeline
// only, see FoldConvert.
// `budgetPercent` is the part of LRAM the passes size against: a tile-fit probe for a
// smaller tile budget passes less than 100.
void addPassesPostTileAndFuseUpToAssignLramAddresses(
    OpPassManager &pipeline, bool optimizeForTileAndFuse = false, bool isRealPipeline = false,
    SliceBufferSharing sliceBufferSharing = SliceBufferSharing::None, int budgetPercent = 100
);

// The tail of the NSS pipeline: buffer deallocation, constant-load prefetch, and LRAM
// address assignment. `funcPm` must already
// be nested on the function op. `isRealPipeline` as above. `lramSize` is the total LRAM
// pool the allocator may place into, including the NSS program slots (0 = whole LRAM).
void addNssLramAllocationPasses(OpPassManager &funcPm, bool isRealPipeline, int64_t lramSize = 0);

//----------------------------------------------------------------------------//
// Registration
//----------------------------------------------------------------------------//

void registerCodegenTORQPasses();

} // namespace mlir::syna::torq
