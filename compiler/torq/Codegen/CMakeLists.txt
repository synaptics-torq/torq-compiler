# Copyright 2024 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

set(sources
    AnalyzeTensorSizesPass.cpp
    AnnotateDmaAndSliceCyclesPass.cpp
    AddDeallocationPass.cpp
    AssignAddressesPass.cpp
    AssignObjectsIdentifiersPass.cpp
    AssignOperationsToCpuProgramsPass.cpp
    AttachX86CpuObjectsPass.cpp
    ExecutorAssignmentPass.cpp
    BufferizationUtils.cpp
    BufferizePeeledForallInPlacePass.cpp
    CheckCssStackSizePass.cpp
    NarrowFloatSelectPass.cpp
    SwapSelectsToIfPass.cpp
    CoalesceElementwiseChainsPass.cpp
    FuseTransposeIntoGroupPass.cpp
    CompileCpuProgramsPass.cpp
    LowerCssExternalFunctionsPass.cpp
    ConvertTensorPadToLinalgPass.cpp
    DecomposeTensorConcatPass.cpp
    CompileNSSInvocationsPass.cpp
    CompileSliceInvocationsPass.cpp
    CompileTimeConstComputePass.cpp
    CompileInvocationUtils.cpp
    CompileTimeConstOutlinePass.cpp
    CompileTimeConstStubsPass.cpp
    CreateGlobalsPass.cpp
    EliminateRedundantLramLoadsPass.cpp
    EncodeTensorsPass.cpp
    MergeEmptyTensorPairsPass.cpp
    FoldBindingCastsIntoGenericPass.cpp
    FoldConvertPass.cpp
    ConvPoolKernelLayoutPass.cpp
    ConvPoolPaddingPasses.cpp
    LramAddressSpace.cpp
    LinalgSlicingPass.cpp
    LinalgTilePass.cpp
    TorqHLTilePass.cpp
    SwapConvertExtractSlicePass.cpp
    LowerArithConstantsPass.cpp
    LowerCallProgramToStartWaitPass.cpp
    LowerCdmaCopyToCallPass.cpp
    LowerDispatchLoadStoreToCdmaCopyPass.cpp
    LowerHostCopiesToNpuPass.cpp
    MapBindingsPass.cpp
    MarkHostExecutorPass.cpp
    MatmulTilingHeuristics.cpp
    OutlineCpuProgramsPass.cpp
    OutlineNSSProgramsPass.cpp
    OutlineSliceProgramsPass.cpp
    OutlineUtils.cpp
    OverlapNSSCodeLoadsPass.cpp
    PairDmaChannelsPass.cpp
    Passes.cpp
    PeelTileLoopsPass.cpp
    PrefetchInputsPass.cpp
    PrefetchPassUtils.cpp
    Pool.cpp
    PrefetchConstantLoadsPass.cpp
    ProfilingPass.cpp
    ReductionTilingPass.cpp
    ReplaceForLoopsWithMidIterationPass.cpp
    ResolveAddressesPass.cpp
    ResolveInvocationArgumentsPass.cpp
    ScalarsToTensorsPass.cpp
    SegmentNSSProgramsPass.cpp
    SinkDispatchLoadStoresPass.cpp
    SplitConstantsPass.cpp
    ScheduleSliceProgramsPass.cpp
    TORQLowerExecutableTargetPass.cpp
    TorqComprehensiveBufferizePass.cpp
    TileAndFusePass.cpp
    TileAndFuseUtils.cpp
    TilingUtils.cpp
    UnrollForallLoopsPass.cpp
    UnrollLoopPass.cpp
    VirtualMemory.cpp    
    AssignNSSProgramsAddressesPass.cpp
)

iree_tablegen_library(
  NAME
    PassesIncGen
  TD_FILE
    "Passes.td"
  OUTS
    --gen-pass-decls Passes.h.inc
)

iree_cc_library(
  NAME
    Codegen
  HDRS
    PassesDetail.h
    Passes.h
    Passes.h.inc
  SRCS
    ${sources}
  DEPS
    ::PassesIncGen
    MLIRSupport
    iree::compiler::Codegen::Common::TransformDialectInterpreterPass
    iree::compiler::Codegen::Dialect::Codegen::IR::IREECodegenDialect
    iree::compiler::Dialect::HAL::IR
    iree::compiler::Dialect::HAL::IR::HALDialect
    iree::compiler::Dialect::LinalgExt::IR
    iree::compiler::Dialect::LinalgExt::Transforms
    iree::compiler::Dialect::Util::Transforms
    iree::compiler::Utils
    iree::compiler::plugins::target::LLVMCPU::LLVMIRPasses
    MLIRFuncDialect
    MLIRFunctionInterfaces
    MLIRLinalgDialect
    MLIRLinalgTransforms
    MLIRLLVMCommonConversion
    MLIRLLVMDialect
    MLIRMemRefDialect
    MLIRPDLDialect
    MLIRPDLInterpDialect
    MLIRPass
    MLIRSCFDialect
    MLIRSCFToControlFlow
    MLIRSCFTransforms
    MLIRSCFUtils
    MLIRTensorDialect
    MLIRTensorTransforms
    MLIRTransforms
    MLIRVectorDialect
    MLIRVectorToLLVM
    MLIRVectorToSCF
    MLIRVectorTransforms
    iree::target::torq::Utils
    iree::target::torq::Conversions::TosaToLinalg
    iree::target::torq::Conversions::TosaToTorqHL
    iree::target::torq::Conversions::LinalgToTorqHL
    iree::target::torq::Conversions::TorqHLToTorqHW
    iree::target::torq::Transforms::Linalg::Transforms    
    iree::target::torq::Codegen::css_bootstrap::torq_kernel_riscv
    iree::target::torq::Codegen::torq_host_x86_objects
    iree::target::torq::Serialization::Serialization
)

add_subdirectory("css_bootstrap")

# Embed libclang_rt.builtins-x86_64.a inside the compiler binary via .incbin so
# AttachX86CpuObjectsPass can attach the archive bytes to host x86_64 dispatches
# without a file-system lookup. Same pattern as css_bootstrap/torq_kernel_riscv.
set(TORQ_HOST_X86_ARCHIVE
    "${CMAKE_SOURCE_DIR}/third_party/runtimes-prebuilt/libclang_rt.builtins-x86_64.a")
set_source_files_properties(host_x86_objects.S PROPERTIES
    OBJECT_DEPENDS "${TORQ_HOST_X86_ARCHIVE}")

iree_cc_library(
  NAME
    torq_host_x86_objects
  SRCS
    host_x86_objects.S
  DEFINES
    HOST_X86_ARCHIVE_PATH="${TORQ_HOST_X86_ARCHIVE}"
  PUBLIC
)
