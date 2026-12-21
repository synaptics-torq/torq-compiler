// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_CODEGEN_TORQ_PASSES
#define IREE_CODEGEN_TORQ_PASSES

include "mlir/Pass/PassBase.td"

//===---------------------------------------------------------------------===//
// TORQ passes (keep alphabetical)
//===---------------------------------------------------------------------===//

def AnnotateBatchSizes
    : Pass<"torq-annotate-batch-sizes", "mlir::iree_compiler::IREE::HAL::ExecutableVariantOp"> {

  let summary = "Annotate dispatches with one specialization range per --torq-batch-sizes size";

  let description = [{
    For each dispatch with a dynamic input size (the batched dim), marks a root
    op whose dynamic iteration dims are all the batched dim with
    `iree_codegen.specialization_ranges`, one range list per size, for
    `iree-codegen-specialize-exports` (ADR0011). Fails on a dispatch whose
    inputs have more than one dynamic size.
  }];

  let constructor = "mlir::syna::torq::createAnnotateBatchSizesPass()";

  let dependentDialects = [
    "mlir::iree_compiler::IREE::Codegen::IREECodegenDialect",
    "mlir::iree_compiler::IREE::Util::UtilDialect"
  ];
}

def AnalyzeTensorSizes
    : Pass<"torq-analyze-tensor-sizes", "ModuleOp"> {

  let summary = "Analyze tensor sizes in the module";
  
  let constructor = "mlir::syna::torq::createAnalyzeTensorSizesPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect"
  ];
}

def ConvertTensorPadToLinalg
    : Pass<"torq-convert-tensor-pad-to-linalg", "func::FuncOp"> {

  let summary = "Convert tensor.pad ops to linalg.generic + tensor.insert_slice";

  let description = [{
    Convert tensor.pad ops to linalg.generic + tensor.insert_slice so that
    IREE's LLVMCPU backend can compile them in standalone CPU programs.
  }];

  let constructor = "mlir::syna::torq::createConvertTensorPadToLinalgPass()";

  let dependentDialects = [
    "linalg::LinalgDialect",
    "tensor::TensorDialect"
  ];
}

def DecomposeTensorConcat
    : Pass<"torq-decompose-tensor-concat", "func::FuncOp"> {

  let summary = "Decompose tensor.concat ops to insert_slice form";

  let description = [{
    Decompose tensor.concat ops to a chain of tensor.insert_slice ops so that
    downstream destination-passing-style conversion can tie the tensor chain to
    the dispatch output buffer.
  }];

  let constructor = "mlir::syna::torq::createDecomposeTensorConcatPass()";

  let dependentDialects = [
    "tensor::TensorDialect"
  ];
}

// The five conv/pool kernel passes run after tiling, on the torq_hl conv2d, depthwise_conv2d and
// max_pool2d ops of each tile, in this order: the four padding passes, then the kernel layout.

def AlignStride2ConvPoolPadding
    : InterfacePass<"torq-align-stride2-conv-pool-padding", "mlir::FunctionOpInterface"> {

  let summary = "Gives stride-2 ops with an even kernel the leading padding their kernels support.";
  let description = [{
    Prepends explicit padding to the input of a stride-2 op with an even kernel whose leading
    padding the kernels don't support, and slices off the extra outputs.
  }];

  let constructor = "mlir::syna::torq::createAlignStride2ConvPoolPaddingPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def LegalizeStride2ConvPadding
    : InterfacePass<"torq-legalize-stride2-conv-padding", "mlir::FunctionOpInterface"> {

  let summary = "Gives stride-2 convs and depthwise convs the windows their pads describe.";
  let description = [{
    The stride-2 conv and depthwise kernels read each output window from a fixed input offset,
    whatever the pads say. Rewrites each static stride-2 conv or depthwise conv whose pads the
    kernels don't express into an op on an even, possibly grown input whose pads give the kernels
    the same windows, and extracts the original outputs. The later padding passes skip these ops.
  }];

  let constructor = "mlir::syna::torq::createLegalizeStride2ConvPaddingPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect",
    "mlir::linalg::LinalgDialect",
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def EvenStride2ConvPoolInputs
    : InterfacePass<"torq-even-stride2-conv-pool-inputs", "mlir::FunctionOpInterface"> {

  let summary = "Pads the odd H or W of stride-2 op inputs to an even size.";
  let description = [{
    The stride-2 kernels need an even input height and width. Adds explicit padding to an odd
    one, converting the op to SAME padding where needed, and slices the output back.
  }];

  let constructor = "mlir::syna::torq::createEvenStride2ConvPoolInputsPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def ConvPoolSamePadding
    : InterfacePass<"torq-conv-pool-same-padding", "mlir::FunctionOpInterface"> {

  let summary = "Converts conv and pool padding to the SAME padding their kernels support.";
  let description = [{
    Converts VALID and other unsupported paddings to SAME padding, adding explicit padding and
    slicing where needed, and aligns the H and W window phases of stride-2 max pools.
  }];

  let constructor = "mlir::syna::torq::createConvPoolSamePaddingPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def ConvPoolKernelLayout
    : InterfacePass<"torq-conv-pool-kernel-layout", "mlir::FunctionOpInterface"> {

  let summary = "Gives conv and pool ops the weight layout and input segmentation of their kernels.";
  let description = [{
    Runs after the conv/pool padding passes, on the final padding of each op.
  }];

  let constructor = "mlir::syna::torq::createConvPoolKernelLayoutPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect",
    "mlir::tensor::TensorDialect",
    "bufferization::BufferizationDialect"
  ];
}

def CheckCssStackSize
    : InterfacePass<"torq-check-css-stack-size", "mlir::FunctionOpInterface"> {

  let summary = "Checks that a CSS program doesn't exceed the stack size.";

  let constructor = "mlir::syna::torq::createCheckCssStackSizePass()";

  let dependentDialects = [
    "mlir::memref::MemRefDialect"
  ];
}

def SortInPlace
    : InterfacePass<"torq-sort-in-place", "mlir::FunctionOpInterface"> {

  let summary = "Make a bufferized sort write its result over its input buffer";

  let description = [{
    A bufferized iree_linalg_ext.sort reads its ins buffers and writes its outs
    buffers. For each operand whose input buffer and output buffer are
    memref.alloca values of the same type, where nothing uses the input buffer
    after the sort and nothing uses the output buffer before the sort, the pass
    replaces the output buffer with the input buffer. The sort then sorts the
    input buffer in place, and a CSS program needs one stack buffer for each
    operand instead of two.
  }];

  let constructor = "mlir::syna::torq::createSortInPlacePass()";

  let dependentDialects = [
    "mlir::memref::MemRefDialect"
  ];
}

def FoldBindingCastsIntoGeneric
    : InterfacePass<"torq-fold-binding-casts-into-generic", "mlir::FunctionOpInterface"> {

  let summary = "Fold the i1 casts at the bindings of a CPU program into its linalg.generic";

  let description = [{
    A CPU program reads and writes an i1 tensor through an i8 binding, with a
    tensor arith.trunci after the load and a tensor arith.extui before the store.
    The pass generalizes named Linalg ops that connect to these casts and moves
    the i8/i1 casts into the body of the linalg.generic, so that the operation
    reads and writes the binding data directly. The operation can then load and
    store its data in tiles.
  }];

  let constructor = "mlir::syna::torq::createFoldBindingCastsIntoGenericPass()";

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::tensor::TensorDialect"
  ];
}

def NarrowFloatSelect
    : InterfacePass<"torq-narrow-float-select", "mlir::FunctionOpInterface"> {

  let summary = "Narrow widened float selects (select(c, extf a, extf b) -> extf(select(c, a, b))) and fold exact float cast round trips (truncf(extf(x)) -> x).";

  let constructor = "mlir::syna::torq::createNarrowFloatSelectPass()";

  let dependentDialects = [
    "mlir::arith::ArithDialect"
  ];
}

def SwapSelectsToIf
    : InterfacePass<"torq-swap-selects-to-if", "mlir::FunctionOpInterface"> {

  let summary = "Lower the select-pair in-place swap motif (select(c,a,b)/select(c,b,a) feeding stores into the locations the operands were loaded from) into a conditional scf.if swap.";

  let constructor = "mlir::syna::torq::createSwapSelectsToIfPass()";

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::memref::MemRefDialect",
    "mlir::scf::SCFDialect"
  ];
}

def TORQLowerExecutableTarget
    :  Pass<"iree-torq-lower-executable-target-pass", "ModuleOp"> {

    let summary = "Lower the executable target to TORQ using one of the "
                "IREE::HAL::DispatchLoweringPassPipeline";
    let constructor = "mlir::syna::torq::createTORQLowerExecutableTargetPass()";

    // TODO: this list should be generated from the passes we call
    let dependentDialects = [
        "linalg::LinalgDialect",
        "memref::MemRefDialect",
        "bufferization::BufferizationDialect",
        "scf::SCFDialect",
        "syna::torq_hl::TorqHLDialect",
        "syna::torq_hw::TorqHWDialect",
        "mlir::tosa::TosaDialect"
    ];

}

def MapBindings
    : InterfacePass<"torq-map-bindings", "mlir::FunctionOpInterface"> {

    let summary = "Lower all the hal.interface.binding.subspan ops to torq_hl.map_binding ops";
    let constructor = "mlir::syna::torq::createMapBindingsPass()";

    let dependentDialects = ["iree_compiler::IREE::HAL::HALDialect",
                             "syna::torq_hl::TorqHLDialect",
                             "mlir::memref::MemRefDialect"];
}

def FinalizeBatchSizes
    : Pass<"torq-finalize-batch-sizes", "mlir::iree_compiler::IREE::HAL::ExecutableVariantOp"> {

  let summary = "Make specialized exports static and fail calls with unsupported sizes";

  let description = [{
    Runs after `iree-codegen-specialize-exports` and canonicalization. Gives
    the bindings of every specialized export static types, taking output sizes
    from the stored values, and fails if a size is not derived from the
    batched dim. The dynamic fallback export gets an empty body and a workload
    count region that fails the call in host code (ADR0011).
  }];

  let constructor = "mlir::syna::torq::createFinalizeBatchSizesPass()";

  let dependentDialects = [
    "mlir::arith::ArithDialect",
    "mlir::iree_compiler::IREE::Util::UtilDialect"
  ];
}

def ReflectBatchSizes : Pass<"torq-reflect-batch-sizes", "ModuleOp"> {

  let summary = "Record --torq-batch-sizes in the reflection of every entry point";

  let description = [{
    Adds `torq.batch_sizes` (the sizes as a comma-separated string) to the
    `iree.reflection` of every ABI entry point, so the runtime reads the
    compiled sizes from the module instead of a side file (ADR0011).
  }];

  let constructor = "mlir::syna::torq::createReflectBatchSizesPass()";
}

def LowerArithConstants
    : InterfacePass<"torq-lower-arith-constants", "mlir::FunctionOpInterface"> {

    let summary = "Lower all the arith.constant ops to torq_hl.const ops";
    let constructor = "mlir::syna::torq::createLowerArithConstantsPass()";

    let dependentDialects = [
        "bufferization::BufferizationDialect",
        "syna::torq_hl::TorqHLDialect"
    ];
}

def OutlineSlicePrograms :
    InterfacePass<"torq-outline-slice-programs",
         "mlir::FunctionOpInterface"> {
  let summary = "Wrap all operators that run on slices into slice programs";
  let constructor =
      "mlir::syna::torq::createOutlineSliceProgramsPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect"
    ];
}

def UnrollForallLoops :
    InterfacePass<"torq-unroll-forall-loops",
         "mlir::FunctionOpInterface"> {
  let summary = "Unroll scf.forall loops used for slice parallelism";
  let constructor =
      "mlir::syna::torq::createUnrollForallLoopsPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect"
    ];
}

def ScheduleSlicePrograms :
    InterfacePass<"torq-schedule-slice-programs",
         "mlir::FunctionOpInterface"> {
  let summary = "Assign executor IDs to slice start_program operations";
  let constructor =
      "mlir::syna::torq::createScheduleSliceProgramsPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect"
    ];
}

def AssignOperationsToCpuPrograms : Pass<"torq-assign-operations-to-cpu-programs", "ModuleOp"> {

  let summary = "Create programs for the CPUs (CSS/host)";
  let description = "Moves suitable operations into CPU programs that will be later outlined";

  let constructor = "mlir::syna::torq::createAssignOperationsToCpuProgramsPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect"
  ];

  let options = [
    Option<"disableCSS", "disable-css", "bool",
              /*default=*/"false",
             "Do not execute operations on CSS">,
    Option<"disableHost", "disable-host", "bool",
            /*default=*/"false",
            "Do not execute operations on the host">
  ];

}


def OutlineCpuPrograms :
    Pass<"torq-outline-cpu-tasks", "ModuleOp"> {
  let summary = "Wrap code that needs to run on CSS or host into func.func operators";
  let constructor = "mlir::syna::torq::createOutlineCpuProgramsPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect"
  ];

}

def LowerCssExternalFunctions : Pass<"torq-lower-css-external-functions", "ModuleOp"> {
    let summary = "Lower bufferized external CSS calls to statically linked pointer-only LLVM calls";
    let constructor = "mlir::syna::torq::createLowerCssExternalFunctionsPass()";
    let dependentDialects = [
        "arith::ArithDialect", "LLVM::LLVMDialect", "memref::MemRefDialect",
        "syna::torq_hl::TorqHLDialect"
    ];
}

def CompileCpuPrograms :
    Pass<"torq-compile-css-tasks", "ModuleOp"> {
  let summary = "Compile all the CSS tasks source code to a binary";
  let constructor = "mlir::syna::torq::createCompileCpuProgramsPass()";

  let dependentDialects = [
    "iree_compiler::IREE::HAL::HALDialect"
  ];
}

def AttachX86CpuObjects :
    Pass<"torq-attach-x86-cpu-objects",
         "::mlir::iree_compiler::IREE::HAL::ExecutableOp"> {
  let summary = "Attach a hal.executable.object to every x86_64 host-CPU variant";
  let description = [{
    For every `hal.executable.variant` whose target triple is `x86_64-*`, attach
    an `#hal.executable.object<{path = "libclang_rt.builtins-x86_64.a", data = ...}>`
    entry to its `objects` attribute. IREE's LLVMCPU plugin links that archive
    at the link stage, supplying soft-float helpers like `__truncsfbf2` that
    LLVM emits when lowering `int -> bf16` casts on CPUs without native bf16.

    The archive bytes are embedded inside the compiler binary at build time via
    `.incbin` (see `host_x86_objects.S`), so the pass needs neither an external
    archive name option nor a `--iree-hal-executable-object-search-path` flag;
    the archive travels with the binary.

    Intended to be invoked via IREE's
    `--iree-hal-preprocess-executables-with=builtin.module(torq-attach-x86-cpu-objects)`
    flag. The `builtin.module(...)` wrapper is a trigger marker; the inner
    pipeline is anchored at `hal.executable`.
  }];
  let constructor = "mlir::syna::torq::createAttachX86CpuObjectsPass()";

  let dependentDialects = [
    "iree_compiler::IREE::HAL::HALDialect"
  ];
}

def SizeSliceCodeSections :
    InterfacePass<"torq-size-slice-code-sections",
         "mlir::FunctionOpInterface"> {
  let summary = "Shrink slice invocation code sections to their compiled size";
  let description = [{
    Slice invocations reserve an upper-bound XRAM code section when they are
    outlined. Compile each slice program once (its size does not depend on the
    XRAM address) and shrink the section to the exact CFG + NDL size before XRAM
    addresses are assigned, so the XRAM footprint of a network is not dominated by
    unused code reservations.
  }];
  let constructor = "mlir::syna::torq::createSizeSliceCodeSectionsPass()";
  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect"
  ];
}

def CompileSliceInvocations :
    InterfacePass<"torq-compile-slice-invocations",
         "mlir::FunctionOpInterface"> {
  let summary = "Compile slice invocation operations";
  let constructor = "mlir::syna::torq::createCompileSliceInvocationsPass()";
  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect"
  ];
}

def CompileNSSInvocations :
    InterfacePass<"torq-compile-nss-invocations", "mlir::FunctionOpInterface"> {
  let summary = "Compile all the NSS invocations";
  let constructor = "mlir::syna::torq::createCompileNSSInvocationsPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect",
    "syna::torq_hw::TorqHWDialect"
  ];
}

def LowerCallProgramToStartWait :
    InterfacePass<"torq-lower-css-calls-to-start-wait",
         "mlir::FunctionOpInterface"> {

  let summary = "Converts all torq_hl.call instructions to torq_hl.css_start and torq_hl.css_wait";
  let constructor = "mlir::syna::torq::createLowerCallProgramToStartWaitPass()";

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect"
  ];
}

def LowerHostCopiesToNpu :
    InterfacePass<"torq-lower-host-copies-to-npu",
         "mlir::FunctionOpInterface"> {

  let summary = "Lower host-side memory copies to NPU operations";
  let constructor = "mlir::syna::torq::createLowerHostCopiesToNpuPass()";
  let options=[
    Option<"lramSize", "lram-size", "int64_t",
           /*default=*/"0",
           "Size of LRAM in bytes. Used to determine whether a copy can be done by the NPU or not">
  ];

  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def LowerCdmaCopyToCall :
    Pass<"torq-lower-cdma-copy-to-call", "ModuleOp"> {

    let summary = "Lower bufferized torq_hl.cdma_copy ops to calls of the cdmaCopy function of the CSS kernel";
    let constructor = "mlir::syna::torq::createLowerCdmaCopyToCallPass()";

    let dependentDialects = [
        "mlir::LLVM::LLVMDialect",
        "mlir::memref::MemRefDialect",
        "mlir::arith::ArithDialect",
        "mlir::scf::SCFDialect",
        "syna::torq_hl::TorqHLDialect"
    ];
}

def LowerDispatchLoadStoreToCdmaCopy :
    InterfacePass<"torq-lower-dispatch-load-store-to-cdma-copy",
         "mlir::FunctionOpInterface"> {

    let summary = "Lower iree_tensor_ext dispatch load/store ops to torq_hl.cdma_copy";
    let constructor = "mlir::syna::torq::createLowerDispatchLoadStoreToCdmaCopyPass()";

    let dependentDialects = [
        "mlir::tensor::TensorDialect",
        "syna::torq_hl::TorqHLDialect"
    ];
}

def OutlineNSSPrograms :
    InterfacePass<"torq-outline-nss-programs",
         "mlir::FunctionOpInterface"> {
  let summary = "Outlines NSS programs into torq_hl.program ops";
  let constructor =
      "mlir::syna::torq::createOutlineNSSProgramsPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect"
    ];

}

def SegmentNSSPrograms :
    InterfacePass<"torq-segment-nss-programs", "mlir::FunctionOpInterface"> {
  let summary = "Segment NSS programs into smaller blocks that fit the NSS block size";
  let constructor =
      "mlir::syna::torq::createSegmentNSSProgramsPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect"
    ];

}

def OverlapNSSCodeLoads :
    InterfacePass<"torq-overlap-nss-code-loads", "mlir::FunctionOpInterface"> {
  let summary = "Load NSS program code while the program before it runs";
  let description = [{
    Runs after torq-segment-nss-programs. An NSS program block loads the code it runs next (the
    next block of its program, or the first block of the next program) into the inactive code
    area. When the block ends by waiting for a program, this moves those loads before that wait,
    so the DMA runs while the program still runs. Only code loads move: the prefetch passes
    schedule the data loads, before the code loads exist.
  }];
  let constructor =
      "mlir::syna::torq::createOverlapNSSCodeLoadsPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect"
    ];

}

def AssignNSSProgramsAddresses :
    Pass<"torq-assign-nss-programs-addresses", "mlir::ModuleOp"> {
  let summary = "Measure NSS program sizes and assign their XRAM addresses";
  let description = [{
    Compiles each NSS program once to measure its real block sizes, shrinks the
    code sections, packs the programs in XRAM, and updates the code block loads with the assigned addresses.

    The measuring compile serializes the lowered torq_hw tasks, so the pass must
    run after ConvertNssProgramToTorqHw and ResolveAddresses. It runs immediately
    before CompileNSSInvocations. The functions of an executable with several exports
    pack their programs one after another in the one reserved range.
  }];
  let constructor =
      "mlir::syna::torq::createAssignNSSProgramsAddressesPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect",
        "syna::torq_hw::TorqHWDialect"
    ];

}

def ResolveInvocationArguments :
    InterfacePass<"torq-resolve-invocation-arguments",
         "mlir::FunctionOpInterface"> {
  let summary = "Copy in the invocation operation the arguments and executor id found in the corresponding torq_hl.start_program op";
  let constructor =
      "mlir::syna::torq::createResolveInvocationArgumentsPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect"
    ];

}

def PrefetchConstantLoads :
    InterfacePass<"torq-prefetch-constant-loads",
         "mlir::FunctionOpInterface"> {
  let summary = "Load constants into LRAM while the program before their consumer runs";
  let description = [{
    Moves the LRAM load of a constant in front of an earlier wait_program, so the
    DMA runs while that program computes: the nearest one, or one further back
    where the estimated idle time hides all of the load. Whether the loaded buffer
    then stays resident until its use is the LRAM plan's decision; the moves stay
    only when a plan exists for them. Runs only in the real pipeline: the tile-fit
    probe must not count on this overlap.
  }];
  let constructor =
      "mlir::syna::torq::createPrefetchConstantLoadsPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect",
        "mlir::memref::MemRefDialect"
    ];
}

def AssignLramAddresses :
    InterfacePass<"torq-assign-lram-addresses",
         "mlir::FunctionOpInterface"> {
  let summary = "Assign addresses to all ops that declare regions in LRAM";
  let constructor =
      "mlir::syna::torq::createAssignLramAddressesPass()";

  let options = [
    Option<"replan", "replan", "bool", /*default=*/"false",
           "Re-plan with forced compactions when a pinned buffer fragments LRAM. Real "
           "pipeline only: the tile-fit probe's tile never depends on one">,
    Option<"lramSize", "lram-size", "int64_t", /*default=*/"0",
           "Total LRAM pool size to place into, including the NSS program slots. 0 means "
           "the whole LRAM">
  ];

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect",
        "bufferization::BufferizationDialect"
    ];

}

def AssignDtcmItcmXramAddresses :
    Pass<"torq-assign-dtcm-itcm-xram-addresses", "mlir::ModuleOp"> {
  let summary = "Assign addresses to all ops that declare regions in DTCM, ITCM, and XRAM";
  let constructor =
      "mlir::syna::torq::createAssignDtcmItcmXramAddressesPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect",
        "bufferization::BufferizationDialect"
    ];

}

def ReductionTiling :
    InterfacePass<"torq-reduction-tiling",
         "mlir::FunctionOpInterface"> {
  let summary = "Tile linalg reductions for NSS descriptor and LRAM constraints";
  let constructor =
      "mlir::syna::torq::createReductionTilingPass()";

  let dependentDialects = [
        "arith::ArithDialect",
        "linalg::LinalgDialect",
        "scf::SCFDialect",
        "tensor::TensorDialect"
    ];
}

def TileAndFuse :
    InterfacePass<"torq-tile-and-fuse",
         "mlir::FunctionOpInterface"> {
  let summary = "Tile operations and fuse producers into the tiling loop";
  let constructor =
      "mlir::syna::torq::createTileAndFusePass()";

  let options = [
      Option<"sliceCount", "slice-count", "int64_t",
             /*default=*/"0",
             "Number of hardware slices available for slicing">
  ];

  let dependentDialects = [
        "linalg::LinalgDialect",
        "bufferization::BufferizationDialect",
    ];

}

def PeelTileLoops :
    InterfacePass<"torq-peel-tile-loops",
         "mlir::FunctionOpInterface"> {
  let summary = "Peel iterations of tile loops, to make all shapes inside the loops static";
  let constructor =
      "mlir::syna::torq::createPeelTileLoopsPass()";

  let dependentDialects = [
        "linalg::LinalgDialect",
    ];

}

def ReplaceForLoopsWithMidIteration :
    InterfacePass<"torq-replace-for-loops-with-mid-iteration",
         "mlir::FunctionOpInterface"> {
  let summary = "Intended to run from inside the Tile and Fuse pass. Replace scf.for loops with their middle iteration.";
  let constructor =
      "mlir::syna::torq::createReplaceForLoopsWithMidIterationPass()";

  let dependentDialects = [
        "bufferization::BufferizationDialect",
        "linalg::LinalgDialect",
    ];

}

def TorqHLTileLargeInputs:
    InterfacePass<"torq-hl-tile-large-inputs",
                  "mlir::FunctionOpInterface"> {

    let summary = "Tile TorqHL ops whose input tensors exceed a size threshold";

    let description = [{
        After TorqHL conversion, tiles ops (conv, matmul, pool) whose any single
        input tensor element count exceeds --torq-hl-tile-input-size-threshold,
        using a fixed tile size per parallel domain.
    }];

    let constructor =
        "mlir::syna::torq::createTorqHLTileLargeInputsPass()";

    let dependentDialects = [
        "syna::torq_hl::TorqHLDialect",
        "::mlir::scf::SCFDialect"
    ];
}

def SwapConvertExtractSlice:
    InterfacePass<"torq-swap-convert-extract-slice",
                  "mlir::FunctionOpInterface"> {

    let summary = "Swap extract_slice(convert) to convert(extract_slice)";

    let description = [{
        After tiling, a tile's extract_slice often reads from a torq_hl.convert
        that converted its whole source tensor up front. Slices the conversion's
        pre-conversion input instead, so only the region a tile actually reads is
        ever converted.
    }];

    let constructor =
        "mlir::syna::torq::createSwapConvertExtractSlicePass()";

    let dependentDialects = [
        "syna::torq_hl::TorqHLDialect",
        "::mlir::tensor::TensorDialect"
    ];
}

def DtcmTile:
    InterfacePass<"torq-dtcm-tile",
                  "mlir::FunctionOpInterface"> {

    let summary = "Tile operations to fit in DTCM";

    let description = [{
        Tile the operations of a CSS program so that the data of one tile fits on the
        CSS stack, which is in DTCM.

        With check-only the pass does not tile. It only moves to the host the CSS
        operations that have no tile that fits. The dispatch function uses this mode
        before it outlines the CSS programs.
    }];

    let constructor =
        "mlir::syna::torq::createDtcmTilePass()";

    let options = [
        Option<"checkOnly", "check-only", "bool",
               /*default=*/"false",
               "Do not tile: only move to the host the operations that cannot be tiled to fit">
    ];

    let dependentDialects = [
        "::mlir::linalg::LinalgDialect"
    ];
}

def CoalesceElementwiseChains :
        InterfacePass<"torq-coalesce-elementwise-chains",
                      "mlir::FunctionOpInterface"> {
    let summary = "Coalesce pure-elementwise generic chains into one fuse group before slicing";

    let constructor =
        "mlir::syna::torq::createCoalesceElementwiseChainsPass()";

    let dependentDialects = [
        "linalg::LinalgDialect"
    ];
}

def FuseTransposeIntoGroup :
        InterfacePass<"torq-fuse-transpose-into-group",
                      "mlir::FunctionOpInterface"> {
    let summary = "Fuse a producer layout transpose into the group it feeds, before slicing";

    let constructor =
        "mlir::syna::torq::createFuseTransposeIntoGroupPass()";

    let dependentDialects = [
        "linalg::LinalgDialect"
    ];
}

def LinalgSlicing :
           InterfacePass<"torq-linalg-slicing",
                         "mlir::FunctionOpInterface"> {
    let summary = "Slice pattern-fuse-groups so that they can be parallelized.";

    let constructor =
        "mlir::syna::torq::createLinalgSlicingPass()";

    let options = [
        Option<"sliceCount", "slice-count", "int64_t",
               /*default=*/"0",
               "Number of hardware slices available for slicing">
    ];

    let dependentDialects = [
        "linalg::LinalgDialect",
        "tensor::TensorDialect",
        "scf::SCFDialect"
    ];
}

def PrefetchInputs :
    InterfacePass<"torq-prefetch-inputs",
         "mlir::FunctionOpInterface"> {
  let summary = "Reschedule the NSS stream over the target slices, the DMA engine and LRAM";
  let constructor =
      "mlir::syna::torq::createPrefetchInputsPass()";

  let options = [
      Option<"lramSize", "lram-size", "int64_t",
             /*default=*/"0",
             "Total LRAM pool size in bytes, matching AssignLramAddresses. "
             "0 means the full LRAM size.">
  ];

  // bufferization: the allocation passes that price an order run nested in this pass.
  let dependentDialects = [
        "bufferization::BufferizationDialect",
        "syna::torq_hl::TorqHLDialect"
    ];

}

def BufferizePeeledForallInPlace :
           InterfacePass<"torq-bufferize-peeled-forall-in-place",
                         "mlir::FunctionOpInterface"> {
    let summary = "Point a peeled slice-head forall's tensor.empty init at its output "
                  "destination so it bufferizes in place (drops a redundant copy).";

    let constructor =
        "mlir::syna::torq::createBufferizePeeledForallInPlacePass()";

    let dependentDialects = [
        "tensor::TensorDialect",
        "scf::SCFDialect"
    ];
}

def AddDeallocation :
    InterfacePass<"torq-add-deallocation",
         "mlir::FunctionOpInterface"> {
  let summary = "Add LRAM buffer deallocation ops when done using a buffer";
  let constructor =
      "mlir::syna::torq::createAddDeallocationPass()";

  let dependentDialects = [
        "syna::torq_hl::TorqHLDialect"
    ];

}

def AnnotateDmaAndSliceCycles :
        InterfacePass<"torq-annotate-dma-and-slice-cycles", "mlir::FunctionOpInterface"> {
    let summary = "Annotate DMA/CDMA transfers and slice tasks with estimated cycles/bytes";
    let constructor = "mlir::syna::torq::createAnnotateDmaAndSliceCyclesPass()";
    let dependentDialects = [
        "syna::torq_hl::TorqHLDialect",
        "syna::torq_hw::TorqHWDialect"
    ];
}

def Profiling:
    InterfacePass<"torq-profiling", "mlir::FunctionOpInterface"> {
        let summary = "Torq profiling pass";
        let constructor = "mlir::syna::torq::createProfilingPass()";
        let dependentDialects = [
            "syna::torq_hl::TorqHLDialect", "syna::torq_hw::TorqHWDialect"
        ];
}

def FoldConvert :
    InterfacePass<"torq-fold-convert", "mlir::FunctionOpInterface"> {
        let summary = "Fold tensor conversion operations";
        let constructor = "mlir::syna::torq::createFoldConvertPass()";
        let options=[
          Option<"lramSize", "lram-size", "int64_t",
                 /*default=*/"0",
                 "Size of LRAM in bytes. Used to determine whether a copy can be done by the NPU or not">,
          Option<"shareSliceInputs", "share-slice-inputs", "bool",
                 /*default=*/"false",
                 "Let the slices of an scf.forall share their slice-invariant input loads. Real "
                 "pipeline only: the tile-fit probe must keep counting one copy per slice">,
          Option<"shareSliceOutputs", "share-slice-outputs", "bool",
                 /*default=*/"false",
                 "Let the slices of an scf.forall collect their output in one LRAM tensor. Real "
                 "pipeline only: the tile-fit probe must keep counting one copy per slice">
        ];

        let dependentDialects = [
            "syna::torq_hl::TorqHLDialect"
        ];
}

def ResolveAddresses :
    InterfacePass<"torq-resolve-addresses", "mlir::FunctionOpInterface"> {
        let summary = "Computes all the addresses used by torq_hw operators and set them as attributes";
        let constructor = "mlir::syna::torq::createResolveAddressesPass()";
        let dependentDialects = [
            "syna::torq_hw::TorqHWDialect"
        ];
}

def AssignObjectsIdentifiers :
    InterfacePass<"torq-assign-object-indentifiers", "mlir::FunctionOpInterface"> {
        let summary = "Annotates runtime objects with their unique identifiers ";
        let constructor = "mlir::syna::torq::createAssignObjectsIdentifiersPass()";
        let dependentDialects = [
            "syna::torq_hl::TorqHLDialect",
            "syna::torq_hw::TorqHWDialect"
        ];
}

def PairDmaChannels :
    InterfacePass<"torq-pair-dma-channels", "mlir::FunctionOpInterface"> {
        let summary = "Run the input and output DMA channels at the same time";
        let description = [{
            The NPU has one DMA channel per direction and the NSS starts them together. The
            lowering gives every transfer its own task, so only one channel is ever busy. This
            moves an input into the task of an earlier output when its LRAM and XRAM ranges do
            not touch anything it moves over, including programs whose wait it crosses.
        }];
        let constructor = "mlir::syna::torq::createPairDmaChannelsPass()";
        let options = [
            Option<"lookahead", "lookahead", "unsigned", "16",
                   "How many tasks to look ahead for an input to pair with">
        ];
        let dependentDialects = [
            "syna::torq_hw::TorqHWDialect"
        ];
}

def EliminateRedundantLramLoads :
    InterfacePass<"torq-eliminate-redundant-lram-loads", "mlir::FunctionOpInterface"> {
        let summary = "Reuse LRAM buffers for repeated read-only loads within a region";
        let constructor = "mlir::syna::torq::createEliminateRedundantLramLoadsPass()";
        let options = [
          Option<"mode", "mode", "mlir::syna::torq::RedundantLramLoadsMode",
                 /*default=*/"mlir::syna::torq::RedundantLramLoadsMode::Block",
                 "Which loads to reuse",
                 [{::llvm::cl::values(
                   clEnumValN(mlir::syna::torq::RedundantLramLoadsMode::Block, "block",
                              "repeated loads within each block"),
                   clEnumValN(mlir::syna::torq::RedundantLramLoadsMode::BlockAndTagSliceLoops,
                              "block-and-tag-slice-loops",
                              "like block, and tag the loads of the slice loops (scf.forall) "
                              "for a later across-slice-loops run"),
                   clEnumValN(mlir::syna::torq::RedundantLramLoadsMode::AcrossSliceLoops,
                              "across-slice-loops",
                              "after the unroll, reuse a tagged load in a later slice loop"))}]>,
          Option<"prefetchRoom", "prefetch-room", "bool", /*default=*/"false",
                 "Keep a buffer for a later load only if it leaves room for the largest buffer of "
                 "its block, so that the next tile can be loaded while the slices compute">
        ];
        let dependentDialects = [
            "syna::torq_hl::TorqHLDialect"
        ];
}

def MergeEmptyTensorPairs :
    InterfacePass<"torq-merge-empty-tensor-pairs", "mlir::FunctionOpInterface"> {
        let summary = "Merge sibling tensor.empty pairs left behind by EliminateEmptyTensorsPass";
        let constructor = "mlir::syna::torq::createMergeEmptyTensorPairsPass()";
        let dependentDialects = [
            "tensor::TensorDialect"
        ];
}

def EncodeTensors :
    InterfacePass<"torq-encode-tensors", "mlir::FunctionOpInterface"> {
        let summary = "Encodes tensor data for torq_hl operations that require it";
        let constructor = "mlir::syna::torq::createEncodeTensorsPass()";
        let dependentDialects = [
            "syna::torq_hl::TorqHLDialect"
        ];
}

def ScalarsToTensors : 
    InterfacePass<"torq-scalars-to-tensors", "mlir::FunctionOpInterface"> {
        let summary = "Convert scalar values to tensors";
        let constructor = "mlir::syna::torq::createScalarsToTensorsPass()";
        let dependentDialects = [
            "tensor::TensorDialect"
        ];
}

def SplitConstants :
    InterfacePass<"torq-split-constants", "mlir::FunctionOpInterface"> {
  let summary = "Split large tensor constants at their extract_slice users";
  let constructor = "mlir::syna::torq::createSplitConstantsPass()";
  let dependentDialects = [
    "syna::torq_hl::TorqHLDialect",
    "mlir::memref::MemRefDialect"
  ];
}

def CompileTimeConstCompute : 
    InterfacePass<"torq-compile-time-const-compute", "mlir::FunctionOpInterface"> {
        let summary = "Compute values at compile time for operations marked as compile-time-const";
        let constructor = "mlir::syna::torq::createCompileTimeConstComputePass()";
        let dependentDialects = [
            "syna::torq_hl::TorqHLDialect",
            "tensor::TensorDialect"
        ];
}

def CompileTimeConstOutline : 
    InterfacePass<"torq-compile-time-const-outline", "mlir::FunctionOpInterface"> {
        let summary = "Outline operations marked as compile-time-const into separate functions";
        let constructor = "mlir::syna::torq::createCompileTimeConstOutlinePass()";
        let dependentDialects = [
            "syna::torq_hl::TorqHLDialect",
            "tensor::TensorDialect"
        ];
}

def CompileTimeConstStubs :
    InterfacePass<"torq-compile-time-const-stubs", "mlir::FunctionOpInterface"> {
        let summary = "Replace operations marked as compile-time-const with fake values";
        let constructor = "mlir::syna::torq::createCompileTimeConstStubsPass()";
        let dependentDialects = [
            "syna::torq_hl::TorqHLDialect",
            "tensor::TensorDialect"
        ];
}

def CreateGlobals :
    Pass<"torq-create-globals", "ModuleOp"> {
        let summary = "Replace all memref.alloc used in a dispatch with memref.global objects";
        let constructor = "mlir::syna::torq::createCreateGlobalsPass()";
        let dependentDialects = [
            "syna::torq_hl::TorqHLDialect"
        ];
}

def MarkHostExecutor :
    InterfacePass<"torq-mark-host-executor",
                  "mlir::FunctionOpInterface"> {

    let summary = "Mark host executor";

    let constructor =
        "mlir::syna::torq::createMarkHostExecutorPass()";

    let dependentDialects = [
        "linalg::LinalgDialect",
        "syna::torq_hl::TorqHLDialect"
    ];
}

def ExecutorAssignment :
    Pass<"torq-executor-assignment", "func::FuncOp"> {

    let summary = "Assign executors to operations based on capability profile";

    let description = [{
        Reads an executor assignment map (generated by Python capability profiler)
        and marks each operation with the appropriate executor (NSS/CSS/Host).
    }];

    let constructor = "mlir::syna::torq::createExecutorAssignmentPass()";

    let dependentDialects = [
        "linalg::LinalgDialect",
        "syna::torq_hl::TorqHLDialect"
    ];

    let options = [
        Option<"executorMapFile", "executor-map", "std::string",
               /*default=*/"\"\"",
               "Path to JSON file with executor assignments from runtime profiling">
    ];
}

def UnrollLoop:
    InterfacePass<"torq-unroll-loop",
                  "mlir::FunctionOpInterface"> {

    let summary = "Unroll loops";

    let description = [{
       Unroll loop
    }];

    let constructor =
        "mlir::syna::torq::createUnrollLoopPass()";

    let dependentDialects = [
        "::mlir::linalg::LinalgDialect",
        // "::mlir::scf::SCFDialect"
    ];
}

def SinkDispatchLoadStores:
    InterfacePass<"torq-sink-dispatch-load-stores",
                  "mlir::FunctionOpInterface"> {

    let summary = "Sink dispatch load/stores into loops";

    let description = [{
       Sink dispatch load/stores into loops to reduce the size of the memory required to process code.

       E.g.

         Before sinking:

         %3 = iree_tensor_ext.dispatch.tensor.load %0
         %6 = scf.for iter_args(%acc = %3) {
              %4 = tensor.extract_slice %acc, offsets ... sizes ...
              ...
              %5 = tensor.insert_slice %4 into %acc, offsets ... sizes ...
              scf.yield %5
         }
         iree_tensor_ext.dispatch.tensor.store %6, %0

         After sinking:

         scf.for {
              %3 = iree_tensor_ext.dispatch.tensor.load %0, offsets ... sizes ...
              ...
              iree_tensor_ext.dispatch.tensor.store %3, %0, offsets ... sizes ...
         }
    }];

    let constructor =
        "mlir::syna::torq::createSinkDispatchLoadStoresPass()";

    let dependentDialects = [
        "::mlir::tensor::TensorDialect"
    ];
}

#endif // IREE_CODEGEN_TORQ_PASSES
