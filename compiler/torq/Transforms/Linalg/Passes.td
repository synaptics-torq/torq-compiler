// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef IREE_CODEGEN_SYNPHL_TO_HW_PASSES
#define IREE_CODEGEN_SYNPHL_TO_HW_PASSES

include "mlir/Pass/PassBase.td"
include "mlir/Rewrite/PassUtil.td"

def ApplyTorqWrapper : Pass<"torq-apply-wrapper", "mlir::ModuleOp"> {
    let summary = "Wrap model functions with external pre/postprocessing calls";
    let description = [{
        Loads an MLIR module whose public function definitions become the model's
        entry points. Declarations matching model definitions must have identical
        types; other declarations name external CSS functions. Calls to these
        external declarations become torq_hl.external_call operations, and
        calls to model functions and wrapper helpers are inlined. Original model
        definitions become private. Wrapper signatures use the model types after
        input conversion, including Torq dtype conversion.
    }];
    let constructor = "mlir::syna::torq::createApplyTorqWrapperPass()";
    let options = [Option<"wrapperFile", "wrapper-file", "std::string", "\"\"",
                                                "Path to the wrapper MLIR module">];
    let dependentDialects = ["func::FuncDialect", "torq_hl::TorqHLDialect"];
}

//===---------------------------------------------------------------------===//
// Torq type-conversion passes.
//===---------------------------------------------------------------------===//

def TorqConvertAllDTypes : Pass<"torq-convert-all-dtypes", "mlir::ModuleOp"> {
  let summary = "Runs the Torq dtype conversion pipeline";
  let description = [{
    Converts float16, float32, and int64 payloads to the Torq-preferred element
    types. When model I/O dtypes are preserved, boundary casts are inserted only
    after all internal dtype conversions have completed.
  }];
  let constructor = "mlir::syna::torq::createTorqConvertAllDTypesPass()";
  let dependentDialects = ["arith::ArithDialect"];
}

def TorqNarrowWeightConst : Pass<"torq-narrow-weight-const", "mlir::ModuleOp"> {
  let summary =
      "Narrows a signed-integer constant consumed by a sitofp weight cast to a sub-byte type";
  let description = [{
    Matches a linalg.generic that is a pure per-element `sitofp(iN constant) -> float`
    widening (identity maps, all-parallel, body just the cast) and, when every constant
    value fits a narrower packed sub-byte type (i2 [-2,1] / i4 [-8,7]), rewrites the
    constant and the cast's input to that type.

    The rewrite is local and value-preserving because the constant's only consumer is
    the widening cast, which absorbs the narrower input width; the packed constant stays
    a signless sub-byte int and the sitofp keeps the signedness.

    Signed only. An unsigned (uitofp) weight is left alone: the W-bus weight expand keys
    signedness off the weight dtype, so a signless sub-byte int is read back as signed
    and large unsigned values are corrupted.

    Gated to constants consumed as a matmul weight operand (operand 0 of a linalg
    contraction, through reshape casts). That is the only consumer that rides the
    Torq W-bus expand path (DEWR bit-stride load + on-load expand to bf16), which
    streams the packed sub-byte weight instead of i8/bf16 and cuts weight DMA.
    Narrowing a constant consumed anywhere else is pointless or worse: the cast would
    stay a standalone unpack that materializes the full bf16 weight to XRAM and
    reloads it, discarding the packing's DMA saving. Runs before dispatch formation so
    a narrowed weight flows into the matmul dispatch.
  }];
  let constructor = "mlir::syna::torq::createTorqNarrowWeightConstPass()";
  let dependentDialects = ["arith::ArithDialect", "linalg::LinalgDialect"];
}

def ConvertNhwcOpToNchw :
    InterfacePass<"torq-convert-nhwc-op-to-nchw",
                  "mlir::FunctionOpInterface"> {

    let summary = "Converts NHWC linalg conv/pool/depthwise ops to their NCHW equivalents";

    let description = [{
        Transforms linalg.conv_2d_nhwc_hwcf, linalg.depthwise_conv_2d_nhwc_hwc, and
        linalg.pooling_nhwc_max (and their fused clusters of bias/rescale generics)
        into the corresponding NCHW variants. Input and output transposes are inserted
        to preserve the external NHWC interface.

        This pass should run after all fusion opportunities (e.g. bias add, rescale)
        have been applied so that the cluster walk sees the fully fused graph.
    }];

    let constructor =
        "mlir::syna::torq::createConvertNhwcOpToNchwPass()";

    let dependentDialects = [
        "linalg::LinalgDialect",
        "tensor::TensorDialect",
        "arith::ArithDialect"
    ];
}

def FoldUnitExtentWrapper :
    InterfacePass<"torq-fold-unit-extent-wrapper",
                  "mlir::FunctionOpInterface"> {

    let summary = "Folds IREE 3.10's rank-5 depthwise reshape wrapper back to rank-4";

    let description = [{
        Folds the cosmetic tensor.expand_shape / linalg.generic / tensor.collapse_shape
        triple that IREE 3.10's hwcm decomposition wraps around a multiplier-M=1
        depthwise (rank 4 -> 5 -> 4) into a single rank-4 linalg.generic.

        Runs immediately before torq-convert-nhwc-op-to-nchw so that the 4D-only
        NHWC->NCHW conversion always sees a uniform rank-4 chain. See #1412.

        The type-conversion pipeline also runs it before dispatch formation with
        rank restoration enabled, which additionally folds the mirrored
        tensor.collapse_shape / linalg.generic / tensor.expand_shape round trip
        (e.g. the importer's singleton-axis Gather -> unary -> Unsqueeze chain)
        into the generic at the higher rank. Both reshapes must only add or
        remove size-1 dims.
    }];

    let constructor =
        "mlir::syna::torq::createFoldUnitExtentWrapperPass()";

    let dependentDialects = [
        "linalg::LinalgDialect",
        "tensor::TensorDialect"
    ];
}

def CollapseUnrolledConcat :
    InterfacePass<"torq-collapse-unrolled-concat",
                  "mlir::FunctionOpInterface"> {

    let summary = "Collapses high-fan-in concats of unit slices back into their source tensor";

    let description = [{
        Rewrites each maximal run of two or more adjacent `tensor.extract_slice`
        operands of a `tensor.concat` (>= 32 operands) that are consecutive
        unit slices of a common static source into the source tensor
        itself when the run covers the whole source extent on the concat dim,
        or into a single extract of the run's extent otherwise. Non-slice
        operands keep their place and order.

        Runs function-level before dispatch formation, while the per-element
        extracts are still clean `tensor.extract_slice` ops; after dispatch
        creation they are materialized as strided loads from the source
        binding and the source structure is no longer expressible.
    }];

    let constructor =
        "mlir::syna::torq::createCollapseUnrolledConcatPass()";

    let options = RewritePassUtils.options;

    let dependentDialects = [
        "tensor::TensorDialect"
    ];
}

def OptimizeLinalgForTorq :
    InterfacePass<"torq-optimize-linalg-for-torq",
                  "mlir::FunctionOpInterface"> {

    let summary = "Rewrites linalg operations in a form more suitable for execution on Torq";

    let constructor =
        "mlir::syna::torq::createOptimizeLinalgForTorqPass()";

    let options = RewritePassUtils.options;

    let dependentDialects = [
        "linalg::LinalgDialect"
    ];
}

def OptimizeTransposeLayout :
    InterfacePass<"torq-optimize-transpose-layout",
                  "mlir::FunctionOpInterface"> {

    let summary = "Optimize layout transposes by forward propagation through elementwise chains";

    let description = [{
        Optimizes NHWC<->NCHW layout transposes by creating transpose pairs around
        layout-agnostic operations, then relying on canonicalization to eliminate
        redundant pairs. This moves transposes closer to operations that actually
        require specific layouts.

        The pass uses dataflow analysis to identify operations that can propagate
        transpose permutations. For each such operation, it creates inverse transpose
        pairs (before and after) and transforms the operation to work in the
        inverse-permuted layout. Canonicalization then removes adjacent transpose pairs

        Strategy: Temporarily increase transposes, then let canonicalization clean up.

        Example transformation:
          transpose(NCHW->NHWC) -> elementwise -> elementwise -> conv(requires NCHW)

        After creating transpose pairs:
          inv_transpose(NHWC->NCHW) -> transpose(NCHW->NHWC) ->
          inv_transpose(NHWC->NCHW) -> elementwise_transformed -> fwd_transpose(NCHW->NHWC) ->
          inv_transpose(NHWC->NCHW) -> elementwise_transformed -> fwd_transpose(NCHW->NHWC) ->
          inv_transpose(NHWC->NCHW) -> conv(requires NCHW) -> fwd_transpose(NCHW->NHWC)

        After canonicalization (adjacent pairs cancel):
          elementwise_transformed -> elementwise_transformed -> conv(requires NCHW)
    }];

    let constructor =
        "mlir::syna::torq::createOptimizeTransposeLayoutPass()";

    let options = RewritePassUtils.options;

    let dependentDialects = [
        "linalg::LinalgDialect",
        "tensor::TensorDialect"
    ];
}

def AnnotateLinalgAffinities :
    Pass<"torq-annotate-linalg-affinities",
                  "mlir::ModuleOp"> {

    let summary = "Annotate linalg operations with executor affinity attributes";

    let constructor =
        "mlir::syna::torq::createAnnotateLinalgAffinitiesPass()";

    let dependentDialects = [
        "linalg::LinalgDialect"
    ];
}

def OutlineTorqDispatches : Pass<"outline-torq-dispatches", "mlir::ModuleOp"> {
  let summary = "Create dispatch regions for Torq execution";
  let description = [{
    This pass creates fused large regions with as many torq operations as possible
    to be compatible with the Torq backend's dispatch model.
  }];
  let constructor = "mlir::syna::torq::createOutlineTorqDispatchesPass()";
}

def AnnotateTiedOperands : Pass<"torq-annotate-tied-operands", "mlir::ModuleOp"> {
  let summary = "Annotate function results with iree.abi.tied for in-place buffer reuse";
  let description = [{
    Identifies function outputs that are derived from function inputs with
    matching tensor types and annotates them with `iree.abi.tied = N`, where N
    is the index of the corresponding input operand.

    NOTE: The analysis is conservative; Ambiguous cases (multiple candidate arguments
    with the same type) are left unannotated.
  }];
  let constructor = "mlir::syna::torq::createAnnotateTiedOperandsPass()";
}

def MakeSingleDispatch :
    InterfacePass<"torq-make-single-dispatch", "mlir::FunctionOpInterface"> {
  let summary = "Move the compute of a function into one flow.dispatch.region";
  let description = [{
    Forms one dispatch per function so that the whole graph is fused and
    scheduled in one executable. Ops at the function boundary (ABI ops, static
    reshapes of inputs or outputs) stay outside. Dynamic dims of the dispatch
    results, and scalars used outside the dispatch, are computed before the
    dispatch from values defined outside it. That copy starts from
    `util.optimization_barrier`s on its leaf scalars, so the dispatch keeps its
    own index math and captures only the dims it reads, not derived values.
  }];
  let constructor = "mlir::syna::torq::createMakeSingleDispatchPass()";
  let dependentDialects = [
    "affine::AffineDialect",
    "mlir::iree_compiler::IREE::Flow::FlowDialect",
    "mlir::iree_compiler::IREE::Util::UtilDialect",
  ];
}

def UnrollStaticScfForLoops :
    InterfacePass<"torq-unroll-static-scf-for-loops",
                  "mlir::FunctionOpInterface"> {

    let summary = "Fully unroll scf.for loops with statically known bounds";

    let description = [{
        Runs at the linalg-on-tensors level, before IREE's dispatch creation.

        IREE otherwise turns an scf.for whose body is a single dispatch into a
        host-side loop that re-dispatches the same executable with different
        workload ordinal values. The torq backend does not support dispatches
        parameterised on a runtime workload ordinal, so we pre-unroll static
        loops (notably the per-timestep loop produced by torch-mlir for
        onnx.GRU / onnx.LSTM / onnx.RNN) and let each iteration become an
        independent dispatch with all offsets baked in as constants.
    }];

    let constructor =
        "mlir::syna::torq::createUnrollStaticScfForLoopsPass()";

    let dependentDialects = [
        "arith::ArithDialect",
        "scf::SCFDialect"
    ];
}

def SinglePixelConvToMatmul :
    InterfacePass<"torq-single-pixel-conv-to-matmul",
                  "mlir::FunctionOpInterface"> {

    let summary = "Rewrite 1x1 convolutions over a single pixel as matmuls";

    let description = [{
        Rewrites linalg.conv_2d_nhwc_hwcf(_q) with a [N, 1, 1, C] input and a
        [1, 1, C, F] filter as linalg.(quantized_)matmul on [N, C] x [C, F].

        The TOSA import of TFLite FULLY_CONNECTED produces this convolution.
        Lowered as a convolution it runs on the conv kernel, which is far
        slower than the fully-connected kernel the matmul lowers to.
    }];

    let constructor =
        "mlir::syna::torq::createSinglePixelConvToMatmulPass()";

    let dependentDialects = [
        "arith::ArithDialect",
        "linalg::LinalgDialect",
        "tensor::TensorDialect"
    ];
}

def DecomposeConvToSpaceToDepth :
    InterfacePass<"torq-decompose-conv-to-space-to-depth",
                  "mlir::FunctionOpInterface"> {

    let summary = "Decomposes large-kernel conv2d into SpaceToDepth reshape + smaller conv";

    let description = [{
        Matches linalg.conv_2d_nchw_fchw ops whose kernel height or width exceeds
        the HW-efficient threshold (default: 7) and rewrites them as a SpaceToDepth
        reshape followed by a convolution with a smaller kernel.

        Block sizes bH and bW are chosen independently per axis as the largest
        divisor of (kDim, stride, inputDim) that satisfies kDim/b <= 7 and
        stride/b <= 2. The pattern fires only when at least one axis benefits.

        Transformation:
          input  [N, C, H, W]      -> s2d_input  [N, C*bH*bW, H/bH,  W/bW ]
          filter [F, C, kH, kW]    -> s2d_filter [F, C*bH*bW, kH/bH, kW/bW]
          conv(stride=[sH,sW])     -> conv(stride=[sH/bH, sW/bW])

        Both input and filter are reshaped with the same SpaceToDepth transform
        ([N,C,H,W] -> expand -> transpose -> collapse), so the convolution result
        is numerically identical to the original.

        Preconditions: dilation==1, kH%bH==0, kW%bW==0, sH%bH==0, sW%bW==0,
        H%bH==0, W%bW==0.

        Before that, the pass thins the kernel-1 axes of the stride (2, 2)
        conv2d and depthwise convs that the stride-2 kernels do not run
        correctly: the conv reads every second element of these axes with a
        stride of 1 (ThinUnitKernelStride2ConvPattern.cpp).

        The pass also rewrites depthwise conv strides on axes with one output
        (UnitOutputStrideConvPattern.cpp): every strided axis with one output
        gets stride (1, 1) and the image loses unread elements at its end; a
        stride (1, 2) conv with one output row gets stride (2, 2) when its
        kernel fits the stride-2 lowering.
    }];

    let constructor =
        "mlir::syna::torq::createDecomposeConvToSpaceToDepthPass()";

    // The S2D fold marks its constants with a torq_hl executor attribute.
    let dependentDialects = [
        "linalg::LinalgDialect",
        "tensor::TensorDialect",
        "arith::ArithDialect",
        "mlir::syna::torq_hl::TorqHLDialect"
    ];
}

def SplitSmallChannelTranspose :
    InterfacePass<"torq-split-small-channel-transpose",
                  "mlir::FunctionOpInterface"> {

    let summary = "Split a small-channel layout transpose into two block transposes";

    let description = [{
        A transpose that swaps a group of rows (..., W) with a group of fewer than
        32 channels C, such as the NHWC->NCHW transpose of a 3-channel input,
        falls back to the element-by-element transpose kernel. It is rewritten
        as two transposes that both use the block kernel, with W split in blocks
        of b = 32 elements, or of a divisor b > 32 of W when W is not a multiple
        of 32:

          [B, R..., W, C] -expand-> [B, R..., W/b, b, C]
            T1 -> [B, b, C, R..., W/b]       (rows R...*W/b, cols b*C)
            T2 -> [B, C, R..., W/b, b]       (rows b, cols C*R...*W/b)
          -collapse-> [B, C, R..., W]

        T1 is emitted as a copy linalg.generic, so the canonicalizer does not
        fold the two transposes back into one.
    }];

    let constructor =
        "mlir::syna::torq::createSplitSmallChannelTransposePass()";

    let dependentDialects = [
        "linalg::LinalgDialect",
        "tensor::TensorDialect"
    ];
}

def RemoveIsNan :
    InterfacePass<"torq-remove-isnan",
                  "mlir::FunctionOpInterface"> {

    let summary = "Removes IsNaN checks from the graph";

    let constructor = "mlir::syna::torq::createRemoveIsNanPass()";

    let dependentDialects = [
        "linalg::LinalgDialect"
    ];
}

def BroadcastElementwiseInputs :
    InterfacePass<"torq-broadcast-elementwise-inputs",
                  "mlir::FunctionOpInterface"> {

    let summary = "Brings elementwise and select operands to the output rank";

    let description = [{
        Reshapes the operands of elementwise binary and select generics to the output rank.
        Some dimensions are explicitly broadcasted (depending on the op).
        Runs after torq-convert-nhwc-op-to-nchw
        so the layout conversion only sees unbroadcast operands.
    }];

    let constructor = "mlir::syna::torq::createBroadcastElementwiseInputsPass()";

    let dependentDialects = [
        "linalg::LinalgDialect",
        "tensor::TensorDialect",
        "arith::ArithDialect"
    ];
}

def TorqAnnotateTorqResources : Pass<"torq-annotate-torq-resources", "mlir::ModuleOp"> {

    let summary = "Annotates module with Torq stream.resources attribute";

    let description = [{
        Annotates the module with a `stream.resources` attribute that describes the
        alignment requirements of Torq buffers.
    }];

    let constructor =
        "mlir::syna::torq::createTorqAnnotateTorqResourcesPass()";

    let dependentDialects = [
        "iree_compiler::IREE::Stream::StreamDialect"
    ];
}

def RaiseResizeNearestNeighbor :
    InterfacePass<"torq-raise-resize-nearest-neighbor", "mlir::FunctionOpInterface"> {

    let summary = "Raise nearest-neighbor resize gathers to broadcast+collapse (NSS)";

    let description = [{
        The ONNX importer lowers nearest-neighbor Resize to a data-dependent
        tensor.extract gather inside a linalg.generic. The gather has no
        TilingInterface, so it falls to a CSS host kernel and overflows ITCM.
        Rewrite integer upscales as a broadcast + tensor.collapse_shape (each
        pixel repeated into an s x s block), which is tileable and runs on NSS.
        Must run before dispatch formation, while the gather is still a clean
        rank-4 linalg.generic.
    }];

    let constructor = "mlir::syna::torq::createRaiseResizeNearestNeighborPass()";

    let dependentDialects = [
        "mlir::linalg::LinalgDialect",
        "mlir::tensor::TensorDialect",
        "mlir::syna::torq_hl::TorqHLDialect"
    ];
}

#endif // IREE_CODEGEN_SYNPHL_TO_HW_PASSES
