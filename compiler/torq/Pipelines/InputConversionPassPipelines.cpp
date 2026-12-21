// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "InputConversionPassPipelines.h"

#include "torq/Codegen/Passes.h"
#include "torq/Conversions/LinalgToTorqHL/Passes.h"
#include "torq/Conversions/TosaToLinalg/Passes.h"
#include "torq/Conversions/TosaToTorqHL/Passes.h"
#include "torq/Dialect/TorqHL/TorqHLDialect.h"
#include "torq/Transforms/Linalg/Passes.h"
#include "torq/Transforms/TorqHL/Passes.h"
#include "torq/Transforms/Tosa/Passes.h"

#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"

#include "compiler/plugins/input/StableHLO/Conversion/Passes.h"
#include "compiler/plugins/input/TOSA/InputConversion/Passes.h"
#include "compiler/plugins/input/Torch/InputConversion/Passes.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Pass/PassRegistry.h"
#include "mlir/Transforms/Passes.h"
#include "torch-mlir/Conversion/TorchToLinalg/TorchToLinalg.h"
#include "torch-mlir/Dialect/Torch/Transforms/Passes.h"
#include "torch-mlir/Dialect/TorchConversion/Transforms/Passes.h"
#include "llvm/Support/Debug.h"

#define DEBUG_TYPE "iree-torq-pass-pipeline"

using namespace mlir::syna::torq_hl;

namespace mlir::syna::torq {

extern llvm::cl::opt<bool> clDisableSlices;

static llvm::cl::opt<std::string> clTorqWrapper(
    "torq-wrapper",
    llvm::cl::desc("MLIR module defining entry points that wrap the model with pre/postprocessing"),
    llvm::cl::init("")
);

//===----------------------------------------------------------------------===//
// -torq-torqhl-transformation-pipeline
//===----------------------------------------------------------------------===//

static llvm::cl::opt<bool> clDisableDispatchFusion(
    "torq-disable-dispatch-fusion", llvm::cl::desc("Disable fusion of dispatches into one"),
    llvm::cl::init(false)
);

static llvm::cl::opt<bool> clAnnotateTiedOperands(
    "torq-enable-annotate-tied-operands",
    llvm::cl::desc("Annotate function results with iree.abi.tied for in-place buffer reuse "
                   "(e.g. KV-cache in autoregressive decoding)"),
    llvm::cl::init(false)
);

static llvm::cl::opt<bool> clEliminateInputQuantizePrefix(
    "torq-eliminate-input-quantize-prefix",
    llvm::cl::desc("Accept NCHW i8 image samples (UINT8 pixels minus 128) instead of the "
                   "fp32->int8 input quantization prefix, preserving the layout transpose"),
    llvm::cl::init(false)
);

void buildTosaTransformPassPipeline(OpPassManager &passManager) {

    if (clEliminateInputQuantizePrefix)
        passManager.addNestedPass<func::FuncOp>(createEliminateInputQuantizePrefixPass());

    // rewrite TOSA in a form the Torq kernels support, before the upstream TOSA decompositions
    passManager.addNestedPass<func::FuncOp>(createOptimizeTosaForTorqPass());

    // lower specific TOSA to linalg
    passManager.addNestedPass<func::FuncOp>(createTosaToLinalgConversionPass());

    if (!clDisableSlices) {
        // lower TOSA to a mix of linalg and torq_hl operators
        passManager.addNestedPass<func::FuncOp>(createTosaToTorqHLConversionPass());

        // try to simplify the IR (notably getting rid of useless linalg operations)
        passManager.addPass(mlir::createCanonicalizerPass());
    }

    // use the standard tosa pipeline
    iree_compiler::buildTOSAInputConversionPassPipeline(passManager);

    // tosa-to-tensor lowers tosa.concat to tensor.concat (insert_slice ops before IREE 3.14):
    // decompose it again, so that each concat operand is written in place into the result
    passManager.addNestedPass<func::FuncOp>(createDecomposeTensorConcatPass());

    // TFLite FULLY_CONNECTED arrives as a 1x1 convolution over one pixel;
    // turn it back into a matmul so it lowers to the fully-connected kernel.
    passManager.addNestedPass<func::FuncOp>(createSinglePixelConvToMatmulPass());

    // apply Torq-specific type conversion
    buildTorqTypeConversionPipeline(passManager);

    if (!clTorqWrapper.empty()) {
        passManager.addPass(createApplyTorqWrapperPass(clTorqWrapper));
        passManager.addPass(createCanonicalizerPass());
    }

    // annotate tied operands for in-place buffer reuse
    if (clAnnotateTiedOperands)
        passManager.addPass(createAnnotateTiedOperandsPass());

    // divide operations into  dispatch into Flow::RegionOps
    if (!clDisableDispatchFusion) {
        passManager.addNestedPass<func::FuncOp>(createMakeSingleDispatchPass());
    }
}

void registerTosaTransformPassPipeline() {
    PassPipelineRegistration<> transformPassPipeline(
        "torq-tosa-transformation-pipeline", "Convert from tosa to torq_hl operations",
        [](OpPassManager &passManager) { buildTosaTransformPassPipeline(passManager); }
    );
}

void buildTorchTransformPassPipeline(OpPassManager &passManager) {

    // Large constants from iree-turbine are represented as util.global constants.
    // Convert them to torch.vtensor.literal so the torch backend pipeline sees the
    // same IR shape as a non-externalized export.
    passManager.addPass(mlir::syna::torq_hl::createConvertUtilGlobalsToTorchLiteralsPass());

    // Inline DenseResourceElementsAttr to DenseElementsAttr.
    //
    // The IREE FX importer emits bf16 constants as e.g.
    //   torch.vtensor.literal(dense_resource<torch_tensor_96_3_7_7_torch.bfloat16> :
    //   tensor<96x3x7x7xbf16>)
    // Leaving them as DenseResourceElementsAttr causes torq-compile to SIGABRT
    // in Serializer::processGlobalOp while serializing the global memref for
    // the constant. Converting them to inline DenseElementsAttr before the
    // Torch backend pipeline avoids the crash.
    // See torch-mlir issue #3840 for the upstream dense_resource problem.
    passManager.addPass(createInlineDenseResourcesPass());

    // Release the data of the resource blobs that are no longer referenced, including the ones
    // left by the onnx.Constant lowering of TorchOnnxToTorch.
    passManager.addPass(createReleaseUnreferencedResourceBlobsPass());

    // Turn shape computations on tensors (onnx.Shape -> Gather -> Mul ...) into
    // scalar index math. With a dynamic dim they would otherwise stay tensor
    // ops whose contents feed a dynamic size, which dispatch formation cannot
    // compute outside the dispatch.
    passManager.addNestedPass<func::FuncOp>(mlir::torch::Torch::createScalarizeShapesPass());
    passManager.addPass(mlir::torch::Torch::createLowerToBackendContractPass(10, true, true, {}, "")
    );
    mlir::torch::TorchConversion::LinalgOnTensorsBackendPipelineOptions linalgPipelineOptions;
    mlir::torch::TorchConversion::createTorchBackendToLinalgOnTensorsBackendPipeline(
        passManager, linalgPipelineOptions
    );

    // Fully unroll static-bounded scf.for loops introduced by torch-mlir (notably
    // the per-timestep loop from onnx.GRU / onnx.LSTM) before dispatch creation.
    // If we don't, each iteration turns into a dispatch parameterised by a
    // runtime workload ordinal which the torq backend can't lower. After
    // unrolling we canonicalize to fold the per-iteration constants.
    passManager.addNestedPass<func::FuncOp>(createUnrollStaticScfForLoopsPass());
    passManager.addPass(mlir::createCanonicalizerPass());
    passManager.addPass(mlir::createCSEPass());

    // Convert tm_tensor ops (e.g. sort from ONNX TopK) to iree_linalg_ext.
    // This ensures they form dispatches and can be outlined to Host/CSS
    // instead of being rejected as unknown ops during HAL conversion.
    passManager.addNestedPass<func::FuncOp>(
        mlir::iree_compiler::TorchInput::createConvertTMTensorToLinalgExtPass()
    );

    // apply Torq-specific type conversion
    buildTorqTypeConversionPipeline(passManager);

    // Raise nearest-neighbour resize gathers to a broadcast + collapse_shape so
    // they run on NSS. This must happen before dispatch formation / tile-and-fuse:
    // afterwards the gather is squeezed and channel-tiled inside an scf.forall and
    // can no longer be recognised, and would fall to a CSS host kernel that
    // overflows the NSS instruction/data TCM.
    passManager.addNestedPass<func::FuncOp>(createRaiseResizeNearestNeighborPass());

    if (!clTorqWrapper.empty()) {
        passManager.addPass(createApplyTorqWrapperPass(clTorqWrapper));
        passManager.addPass(createCanonicalizerPass());
    }

    // annotate tied operands for in-place buffer reuse
    if (clAnnotateTiedOperands)
        passManager.addPass(createAnnotateTiedOperandsPass());

    if (!clDisableDispatchFusion) {
        passManager.addNestedPass<func::FuncOp>(createMakeSingleDispatchPass());
    }
}

void buildLinalgTransformPassPipeline(OpPassManager &passManager) {

    // apply Torq-specific type conversion
    buildTorqTypeConversionPipeline(passManager);

    if (!clTorqWrapper.empty()) {
        passManager.addPass(createApplyTorqWrapperPass(clTorqWrapper));
        passManager.addPass(createCanonicalizerPass());
    }

    // annotate tied operands for in-place buffer reuse
    if (clAnnotateTiedOperands)
        passManager.addPass(createAnnotateTiedOperandsPass());

    if (!clDisableDispatchFusion) {
        passManager.addNestedPass<func::FuncOp>(
            createFormDispatchRegionsPass(clDisableDispatchFusion)
        );
    }
}

void registerTorchTransformPassPipeline() {
    PassPipelineRegistration<> transformPassPipeline(
        "torq-torch-transformation-pipeline", "Convert from torch to torq_hl operations",
        [](OpPassManager &passManager) { buildTorchTransformPassPipeline(passManager); }
    );
}

//===----------------------------------------------------------------------===//
// Other Pass Pipelines
//===----------------------------------------------------------------------===//

void buildTosaToTorqHLOpsInputConversionPassPipeline(OpPassManager &passManager) {
    buildTosaTransformPassPipeline(passManager);
}

void buildTorchToTorqHLOpsInputConversionPassPipeline(OpPassManager &passManager) {
    buildTorchTransformPassPipeline(passManager);
}

void buildLinalgToTorqHLOpsInputConversionPassPipeline(OpPassManager &passManager) {
    buildLinalgTransformPassPipeline(passManager);
}

void buildStableHLOToTorqHLOpsInputConversionPassPipeline(OpPassManager &passManager) {
    // Lower StableHLO to linalg using IREE's built-in pipeline
    mlir::iree_compiler::stablehlo::StableHloOptions stablehloOptions;
    mlir::iree_compiler::stablehlo::buildStableHLOInputConversionPassPipeline(
        passManager, stablehloOptions
    );

    // Then convert linalg to TorqHL
    buildLinalgTransformPassPipeline(passManager);
}

void buildStableHLOXLAToTorqHLOpsInputConversionPassPipeline(OpPassManager &passManager) {
    // Lower StableHLO (XLA variant) to linalg using IREE's built-in XLA pipeline
    mlir::iree_compiler::stablehlo::StableHloOptions stablehloOptions;
    mlir::iree_compiler::stablehlo::buildStableHLOXLAInputConversionPassPipeline(
        passManager, stablehloOptions
    );

    // Then convert linalg to TorqHL
    buildLinalgTransformPassPipeline(passManager);
}

} // namespace mlir::syna::torq
