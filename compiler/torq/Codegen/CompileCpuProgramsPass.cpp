// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#include "PassesDetail.h"

#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Target/LLVMIR/Export.h"

#include "torq/Codegen/css_bootstrap/css_kernel_riscv.h"

#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/HwInfo.h"

#include "mlir/Conversion/Passes.h"
#include "mlir/Conversion/SCFToControlFlow/SCFToControlFlow.h"
#include "mlir/Dialect/Arith/Transforms/Passes.h"
#include "mlir/Dialect/LLVMIR/LLVMDialect.h"
#include "mlir/Dialect/Linalg/Passes.h"
#include "mlir/Dialect/Linalg/Transforms/Transforms.h"
#include "mlir/Dialect/MemRef/Transforms/Passes.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/Transforms/Passes.h"

#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUDialect.h"
#include "iree/compiler/Codegen/Dialect/CPU/IR/IREECPUTypes.h"
#include "iree/compiler/Codegen/Dialect/Codegen/IR/IREECodegenAttrs.h"
#include "iree/compiler/Dialect/Encoding/IR/EncodingTypes.h"
#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/Util/Transforms/Passes.h"

#include "compiler/plugins/target/LLVMCPU/LLVMIRPasses.h"
#include "compiler/plugins/target/LLVMCPU/LLVMTargetOptions.h"
#include "compiler/plugins/target/LLVMCPU/LinkerTool.h"

#include "iree/compiler/Codegen/Common/Passes.h"
#include "iree/compiler/Codegen/LLVMCPU/Passes.h"
#include "iree/compiler/Dialect/LinalgExt/Transforms/Passes.h"
#include "iree/compiler/Utils/ToolUtils.h"
#include "torq/Utils/MemoryUtils.h"
#include "torq/Utils/TorqHw.h"

#include "llvm/ADT/StringMap.h"
#include "llvm/ADT/StringSet.h"
#include "llvm/Object/Binary.h"
#include "llvm/Object/IRObjectFile.h"
#include "llvm/Object/ObjectFile.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/MemoryBuffer.h"
#include "llvm/Support/xxhash.h"
#include "llvm/TargetParser/Host.h"

#include <mutex>

#include "llvm/TargetParser/Triple.h"

#define DEBUG_TYPE "torq-compile-css-tasks"

using namespace mlir::iree_compiler;

namespace mlir::syna::torq {

static llvm::cl::list<std::string> clCssLibraries(
    "torq-css-library", llvm::cl::desc("Static archive to link into CSS programs (repeatable)"),
    llvm::cl::ZeroOrMore
);

static llvm::cl::opt<bool> clKeepCssLinkingArtifacts(
    "torq-keep-css-linking-artifacts",
    llvm::cl::desc("Keep the artifacts generated during linking of CSS kernels"),
    llvm::cl::init(false)
);

// Kept for debugging: dump each CSS program as a standalone .elf so the linked
// kernel can be inspected or run in isolation. No-op unless the dir is set.
static llvm::cl::opt<std::string> clCreateCssSymbols(
    "torq-create-css-symbols",
    llvm::cl::desc("Store the symbols for all css programs in the specified directory"),
    llvm::cl::init("")
);

static llvm::cl::opt<std::string> clTargetHostTriple(
    "torq-target-host-triple",
    llvm::cl::desc("Specify the target host triple for the host CPU of the target"),
    llvm::cl::init("")
);

static llvm::cl::opt<std::string> clTargetHostCpu(
    "torq-target-host-cpu",
    llvm::cl::desc("Specify the target host cpu for the host CPU of the target"), llvm::cl::init("")
);

static llvm::cl::opt<std::string> clTargetHostCpuFeatures(
    "torq-target-host-cpu-features",
    llvm::cl::desc("Specify the target host cpu features for the host CPU of the target"),
    llvm::cl::init("")
);

static llvm::cl::opt<bool> clHostVectorize(
    "torq-host-vectorize",
    llvm::cl::desc("Run IREE's LLVMCPU configuration pipeline on host programs (strategy "
                   "selection, tiling and vectorization) instead of pinning CPUDefault"),
    llvm::cl::init(true)
);

namespace {

// Linked CSS programs, keyed by everything the link reads (the linker options and the hashes of
// the linker script and of the objects). TileAndFuse's memory-fit probes link the same programs as
// the real pipeline, and each link starts an external lld process.
std::mutex cssLinkCacheMutex;
llvm::StringMap<std::vector<uint8_t>> cssLinkCache;

// Compiled CSS objects, keyed by the target and the hash of the program before lowering. The
// probes also lower and compile the same programs as the real pipeline; the link that follows
// goes through cssLinkCache.
std::mutex cssObjectCacheMutex;
llvm::StringMap<std::string> cssObjectCache;

class CssLinker {

  public:
    CssLinker(std::string libraryName) : libraryName(libraryName) {

        // create a temporary file with the linker script
        loadLinkerScript();

        // create temporary files with the boostrap code for the kernel (asm and c code)
        auto cssConfig = TorqHw::get().getCssConfig();

        addObjectFile(cssConfig.kernel.as_string(), "c.o");
        addObjectFile(cssConfig.bootstrap.as_string(), "s.o");

        // link libc/libm/compiler_rt for soft float support
        if (cssConfig.mabi == "ilp32") {
            addObjectFile(cssConfig.libc.as_string(), "libc.a");
            addObjectFile(cssConfig.libm.as_string(), "libm.a");
            addObjectFile(cssConfig.compiler_rt.as_string(), "compiler_rt.a");
        }
    }

    void addObjectFile(std::string objectData, std::string objectName) {

        auto artifact = IREE::HAL::Artifact::createTemporary(libraryName, objectName);

        auto &os = artifact.outputFile->os();

        os.write(objectData.data(), objectData.size());
        os.flush();
        os.close();

        addInputHash(objectName, objectData);
        objectFiles.push_back(std::move(artifact));
    }

    LogicalResult link(
        IREE::HAL::ExecutableVariantOp variantOp, std::vector<uint8_t> &codeVec, bool asElf = false,
        bool largeItcm = false
    ) {

        auto libraryFile = IREE::HAL::Artifact::createTemporary(libraryName, asElf ? "elf" : "bin");

        const SmallVector<std::string> &toolNames{"iree-lld", "lld", "ld.lld", "lld-link"};

        std::string toolPath = iree_compiler::findTool(toolNames);

        if (toolPath.empty()) {
            variantOp.emitError() << "failed to find lld tool";
            return failure();
        }

        SmallVector<std::string> command;

        command.push_back(toolPath);

        /* Specify the linker mode (required for iree-lld )*/
        command.push_back("-flavor");
        command.push_back("gnu");

        /* Hide build info that makes files unreproducible. */
        command.push_back("--build-id=none");
        command.push_back("--gc-sections");

        /* Use the specified linker script when generating the library*/
        command.push_back("-T");
        command.push_back(linkerScript.path);

        /* Set the output path where we want to generate the library */
        command.push_back("-o");
        command.push_back(libraryFile.path);

        /* Do not use dynamic linker (Disable output of .interp section) */
        command.push_back("--no-dynamic-linker");

        /* Do not link against shared libraries */
        command.push_back("--static");

        /* Only search directories specified on the command line. */
        command.push_back("--nostdlib");

        /* Strip all symbols */
        if (!asElf) {
            command.push_back("-s");
        }

        /* Output a bare metal binary instead of an ELF file */
        if (!asElf) {
            command.push_back("--oformat=binary");
        }

        command.push_back("--defsym __stack_size=" + std::to_string(HwInfo::css_stack_size));
        command.push_back(
            "--defsym __debug_buffer_size=" + std::to_string(HwInfo::css_debug_buffer_size)
        );

        /* setup the right memory addresses depending on the target */

        auto config = TorqHw::get().getCssConfig();

        command.push_back("--defsym __itcm_start=0x" + llvm::utohexstr(config.itcmStart));
        command.push_back("--defsym __dtcm_start=0x" + llvm::utohexstr(config.dtcmStart));
        command.push_back("--defsym __css_regs_start=0x" + llvm::utohexstr(config.regsStart));

        if (largeItcm) {
            command.push_back("--defsym __itcm_size=" + std::to_string(HwInfo::itcm_size * 100));
        }
        else {
            command.push_back("--defsym __itcm_size=" + std::to_string(HwInfo::itcm_size));
        }

        /* Link the object files */
        for (auto &objectFile : objectFiles) {
            command.push_back(objectFile.path);
        }

        std::string fullCommand = llvm::join(command, " ");

        // The temporary paths change at every link: the key uses the other options and the
        // hashes of the files' contents instead.
        bool useCache = !asElf && !clKeepCssLinkingArtifacts;
        std::string cacheKey;
        if (useCache) {
            llvm::StringSet<> paths{linkerScript.path, libraryFile.path};
            for (auto &objectFile : objectFiles)
                paths.insert(objectFile.path);
            for (auto &arg : command) {
                if (!paths.contains(arg))
                    cacheKey += arg + "\n";
            }
            cacheKey += inputHashes;

            std::lock_guard<std::mutex> lock(cssLinkCacheMutex);
            auto it = cssLinkCache.find(cacheKey);
            if (it != cssLinkCache.end()) {
                codeVec.insert(codeVec.end(), it->second.begin(), it->second.end());
                return success();
            }
        }

        int ret = system(fullCommand.c_str());

        auto bareMetalFileData = libraryFile.read();

        if (ret != 0 || !bareMetalFileData || bareMetalFileData->empty()) {

            llvm::errs() << "linking command failed: " << fullCommand << "\n";

            keepIntermediates();

            if (!asElf) {
                llvm::dbgs() << "\ntrying to re-link as elf for debug purposes with large itcmSize "
                                "and debug information\n";
                std::vector<uint8_t> elfCodeVec;
                if (failed(link(variantOp, elfCodeVec, true, true))) {
                    variantOp.emitError()
                        << "failed to re-link as elf with large itcm size for debug purposes";
                    return failure();
                }

                llvm::dbgs() << "Relinked with large ITCM at " << libraryFile.path << "\n";
            }

            return failure();
        }

        if (clKeepCssLinkingArtifacts) {
            llvm::dbgs() << "linking command: " << fullCommand << "\n\n";
            keepIntermediates();
            libraryFile.outputFile->keep();

            if (!asElf) {
                llvm::dbgs() << "\nre-linking as elf for debug purposes\n";
                std::vector<uint8_t> elfCodeVec;
                if (failed(link(variantOp, elfCodeVec, true))) {
                    variantOp.emitError() << "failed to re-link as elf for debug purposes";
                    return failure();
                }
            }
        }

        if (useCache) {
            std::lock_guard<std::mutex> lock(cssLinkCacheMutex);
            cssLinkCache.try_emplace(
                cacheKey, std::vector<uint8_t>(bareMetalFileData->begin(), bareMetalFileData->end())
            );
        }

        codeVec.insert(codeVec.end(), bareMetalFileData->begin(), bareMetalFileData->end());

        return success();
    }

    void keepIntermediates() {
        for (auto &objectFile : objectFiles) {
            objectFile.keep();
        }
        linkerScript.keep();
    }

    void loadLinkerScript() {
        linkerScript = IREE::HAL::Artifact::createTemporary(libraryName, "ld");

        auto &os = linkerScript.outputFile->os();

        auto linkerScript = TorqHw::get().getCssConfig().linkerScript.as_string();
        os.write(linkerScript.c_str(), linkerScript.size());
        os.flush();
        os.close();

        addInputHash("ld", linkerScript);
    }

  private:
    void addInputHash(StringRef name, StringRef data) {
        auto hash = llvm::xxh3_128bits(llvm::arrayRefFromStringRef(data));
        inputHashes += name.str() + ":" + llvm::utohexstr(hash.high64, false, 16) +
                       llvm::utohexstr(hash.low64, false, 16) + "\n";
    }

    std::string libraryName;
    SmallVector<IREE::HAL::Artifact> objectFiles;
    IREE::HAL::Artifact linkerScript;
    std::string inputHashes;
};

static FailureOr<std::vector<uint8_t>> linkSharedHostLibrary(
    const llvm::Triple targetTriple, IREE::HAL::LLVMTarget &target, std::string libraryName,
    SmallVector<std::string> objects
) {

    SmallVector<IREE::HAL::Artifact> objectFiles;

    for (auto object : objects) {
        auto objectFile = IREE::HAL::Artifact::createTemporary(libraryName, "o");
        auto &os = objectFile.outputFile->os();
        os << object;
        os.flush();
        os.close();
        objectFiles.push_back(std::move(objectFile));
    }

    std::unique_ptr<iree_compiler::IREE::HAL::LinkerTool> linkerTool;
    iree_compiler::IREE::HAL::LLVMTargetOptions options;
    options.target = target;
    linkerTool = iree_compiler::IREE::HAL::LinkerTool::getForTarget(targetTriple, options);
    if (!linkerTool) {
        llvm::errs() << "failed to create linker tool for target triple: " << targetTriple.str()
                     << "\n";
        return failure();
    }

    auto linkArtifactsOr = linkerTool->linkDynamicLibrary(libraryName, objectFiles);
    if (!linkArtifactsOr.has_value()) {
        llvm::errs() << "failed to link executable and generate target dylib (check "
                        "above for more specific error messages)";
        return failure();
    }
    auto &linkArtifacts = linkArtifactsOr.value();

    // Load the linked ELF file and pack into an attr.
    auto elfFile = linkArtifacts.libraryFile.read();
    if (!elfFile.has_value()) {
        llvm::errs() << "failed to read back dylib temp file at " << linkArtifacts.libraryFile.path;
        return failure();
    }

    // Create a constant with the code
    return std::vector<uint8_t>{elfFile->begin(), elfFile->end()};
}

class CompileCpuProgramsPass : public impl::CompileCpuProgramsBase<CompileCpuProgramsPass> {
  public:
    using CompileCpuProgramsBase<CompileCpuProgramsPass>::CompileCpuProgramsBase;

    void runOnOperation() override;

  private:
    FailureOr<std::string> compile(
        IREE::HAL::ExecutableVariantOp variantOp, const IREE::HAL::LLVMTarget &target,
        llvm::TargetMachine &targetMachine
    );
    LogicalResult compileAndLink(IREE::HAL::ExecutableVariantOp variantOp);
};

static void addCssLoweringPasses(OpPassManager &pipeline) {

    OpPassManager &modulePassManager = pipeline.nest<ModuleOp>();

    {
        FunctionLikeNest functionPassManager(modulePassManager);
        // Tile the operation so that the data of one tile fits on the CSS stack, then move the
        // data of each tile between the bindings (LRAM) and the stack (DTCM) with the CDMA. The
        // i1 casts at the bindings must be in the operation first: a tile cannot go through them.
        functionPassManager.addPass(createFoldBindingCastsIntoGenericPass);
        functionPassManager.addPass([]() { return createDtcmTilePass(); });
        functionPassManager.addPass(createSinkDispatchLoadStoresPass);
        functionPassManager.addPass(createCanonicalizerPass);
        functionPassManager.addPass(createLowerDispatchLoadStoreToCdmaCopyPass);
        addCommonTargetExecutablePreprocessingPasses(functionPassManager);
    }

    // Fold constant expressions (e.g. an f32 constant truncated to bf16, as the importer emits for
    // HardSigmoid's alpha) before the bf16 conversions below. Left in place, such a truncf reaches
    // LLVM as an fptrunc that lowers to a __truncsfbf2 libcall, which the CSS runtime lacks.
    modulePassManager.addPass(createCanonicalizerPass());

    modulePassManager.addPass(createLowerExecutableUsingTransformDialectPass());

    // Decompose tensor.concat to insert_slice form first.
    // (ConvertToDestinationPassingStylePass was deleted upstream, #23783.)
    modulePassManager.addNestedPass<func::FuncOp>(createDecomposeTensorConcatPass());

    FunctionLikeNest(modulePassManager).addPass(createLLVMCPULowerExecutableTargetPass);

    FunctionLikeNest(modulePassManager)
        .addPass(createEraseHALDescriptorTypeFromMemRefPass)
        .addPass(createSortInPlacePass);

    // Lower the CDMA copies while the buffers have their element types: the bf16 conversion
    // below puts a bitcast in front of the operands of the ops that it does not know, and the
    // layout of a view cannot be read through a bitcast.
    modulePassManager.addPass(createLowerCdmaCopyToCallPass());

    FunctionLikeNest(modulePassManager)
        // LinalgExt -> SCF
        .addPass(IREE::LinalgExt::createLinalgExtToLoopsPass)
        // Linalg -> SCF
        .addPass(createMemrefCopyToLinalgPass)
        .addPass(createConvertLinalgToLoopsPass)
        // The LinalgExt sort sweep is select-based since 3.12; turn the
        // in-place swap motif back into a conditional swap so soft-float CSS
        // targets don't pay a duplicated compare libcall per sweep step.
        .addPass(createSwapSelectsToIfPass)
        .addPass(createConvertBf16ArithToF32Pass)
        // 3.12's replacement for the removed ConvertBf16ToUInt16Buffers pass.
        // Without it bf16 buffers stay bf16 and every access widens to f32,
        // costing ~2.5x executed instructions on soft-float CSS sims. fp8
        // types go through natively, as in the upstream LLVMCPU pipeline.
        .addPass([]() {
            ConvertUnsupportedFloatToIntBuffersPassOptions options;
            options.includeBf16 = true;
            options.includeF8E5M2 = false;
            options.includeF8E4M3FN = false;
            options.includeF8E5M2FNUZ = false;
            options.includeF8E4M3FNUZ = false;
            options.includeF8E8M0FNU = false;
            return createConvertUnsupportedFloatToIntBuffersPass(options);
        })
        // Undo the f32 widening of selects left behind by the bf16 arith
        // conversion (e.g. the select-based LinalgExt sort sweep); the
        // canonicalizer then folds the truncf(extf) store paths away.
        .addPass(createNarrowFloatSelectPass)
        .addPass(createCanonicalizerPass)
        .addPass(createCSEPass);

    // Handled tensor-type constants.
    modulePassManager.addPass(createIREEBufferizeConstantsPass());

    FunctionLikeNest(modulePassManager)
        .addPass(createFoldTensorExtractOpPass)
        .addPass(createMathTransformPass)
        // Handle complex operation conversion.
        .addPass(createConvertComplexToStandardPass)
        .addPass(createHoistStaticallyBoundAllocationsPass);

    modulePassManager.addPass(createLowerCssExternalFunctionsPass());

    FunctionLikeNest(modulePassManager)
        // Resolve get_buffer_descriptor ops. All structural buffer manipulations
        // must conclude before this point.
        .addPass(createIREEExpandStridedMetadataPass)
        .addPass(createCleanupBufferAllocViewPass)
        .addPass(createCheckCssStackSizePass)
        // SCF -> CF
        .addPass(createSCFToControlFlowPass)
        .addPass(createCanonicalizerPass)
        .addPass(createCSEPass)
        // (HAL, IREE, Linalg, CF) -> LLVM
        // includeBf16 expands bf16 <-> f32 conversions into integer bit manipulation. Without it
        // the RISC-V backend emits compiler-rt calls (__truncsfbf2, __extendbfsf2), and compiler-rt
        // is only linked for mabi=ilp32 (see CssLinker), so on an ilp32f target such as coral_v2
        // any bf16 conversion reaching a CSS kernel fails to link with an undefined symbol.
        .addPass([]() {
            arith::ArithExpandOpsPassOptions options;
            options.includeBf16 = true;
            return arith::createArithExpandOpsPass(options);
        })
        .addPass(memref::createExpandOpsPass)
        .addPass(memref::createFoldMemRefAliasOpsPass)
        .addPass(createEmulateNarrowTypePass)
        .addPass(createCanonicalizerPass)
        .addPass(createCSEPass);

    // 3.12's stream analysis attaches util.assume.int (e.g. udiv) to dispatch
    // operands and they survive interface materialization; ConvertToLLVM marks
    // the util dialect illegal. Drop the hints first, as LLVMCPU does.
    modulePassManager.addPass(IREE::Util::createDropCompilerHintsPass());

    modulePassManager.addPass(iree_compiler::createConvertToLLVMPass(true));
    modulePassManager.addPass(createReconcileUnrealizedCastsPass());
    modulePassManager.addPass(createLLVMCPUSynchronizeSymbolVisibilityPass());

    modulePassManager.addPass(createCanonicalizerPass());
    modulePassManager.addPass(createCSEPass());
    modulePassManager.addNestedPass<LLVM::LLVMFuncOp>(createAddFastMathFlagsPass());

    // Soft-float CSS targets like coral_v1 would otherwise pull the correctly-rounded fmaf
    // library routine into ITCM; hard-float targets get a single fmadd. The predicate must stay
    // in sync with the soft-float branch in CssLinker.
    if (TorqHw::get().getCssConfig().mabi == "ilp32") {
        pipeline.nest<ModuleOp>().nest<LLVM::LLVMFuncOp>().addPass(createLLVMCPUUnfuseFMAOpsPass());
    }
}

// The torq runtime invokes each host function exactly once with a zeroed
// workgroup_state, so workgroup distribution must not survive codegen. Zero the
// distribution tile sizes chosen by the configuration pipeline; the LLVMCPU
// lowering treats all-zero workgroup tiles as distribution-disabled. The
// upstream --iree-llvmcpu-disable-distribution flag has the same effect but is
// global state that would leak into stock llvm-cpu variants compiled in the
// same invocation.
class ZeroDistributionTilesPass
    : public PassWrapper<ZeroDistributionTilesPass, OperationPass<func::FuncOp>> {
  public:
    MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(ZeroDistributionTilesPass)

    StringRef getArgument() const override { return "torq-zero-distribution-tiles"; }

    void runOnOperation() override {
        MLIRContext *ctx = &getContext();
        getOperation()->walk([&](Operation *op) {
            auto config = getLoweringConfig<IREE::CPU::LoweringConfigAttr>(op);
            if (!config) {
                return;
            }
            auto dict = config.getConfig();
            auto dist = dict.getAs<IREE::Codegen::LoweringConfigTilingLevelAttr>("distribution");
            if (!dist || llvm::all_of(dist.getSizes(), [](int64_t size) { return size == 0; })) {
                return;
            }
            SmallVector<NamedAttribute> items(dict.getValue().begin(), dict.getValue().end());
            SmallVector<int64_t> zeros(dist.getSizes().size(), 0);
            for (auto &item : items) {
                if (item.getName() == "distribution") {
                    item.setValue(IREE::CPU::LoweringConfigAttr::getTilingLevelAttr(ctx, zeros));
                }
            }
            setLoweringConfig(op, IREE::CPU::LoweringConfigAttr::get(ctx, items));
        });
    }
};

static void addHostLoweringPasses(OpPassManager &pipeline) {

    OpPassManager &modulePassManager = pipeline.nest<ModuleOp>();

    if (clHostVectorize) {

        // Convert tensor.pad to linalg ops before strategy selection. IREE
        // cannot compile tensor.pad in isolation (it lowers to
        // iree_linalg_ext.map_scatter which is rejected outside workgroups).
        modulePassManager.addNestedPass<func::FuncOp>(createConvertTensorPadToLinalgPass());
        modulePassManager.addNestedPass<func::FuncOp>(createCanonicalizerPass());
        modulePassManager.addNestedPass<func::FuncOp>(createCSEPass());

        // the configuration half torq skips today: strategy + lowering configs
        buildLLVMCPUCodegenConfigurationPassPipeline(modulePassManager, CPUCodegenOptions{});

        modulePassManager.addNestedPass<func::FuncOp>(std::make_unique<ZeroDistributionTilesPass>()
        );

        buildLLVMCPUCodegenPassPipeline(modulePassManager, LLVMCPUPipelineOptions{});

        return;
    }

    {
        FunctionLikeNest functionPassManager(modulePassManager);
        addCommonTargetExecutablePreprocessingPasses(functionPassManager);
        functionPassManager.addPass([]() {
            return createDecomposePackUnPackOpsPass(DecomposePackUnPackOpsPassOptions{
                /*tileOuterToOne=*/true,
                /*useOnlyReshapes=*/true
            });
        });
    }

    // Convert tensor.pad to linalg ops before IREE's LLVMCPU pipeline.
    // IREE cannot compile tensor.pad in isolation (it lowers to
    // iree_linalg_ext.map_scatter which is rejected outside workgroups).
    modulePassManager.addNestedPass<func::FuncOp>(createConvertTensorPadToLinalgPass());

    buildLLVMCPUCodegenPassPipeline(modulePassManager, LLVMCPUPipelineOptions{});
}

FailureOr<std::string> CompileCpuProgramsPass::compile(
    IREE::HAL::ExecutableVariantOp variantOp, const IREE::HAL::LLVMTarget &target,
    llvm::TargetMachine &targetMachine
) {

    auto llvmCompilationPipeline = OpPassManager(variantOp.getOperationName());

    if (variantOp.getTarget().getBackend() == "llvm-css") {
        addCssLoweringPasses(llvmCompilationPipeline);
    }
    else {
        addHostLoweringPasses(llvmCompilationPipeline);
    }

    /* 1. Lower input MLIR to llvm_ir dialect */

    if (failed(runPipeline(llvmCompilationPipeline, variantOp))) {
        return failure();
    }

    /* 2. Translate the llvm_ir dialect to an actual LLVM IR object */

    // iree_codegen.dispatch_config ops are lowering metadata: 3.12 keeps them
    // legal in ConvertToLLVM, but the MLIR->LLVM translation has no interface
    // for them, so drop any that survived to this point.
    SmallVector<Operation *> configOps;
    variantOp.getInnerModule().walk([&](Operation *op) {
        if (op->getName().getStringRef() == "iree_codegen.dispatch_config")
            configOps.push_back(op);
    });
    for (Operation *op : configOps) {
        op->erase();
    }

    llvm::LLVMContext context;

    auto llvmModule = mlir::translateModuleToLLVMIR(variantOp.getInnerModule(), context, "css");
    if (!llvmModule) {
        return variantOp.emitError() << "failed to translate the MLIR LLVM "
                                        "dialect to the native llvm::Module";
    }

    /* 4. Compile the LLVM IR of the kernel into a object file using LLVM */

    if (variantOp.getTarget().getBackend() == "llvm-css") {

        // set -ffreestanding-like behavior.
        for (auto &func : *llvmModule) {
            func.addFnAttr("no-builtins");
        }
    }

    llvmModule->setDataLayout(targetMachine.createDataLayout());
    llvmModule->setTargetTriple(targetMachine.getTargetTriple());

    if (failed(IREE::HAL::runLLVMIRPasses(target, &targetMachine, llvmModule.get()))) {
        return variantOp.emitError()
               << "failed to run LLVM-IR opt passes for IREE::HAL::ExecutableOp "
                  "targeting '"
               << targetMachine.getTargetTriple().str() << "'";
    }

    std::string objectData;

    if (failed(IREE::HAL::runEmitObjFilePasses(
            &targetMachine, llvmModule.get(), llvm::CodeGenFileType::ObjectFile, &objectData
        ))) {
        return variantOp.emitError() << "failed to compile LLVM-IR module to an object file";
    }

    return objectData;
}

LogicalResult CompileCpuProgramsPass::compileAndLink(IREE::HAL::ExecutableVariantOp variantOp) {

    /* 0. Create an LLVM target suitable for the target */

    bool hostBuild = variantOp.getTarget().getBackend() == "llvm-host";

    std::optional<IREE::HAL::LLVMTarget> maybeTarget;

    if (hostBuild) {

        auto &hw = TorqHw::get();
        // Priority: CLI flag > TorqHW config > default
        std::string hostTriple = hw.getHostTriple();
        std::string hostCpu = hw.getHostCpu();
        std::string hostFeatures = hw.getHostCpuFeatures();
        if (!clTargetHostTriple.empty()) {
            hostTriple = clTargetHostTriple;
        }
        if (hostTriple == "native") {
            hostTriple = llvm::sys::getProcessTriple();
            hostCpu = "host";
            hostFeatures = "host";
        }
        if (!clTargetHostCpu.empty())
            hostCpu = clTargetHostCpu;

        if (!clTargetHostCpuFeatures.empty())
            hostFeatures = clTargetHostCpuFeatures;

        IREE::HAL::ResolveCPUAndCPUFeaturesStatus status;
        maybeTarget =
            IREE::HAL::LLVMTarget::create(hostTriple, hostCpu, hostFeatures, false, status);
        if (status != IREE::HAL::ResolveCPUAndCPUFeaturesStatus::OK) {
            return variantOp.emitError() << getMessage(status, hostTriple);
        }

        if (clHostVectorize && variantOp.getTarget().getBackend() == "llvm-host") {

            MLIRContext *ctx = variantOp.getContext();
            Builder b(ctx);

            // KernelDispatch requires a populated target configuration
            // (native_vector_size etc.); LLVMTarget::create does not fill the
            // target-machine-derived fields, loadFromConfigAttr does.
            SmallVector<NamedAttribute> baseItems;
            maybeTarget->storeToConfigAttrs(ctx, baseItems);
            maybeTarget = IREE::HAL::LLVMTarget::loadFromConfigAttr(
                variantOp.getLoc(), b.getDictionaryAttr(baseItems), *maybeTarget
            );
            if (!maybeTarget) {
                return failure();
            }

            SmallVector<NamedAttribute> configItems;
            maybeTarget->storeToConfigAttrs(ctx, configItems);
            configItems.emplace_back(
                b.getStringAttr(IREE::Encoding::kEncodingResolverAttrName),
                IREE::CPU::CPUEncodingResolverAttr::get(ctx, {})
            );

            auto oldTarget = variantOp.getTarget();
            variantOp.setTargetAttr(b.getAttr<IREE::HAL::ExecutableTargetAttr>(
                oldTarget.getBackend(), oldTarget.getFormat(), b.getDictionaryAttr(configItems)
            ));

            // the default CPU pipeline pinned by OutlineCpuPrograms would make strategy
            // selection skip the function
            variantOp.getInnerModule().walk([](func::FuncOp funcOp) {
                auto info = getTranslationInfo(funcOp);
                auto pipelineAttr =
                    info ? dyn_cast_if_present<IREE::CPU::PipelineAttr>(info.getPassPipeline())
                         : nullptr;
                if (pipelineAttr &&
                    pipelineAttr.getValue() == IREE::CPU::LoweringPipeline::Default) {
                    eraseTranslationInfo(funcOp);
                }
            });
        }
    }
    else {

        IREE::HAL::ResolveCPUAndCPUFeaturesStatus status;
        maybeTarget = IREE::HAL::LLVMTarget::create(
            "riscv32-pc-linux-elf", "generic-rv32", TorqHw::get().getCssConfig().mattrs, true,
            status
        );
    }

    if (!maybeTarget) {
        return variantOp.emitError() << "failed to create target";
    }

    auto target = *maybeTarget;

    auto targetMachine = createTargetMachine(target);
    if (!targetMachine) {
        return variantOp.emitError() << "failed to create target machine for target triple '"
                                     << target.getTriple() << "'";
    }

    /* 1. Compile the variant to an object file */

    // The key is taken before compile(), which lowers the variant in place.
    std::string objectKey;
    FailureOr<std::string> maybeObject = failure();
    if (!hostBuild) {
        std::string programIr;
        llvm::raw_string_ostream os(programIr);
        variantOp->print(os, OpPrintingFlags().useLocalScope());
        auto hash = llvm::xxh3_128bits(llvm::arrayRefFromStringRef(programIr));
        objectKey = target.getTriple() + "\n" + target.getCpu() + "\n" + target.getCpuFeatures() +
                    "\n" + llvm::utohexstr(hash.high64, false, 16) +
                    llvm::utohexstr(hash.low64, false, 16);

        std::lock_guard<std::mutex> lock(cssObjectCacheMutex);
        auto it = cssObjectCache.find(objectKey);
        if (it != cssObjectCache.end())
            maybeObject = it->second;
    }

    if (failed(maybeObject)) {
        maybeObject = compile(variantOp, target, *targetMachine);

        if (failed(maybeObject)) {
            return failure();
        }

        if (!objectKey.empty()) {
            std::lock_guard<std::mutex> lock(cssObjectCacheMutex);
            cssObjectCache.try_emplace(objectKey, *maybeObject);
        }
    }

    /* 2. Link the target program */

    auto libraryName = variantOp->getParentOfType<IREE::HAL::ExecutableOp>().getName().str();

    std::vector<uint8_t> codeVec;

    if (hostBuild) {

        auto maybeCodeVec = linkSharedHostLibrary(
            targetMachine->getTargetTriple(), target, libraryName, {*maybeObject}
        );

        if (failed(maybeCodeVec)) {
            return failure();
        }

        codeVec = *maybeCodeVec;
    }
    else {

        CssLinker linker(libraryName);

        linker.addObjectFile(*maybeObject, "o");

        for (const auto &path : clCssLibraries) {
            auto archive = llvm::MemoryBuffer::getFile(path);
            if (!archive)
                return variantOp.emitError("could not read CSS library '")
                       << path << "': " << archive.getError().message();
            linker.addObjectFile((*archive)->getBuffer().str(), "external.a");
        }

        if (failed(linker.link(variantOp, codeVec))) {
            return failure();
        }

        // Debug aid: also link each CSS program as a standalone ELF and write it
        // out so the kernel can be inspected/run in isolation.
        if (clCreateCssSymbols != "") {

            std::vector<uint8_t> elfVec;

            if (failed(linker.link(variantOp, elfVec, true))) {
                return failure();
            }

            auto cssProgramExecutable = variantOp.getParentOp<IREE::HAL::ExecutableOp>();

            auto dispatchExecutable =
                cssProgramExecutable->getParentOfType<IREE::HAL::ExecutableOp>();

            std::string dumpPath = clCreateCssSymbols + "/" + dispatchExecutable.getName().str();

            llvm::sys::fs::create_directories(dumpPath);

            std::string fileName = dumpPath + "/" + cssProgramExecutable.getName().str() + ".elf";

            std::error_code ec;
            llvm::raw_fd_ostream outFile(fileName, ec, llvm::sys::fs::OF_None);
            if (ec) {
                llvm::errs() << "Error opening file " << fileName << ": " << ec.message() << "\n";
                return failure();
            }
            else {
                outFile.write(reinterpret_cast<const char *>(elfVec.data()), elfVec.size());
                outFile.close();
            }
        }
    }

    /* 3. Substitute the Variant IR with the compiled program  */

    OpBuilder builder(variantOp);

    IREE::HAL::ExecutableBinaryOp::create(
        builder, variantOp.getLoc(), "code", hostBuild ? "host" : "css", codeVec
    );

    variantOp.erase();

    return success();
}

void CompileCpuProgramsPass::runOnOperation() {

    auto moduleOp = getOperation();

    SmallVector<IREE::HAL::ExecutableVariantOp> variantOps;
    for (auto executableOp : moduleOp.getOps<IREE::HAL::ExecutableOp>()) {
        for (auto variant : executableOp.getBlock().getOps<IREE::HAL::ExecutableVariantOp>()) {
            variantOps.push_back(variant);
        }
    }

    for (auto variantOp : variantOps) {
        if (failed(compileAndLink(variantOp))) {
            return signalPassFailure();
        }
    }
}

} // namespace

std::unique_ptr<OperationPass<ModuleOp>> createCompileCpuProgramsPass() {
    return std::make_unique<CompileCpuProgramsPass>();
}

} // namespace mlir::syna::torq
