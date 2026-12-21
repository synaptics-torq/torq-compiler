#include "torq/Utils/ExecutorAssignment.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/ComputeConstants.h"

#include "iree/compiler/Dialect/HAL/IR/HALDialect.h"
#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/Operation.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/FileSystem.h"
#include "llvm/Support/JSON.h"
#include "llvm/Support/MemoryBuffer.h"

#define DEBUG_TYPE "torq-executor-assignment"

using namespace mlir::iree_compiler;
namespace mlir::syna::torq {

static llvm::cl::opt<std::string> clExecutorMap(
    "torq-executor-map",
    llvm::cl::desc("Path to executor assignments. CSS/Host entries preserve original types with "
                   "--torq-convert-dtypes"),
    llvm::cl::init("")
);

StringRef getExecutorMapPath() { return clExecutorMap.getValue(); }

static std::optional<torq_hl::Executor> parseExecutorString(StringRef str) {
    if (str == "nss") {
        return torq_hl::Executor::Slice;
    }
    else if (str == "css") {
        return torq_hl::Executor::CSS;
    }
    else if (str == "host") {
        return torq_hl::Executor::Host;
    }
    else {
        LLVM_DEBUG(llvm::dbgs() << "Unknown executor: " << str << "\n";);
        return std::nullopt;
    }
}

FailureOr<ExecutorMap> loadExecutorMap(StringRef executorMapFile) {
    ExecutorMap map;

    if (executorMapFile.empty()) {
        return map; // Empty map means use default behavior
    }

    // Prefer compiler-format JSON if it exists alongside the given path.
    // If executorMapFile is "foo.json", check for "foo_compiler.json".
    std::string actualFile = executorMapFile.str();
    if (actualFile.size() > 5 && actualFile.substr(actualFile.size() - 5) == ".json") {
        std::string compilerFile = actualFile.substr(0, actualFile.size() - 5) + "_compiler.json";
        if (llvm::sys::fs::exists(compilerFile)) {
            actualFile = compilerFile;
            LLVM_DEBUG(llvm::dbgs() << "Found compiler JSON, using: " << actualFile << "\n";);
        }
    }

    LLVM_DEBUG(llvm::dbgs() << "Loading executor map from: " << actualFile << "\n";);

    auto fileOrErr = llvm::MemoryBuffer::getFile(actualFile);
    if (std::error_code ec = fileOrErr.getError()) {
        llvm::errs() << "Error reading executor map file '" << actualFile << "': " << ec.message()
                     << "\n";
        return failure();
    }

    auto jsonOrErr = llvm::json::parse((*fileOrErr)->getBuffer());
    if (!jsonOrErr) {
        llvm::errs() << "Error parsing executor map JSON from " << actualFile << ": "
                     << llvm::toString(jsonOrErr.takeError()) << "\n";
        return failure();
    }

    auto *root = jsonOrErr->getAsObject();
    if (!root) {
        llvm::errs() << "Executor map must be a JSON object\n";
        return failure();
    }

    auto *assignments = root->getObject("op_assignments");
    auto *ops = root->getObject("ops");

    if (!assignments && !ops) {
        llvm::errs() << "Executor map missing 'op_assignments' or 'ops' key\n";
        return failure();
    }

    // Parse 'op_assignments' format (compiler input format)
    // Format: {"271:12": {"executor": "nss"}}
    if (assignments) {
        LLVM_DEBUG(llvm::dbgs() << "Parsing op_assignments format (compiler format)\n";);
        for (const auto &[key, value] : *assignments) {
            auto executorObj = value.getAsObject();
            if (!executorObj) {
                continue;
            }

            auto executorStr = executorObj->getString("executor");
            if (!executorStr) {
                continue;
            }

            if (auto executor = parseExecutorString(*executorStr)) {
                map[key.str()] = *executor;
            }
        }
    }

    // Parse 'ops' format (discovery output format)
    // Format: {"Conv_...": {"recommended_executor": "nss", "mlir_location": "271:12"}}
    // If recommended_executor is null or missing, skip assignment for that operation
    if (ops) {
        LLVM_DEBUG(llvm::dbgs() << "Parsing ops format (discovery format)\n";);
        for (const auto &[opName, value] : *ops) {
            auto opObj = value.getAsObject();
            if (!opObj) {
                continue;
            }

            // Get the mlir_location for the key
            auto locationStr = opObj->getString("mlir_location");
            if (!locationStr) {
                continue;
            }

            // Get the recommended_executor - check if it exists and is not null
            auto executorValue = opObj->get("recommended_executor");
            if (!executorValue) {
                // No recommended_executor field - skip this operation
                continue;
            }

            // Check if it's null
            if (executorValue->getAsNull()) {
                LLVM_DEBUG(llvm::dbgs() << "Skipping operation " << opName.str()
                                        << " - recommended_executor is null\n";);
                continue;
            }

            // Try to get as string
            auto executorStr = executorValue->getAsString();
            if (!executorStr || executorStr->empty()) {
                LLVM_DEBUG(llvm::dbgs() << "Skipping operation " << opName.str()
                                        << " - recommended_executor is empty\n";);
                continue;
            }

            if (auto executor = parseExecutorString(*executorStr)) {
                map[locationStr->str()] = *executor;
                LLVM_DEBUG(llvm::dbgs() << "Added assignment: " << locationStr->str() << " -> "
                                        << *executorStr << "\n";);
            }
        }
    }

    LLVM_DEBUG(llvm::dbgs() << "Loaded " << map.size() << " executor assignments\n";);
    return map;
}

std::string extractExecutorLocationKey(Location loc) {
    // Extract line:column from location for matching
    // We use line:column only (without filename) since filenames can vary
    // between different compilation contexts (layer vs full model)

    // Try direct FileLineColLoc
    if (auto fileLoc = mlir::dyn_cast<FileLineColLoc>(loc)) {
        return std::to_string(fileLoc.getLine()) + ":" + std::to_string(fileLoc.getColumn());
    }

    // Unwrap CallSiteLoc and check callee
    if (auto callSite = mlir::dyn_cast<CallSiteLoc>(loc)) {
        auto calleeKey = extractExecutorLocationKey(callSite.getCallee());
        if (!calleeKey.empty()) {
            return calleeKey;
        }
        // If callee has no file:line, try caller
        return extractExecutorLocationKey(callSite.getCaller());
    }

    // Check FusedLoc
    if (auto fusedLoc = mlir::dyn_cast<FusedLoc>(loc)) {
        for (auto innerLoc : fusedLoc.getLocations()) {
            auto key = extractExecutorLocationKey(innerLoc);
            if (!key.empty()) {
                return key;
            }
        }
    }

    // Try NameLoc as fallback (for backward compatibility)
    if (auto nameLoc = mlir::dyn_cast<NameLoc>(loc)) {
        return nameLoc.getName().str();
    }

    return "";
}

static std::string EXECUTOR_ATTR_NAME = "torq-executor";
static std::string COMPILE_TIME_CONST_ATTR_NAME = "torq-compile-time-const";

torq_hl::Executor getTargetExecutor(Operation *op) {
    auto executor = op->getAttr(EXECUTOR_ATTR_NAME);

    if (!executor) {
        return torq_hl::Executor::Slice;
    }

    return cast<torq_hl::ExecutorAttr>(executor).getValue();
}

torq_hl::Executor getTargetExecutor(Operation *op, torq_hl::Executor defaultExecutor) {
    auto executor = op->getAttr(EXECUTOR_ATTR_NAME);

    if (!executor) {
        return defaultExecutor;
    }

    return cast<torq_hl::ExecutorAttr>(executor).getValue();
}

void setTargetExecutorAttr(Operation *op, torq_hl::Executor executor) {
    op->setAttr(EXECUTOR_ATTR_NAME, torq_hl::ExecutorAttr::get(op->getContext(), executor));
}

Operation *getDefiningOpForBlockArg(BlockArgument bArg) {
    auto parentOp = bArg.getParentBlock()->getParentOp();

    // scf.forall block args are [induction vars..., shared_outs...]; handle separately
    // since operand indices don't map directly to block argument indices.
    if (auto forallOp = dyn_cast<scf::ForallOp>(parentOp)) {
        unsigned numInductionVars = forallOp.getRank();
        if (bArg.getArgNumber() >= numInductionVars) {
            unsigned outputIndex = bArg.getArgNumber() - numInductionVars;
            if (outputIndex < forallOp.getOutputs().size())
                return forallOp.getOutputs()[outputIndex].getDefiningOp();
        }
        return nullptr;
    }

    if (parentOp->getNumOperands() <= bArg.getArgNumber())
        return nullptr;

    return parentOp->getOperand(bArg.getArgNumber()).getDefiningOp();
}

FailureOr<Value> createCompileTimeConstOp(Operation *maybeConstOp, RewriterBase &rewriter) {
    if (!maybeConstOp)
        return failure();

    // The requested value is already behind a compile-time-constant boundary.
    if (auto existing = dyn_cast<torq_hl::CompileInputToConstOp>(maybeConstOp))
        return existing.getOutput();

    SmallVector<Operation *, 4> worklist{maybeConstOp};
    llvm::DenseSet<Operation *> visited;
    DenseSet<Operation *> opsOfInterest;
    SmallVector<std::pair<OpOperand *, Value>> boundaryBypasses;
    while (!worklist.empty()) {
        Operation *currentOp = worklist.pop_back_val();
        visited.insert(currentOp);

        // Collect all ops nested inside the regions of `currentOp` into `opsOfInterest`.
        // This ensures that ops inside scf.for / scf.forall bodies are also marked
        // as host executor when the parent loop is a compile-time-const op.
        for (Region &region : currentOp->getRegions()) {
            for (Block &block : region.getBlocks()) {
                for (Operation &nestedOp : block.getOperations()) {
                    if (visited.insert(&nestedOp).second) {
                        opsOfInterest.insert(&nestedOp);
                        worklist.push_back(&nestedOp);
                    }
                }
            }
        }

        for (OpOperand &operand : currentOp->getOpOperands()) {
            // Walk through any existing boundaries to the real producer so this cone
            // is a clean host chain; record the operand so it can be rewired below.
            Value definingValue = operand.get();
            while (auto boundary = definingValue.getDefiningOp<torq_hl::CompileInputToConstOp>()) {
                definingValue = boundary.getInput();
            }
            if (definingValue != operand.get())
                boundaryBypasses.emplace_back(&operand, definingValue);

            Operation *defOp = definingValue.getDefiningOp();
            if (!defOp) {
                auto bArg = dyn_cast<BlockArgument>(definingValue);
                if (!bArg)
                    continue;

                // A function argument is an input, like a dispatch load: the tile-fit probe
                // passes the dispatch's loaded tensors this way. It marks the ones computed
                // from constants only (kProbeComputedArgAttr), which stay constant.
                if (bArg.getOwner()->isEntryBlock()) {
                    auto funcOp = dyn_cast<FunctionOpInterface>(bArg.getOwner()->getParentOp());
                    if (funcOp && !funcOp.getArgAttr(bArg.getArgNumber(), kProbeComputedArgAttr))
                        return failure();
                }

                defOp = getDefiningOpForBlockArg(bArg);
                if (!defOp)
                    continue;
            }

            // the value depends on the input, we cannot compute this
            if (isa<IREE::TensorExt::DispatchTensorLoadOp, IREE::HAL::InterfaceBindingSubspanOp>(
                    defOp
                )) {
                return failure();
            }

            if (!visited.insert(defOp).second)
                continue;

            opsOfInterest.insert(defOp);
            worklist.push_back(defOp);
        }
    }
    // Rewire in-cone operands past existing boundaries in place. The boundary and
    // its other consumers stay untouched, avoiding nested boundaries without
    // deleting shared IR during dialect conversion.
    for (auto &bypass : boundaryBypasses) {
        OpOperand *operand = bypass.first;
        Value definingValue = bypass.second;
        rewriter.modifyOpInPlace(operand->getOwner(), [&]() { operand->set(definingValue); });
    }
    setTargetExecutorAttr(maybeConstOp, torq_hl::Executor::Host);
    for (Operation *op : opsOfInterest) {
        // Bypassed boundaries can remain when they were collected as region-nested
        // ops; leave their executor assignment untouched.
        if (isa<torq_hl::CompileInputToConstOp>(op))
            continue;
        setTargetExecutorAttr(op, torq_hl::Executor::Host);
    }
    RewriterBase::InsertionGuard guard(rewriter);
    rewriter.setInsertionPointAfter(maybeConstOp);
    auto constOp = torq_hl::CompileInputToConstOp::create(
        rewriter, maybeConstOp->getLoc(), maybeConstOp->getResult(0).getType(),
        maybeConstOp->getResult(0)
    );
    return constOp.getOutput();
}

void removeCompileTimeConst(Operation *op, RewriterBase &rewriter) {
    auto constOp = dyn_cast<torq_hl::CompileInputToConstOp>(op);
    if (!constOp)
        return;

    Value input = constOp.getInput();

    rewriter.replaceOp(op, ValueRange{input});
}

bool isCompileTimeConst(Operation *op) { return isa<torq_hl::CompileInputToConstOp>(op); }

SmallVector<Value> collectAllCompileTimeConstOps(Operation *op) {
    SmallVector<Value> valuesToProcess;
    op->walk([&](Operation *op) {
        if (!isCompileTimeConst(op)) {
            return WalkResult::advance();
        }

        Operation *compileOp = op;
        while (auto tOp = dyn_cast_or_null<torq_hl::CompileInputToConstOp>(compileOp)) {
            compileOp = tOp.getInput().getDefiningOp();
        }
        if (compileOp) {
            valuesToProcess.push_back(compileOp->getResult(0));
        }
        return WalkResult::advance();
    });
    return valuesToProcess;
}

void setCompileTimeConstAttr(Operation *op) {
    op->setAttr(COMPILE_TIME_CONST_ATTR_NAME, BoolAttr::get(op->getContext(), true));
}

bool isCompileTimeConstAttr(Operation *op) { return op->hasAttr(COMPILE_TIME_CONST_ATTR_NAME); }
void removeCompileTimeConstAttr(Operation *op) { op->removeAttr(COMPILE_TIME_CONST_ATTR_NAME); }

} // namespace mlir::syna::torq
