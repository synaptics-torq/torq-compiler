// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Tile and fuse selects tiles that fit in slice-local LRAM while keeping useful
// producer/consumer chains together. It visits consumers before producers, so a
// tiled consumer can pull its producers into the same loop instead of writing
// their full intermediate tensors to external memory.
//
// For each candidate root, the pass:
// 1. Checks whether the root needs tiling and discovers the producers eligible
//    for fusion, including operations that must stay together as a pattern.
// 2. Determines tileable dimensions, minimum sizes and alignment constraints.
//    It probes candidate tiles by lowering a temporary copy and planning its
//    LRAM allocations, including the tile's fused producers and live inputs.
// 3. If the full tile does not fit, shrinks dimensions until one does, then
//    grows them back by searching for larger fitting sizes. The search compares
//    applicable strategies; it is heuristic, not a global optimum.
// 4. Weighs relocation-free alternatives against the extra tiles they require,
//    and validates the selected tile at its positions when enabled. Relocation
//    saves LRAM by storing a buffer to external memory and loading it back.
// 5. Tiles the original operation and fuses the producers that are legal for
//    the chosen tile. Producers left live for other users are considered later.
//
// The probe is deliberately conservative, so a rejected tile is not proof that
// the real lowering cannot place it. If even the minimum probe tile does not
// fit, the pass leaves the final placement decision to the real pipeline.

#include "MatmulTilingHeuristics.h"
#include "PassesDetail.h"
#include "TileAndFuseUtils.h"
#include "TileFitProbeKey.h"
#include "TilingUtils.h"

#include "torq/Conversions/LinalgToTorqHL/PatternUtils.h"
#include "torq/Dialect/TorqHL/TorqHLAttrs.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/ExecutorAssignment.h"
#include "torq/Utils/LayoutTransformUtils.h"
#include "torq/Utils/ShapeUtils.h"
#include "torq/Utils/TorqHw.h"
#include "torq/Utils/TorqUtils.h"

#include "iree/compiler/Dialect/HAL/IR/HALOps.h"
#include "iree/compiler/Dialect/TensorExt/IR/TensorExtOps.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Affine/IR/AffineOps.h"
#include "mlir/Dialect/Affine/Utils.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Bufferization/IR/Bufferization.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Linalg/Utils/Utils.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/Dialect/SCF/Transforms/TileUsingInterface.h"
#include "mlir/Dialect/Tensor/IR/Tensor.h"
#include "mlir/Dialect/Tensor/Transforms/Transforms.h"
#include "mlir/Dialect/Utils/StaticValueUtils.h"
#include "mlir/IR/Attributes.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/Iterators.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/Value.h"
#include "mlir/IR/Visitors.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/TilingInterface.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Rewrite/FrozenRewritePatternSet.h"
#include "mlir/Support/LLVM.h"

#include "llvm/ADT/ArrayRef.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/FunctionExtras.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/ScopeExit.h"
#include "llvm/ADT/SetOperations.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringExtras.h"
#include "llvm/ADT/TypeSwitch.h"
#include "llvm/ADT/iterator_range.h"
#include "llvm/IR/Function.h"
#include "llvm/Support/Casting.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"
#include "llvm/Support/LogicalResult.h"
#include "llvm/Support/SaveAndRestore.h"
#include "llvm/Support/Threading.h"
#include "llvm/Support/raw_ostream.h"

#include <cassert>
#include <cstdint>
#include <iomanip>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <tuple>
#include <utility>

#define DEBUG_TYPE "torq-tile-and-fuse"

// Probe-only marker on extracted function args that stand in for a live
// activation. After symbolic tiling those args are XRAM; checkTileFitsInMemory
// replaces slices of them with LRAM allocs of the tile type so address
// assignment charges the same working set as the real pipeline.
static constexpr llvm::StringLiteral kLramPayloadArgAttr = "torq.lram_payload";

using namespace mlir::iree_compiler;

namespace mlir::syna::torq {

static llvm::cl::opt<bool> clTileFitProbeCache(
    "torq-tile-fit-probe-cache",
    llvm::cl::desc("Reuse the answer of a tile-fit probe for a later probe of an identical module "
                   "(see getTileFitProbeKey)"),
    llvm::cl::init(true), llvm::cl::Hidden
);

static llvm::cl::opt<bool> clVerifyTileFitProbeCache(
    "torq-verify-tile-fit-probe-cache",
    llvm::cl::desc("Run every tile-fit probe, and abort when a cached answer differs from it"),
    llvm::cl::init(false), llvm::cl::Hidden
);

// Probe modules of more ops (the full-position checks of deep conv chains) are not cached: their
// key would cost more than the rare hit saves.
constexpr int64_t kMaxCachedProbeOps = 2000;

static llvm::cl::opt<bool> clDeferTilePositionCheck(
    "torq-defer-tile-position-check",
    llvm::cl::desc("Check every tile position of the dual- and single-slice candidates of heavy "
                   "convs only for the one the choice keeps (see probeSingleSliceTile)"),
    llvm::cl::init(true), llvm::cl::Hidden
);

static llvm::cl::opt<bool> clValidateTilePositions(
    "torq-validate-tile-positions",
    llvm::cl::desc("Validate selected tiles without midpoint sampling; retry the search with "
                   "full-position checks if a sampled fit was unsafe"),
    llvm::cl::init(true)
);

static llvm::cl::opt<int> clPrefetchTileBudgetPercent(
    "torq-prefetch-tile-budget-percent",
    llvm::cl::desc("with --torq-prefetch-algorithm=stream-schedule, the percent of LRAM the "
                   "tile-fit probe may use for a tile loop that is not a matmul, in a function "
                   "whose constants do not fit in LRAM; the rest stays free to load the next "
                   "weights. A smaller budget can split the reduction of a conv into a chain of "
                   "programs that loads the weights again, and can make more NSS programs than "
                   "fit in memory"),
    llvm::cl::init(100)
);

static llvm::cl::opt<int> clMatmulTileBudgetPercent(
    "torq-prefetch-matmul-tile-budget-percent",
    llvm::cl::desc("with --torq-prefetch-algorithm=stream-schedule, the percent of LRAM the "
                   "tile-fit probe may use for a tile loop rooted at a matmul (or other "
                   "contraction without a sliding window) in a function whose constants do not "
                   "fit in LRAM"),
    llvm::cl::init(40)
);

/// Return true if two ops can be fused — they must have the same executor
/// assignment, or at least one must be unassigned (e.g. constants, casts).
static bool canFuse(Operation *consumer, Operation *producer) {
    // Ops without an executor assignment can fuse with anything.
    if (!consumer->hasAttr("torq-executor") || !producer->hasAttr("torq-executor"))
        return true;
    return getTargetExecutor(consumer) == getTargetExecutor(producer);
}

extern llvm::cl::opt<bool> clDisableSlicing;

namespace {

enum class TileAndFuseProducersFuseMode {
    MaxSize,
    MaxSizeAllDoms,
    MaxProducers,
    OnlyPatterns,
};

// Only slices of tensor.empty are folded: slices of loop iter_args must stay so that bufferization
// can write in place into the loop destination.
static void
addTileAndFuseCleanupPatterns(MLIRContext *context, scf::SCFTileAndFuseOptions &options) {
    RewritePatternSet cleanupPatterns(context);
    tensor::populateFoldTensorEmptyPatterns(cleanupPatterns);
    options.cleanupPatterns = FrozenRewritePatternSet(std::move(cleanupPatterns));
}

// Result of fitTileToMemory.
//
// The probe is stricter than the real pipeline. It skips the LRAM-residency
// recovery on purpose, because the recovery costs DMA and that DMA should not
// change the tile choice. It also models memory conservatively. So the probe
// can place less than the real pipeline can.
//
// That makes the answer one-way. A tile that fits the probe also fits the real
// pipeline. The reverse does not hold: a tile the probe rejects may still be
// fine. NoFit is that case, so callers must not read it as an error.
enum class TileFit {
    FitsUnchanged, // the first tile already fits
    FitsShrunk,    // a smaller tile fits
    NoFit,         // nothing fits, sizes holds the minimum
    ProbeFail,     // the probe itself broke, do not use sizes
};

static bool isPointwiseNchwConv(Operation *op);
static bool pointwiseChainNeedsSpatialTile(Operation *op);
static Operation *peelToPointwiseNchwConv(Operation *op, Operation *consumerOp);

static llvm::cl::opt<TileAndFuseProducersFuseMode> clTorqTileAndFuseProducersFuseMode(
    "torq-tile-and-fuse-producers-fuse-mode",
    llvm::cl::desc("Selects one of three predefined values"),
    llvm::cl::values(
        clEnumValN(
            TileAndFuseProducersFuseMode::MaxSize, "max-size",
            "Prefer bigger tile over fusing more producers: tile size is set to make the consumer "
            "fit in memory; producers are fused only if they fit in the same tile size)"
        ),
        clEnumValN(
            TileAndFuseProducersFuseMode::MaxSizeAllDoms, "internal-max-size-all-domains",
            "Do not use this option! Calculate an intermidate value used by the max-producers "
            "option internally"
        ),
        clEnumValN(
            TileAndFuseProducersFuseMode::MaxProducers, "max-producers",
            "Prefer more producers over tile size: tile size is the biggest size that can still "
            "fit all the producers"
        ),
        clEnumValN(
            TileAndFuseProducersFuseMode::OnlyPatterns, "only-patterns",
            "Fuse producers only whene required to preserve patterns"
        )
    ),
    llvm::cl::init(TileAndFuseProducersFuseMode::MaxProducers) // Default value
);

// A relocation stores LRAM buffers to XRAM and loads them straight back. The
// tile-fit probe accepts it, so it can choose a tile that fits only with that DMA.
static llvm::cl::opt<bool> clProbeAvoidRelocation(
    "torq-probe-avoid-relocation",
    llvm::cl::desc("Prefer a tile whose LRAM plan does not relocate buffers when it needs "
                   "only a few more tiles"),
    llvm::cl::init(true)
);

// An extra tile costs a few kernel tasks. Relocating 6 KB per tile in the resnet50
// conv5_block1_0_conv group on SL2610 costs less than that; the MobileNetV2 and YOLO groups
// that gain on SR200 relocate 105 KB to 190 KB per tile.
static llvm::cl::opt<unsigned> clProbeRelocationMinBytes(
    "torq-probe-relocation-min-bytes",
    llvm::cl::desc("Least bytes a tile must relocate before the probe looks for a tile that "
                   "does not relocate"),
    llvm::cl::init(32 * 1024)
);

// A buffer computed in a tile and spilled is stored and loaded back in every tile, like a
// relocated one: the tanh GELU on 1x1024x64 bf16 on SR200 spills 256 KB per tile with 512-row
// tiles, and runs 46% faster with 344-row tiles that spill nothing. Only for elementwise groups,
// whose tiles are independent: a conv or matmul with smaller tiles reads its weights or input
// again or computes more halo, which made the rtdetr Conv_1007 layer 22% slower on SL2610.
static llvm::cl::opt<bool> clProbeAvoidSpills(
    "torq-probe-avoid-spills",
    llvm::cl::desc("In an elementwise group, count the computed buffers that the LRAM plan of a "
                   "tile spills as relocated, so that the probe also looks for a tile that does "
                   "not spill them"),
    llvm::cl::init(true)
);

static llvm::cl::opt<unsigned> clProbeRelocationMaxTileGrowth(
    "torq-probe-relocation-max-tile-growth",
    llvm::cl::desc("Most additional tiles, in percent, worth a tile whose LRAM plan does not "
                   "relocate buffers"),
    llvm::cl::init(50)
);

static llvm::cl::opt<bool> clDisableAvoidProducerRecompute(
    "torq-disable-tnf-avoid-producer-recompute",
    llvm::cl::desc("Allow fusing producers whose result slice is invariant in an enclosing tiled "
                   "loop, i.e. producers that get recomputed on every iteration of that loop"),
    llvm::cl::init(false) // Default value
);

static llvm::cl::opt<bool> clDisableRefitUnfusedProducers(
    "torq-disable-tnf-refit-unfused-producers",
    llvm::cl::desc("In max-producers mode, keep the tile fitted for producers that the tiling "
                   "then does not fuse, instead of fitting it again without them"),
    llvm::cl::init(false)
);

// The cycles a fused int8 conv producer spends recomputing the overlap of its tiles, and the
// cycles of writing its result to XRAM and reading it back.
struct RecomputeCost {
    Operation *principal;
    double workFactor, recomputeCycles, xramCycles;
};

// The int8 conv producers that the probe (see probeConvFusion) decided not to fuse. While
// `recompute` is set, the fuse control records there the recompute cost of each such producer
// it fuses, instead of applying the cost check.
struct ConvFusionDecisions {
    llvm::SmallPtrSet<Operation *, 8> rejected;
    llvm::MapVector<Operation *, RecomputeCost> *recompute = nullptr;
};

// The estimated cost of a tile loop nest (or of an untiled group): the bytes it reads from XRAM,
// its MACs, the cycles its int8 conv producers spend recomputing the overlap of their tiles, its
// number of tiles, and the producers it fuses.
struct NestCost {
    double reads = 0, macs = 0, recompute = 0, tiles = 1;
    llvm::SmallPtrSet<Operation *, 16> fused;
};

static llvm::cl::opt<bool> clDisableCostAwareFusion(
    "torq-disable-tnf-cost-aware-fusion",
    llvm::cl::desc("For debugging: fuse optional int8 conv producers even when recomputing the "
                   "overlap between tiles costs more than writing their result to XRAM and "
                   "reading it back, as before the check existed. Also turns off the probe of "
                   "--torq-disable-tnf-probe-conv-fusion"),
    llvm::cl::init(false)
);

static llvm::cl::opt<bool> clDisableProbeConvFusion(
    "torq-disable-tnf-probe-conv-fusion",
    llvm::cl::desc("Decide whether to fuse each int8 conv producer with the recompute cost check "
                   "alone, without tiling the loop with and without it to compare the estimated "
                   "cycles (faster compile)"),
    llvm::cl::init(false)
);

// True when TileAndFuse decides the fusion of each int8 conv producer by tiling the loop with and
// without it (see decideConvProducersByProbe).
static bool probeConvFusion() { return !clDisableProbeConvFusion && !clDisableCostAwareFusion; }

const std::string TORQ_TNF_DISTANCE = "torq-tnf-distance";

void setSourcesDistance(Operation *op, std::optional<int64_t> distance) {
    if (!distance)
        return;

    for (auto operand : op->getOperands()) {
        if (auto srcOp = operand.getDefiningOp()) {
            srcOp->setAttr(
                TORQ_TNF_DISTANCE,
                IntegerAttr::get(
                    IntegerType::get(op->getContext(), 64, IntegerType::Signed), *distance - 1
                )
            );
        }
    }
}

// The number of sub-byte values that together occupy a whole number of bytes
// for `type`, i.e. the tile-size granularity that keeps every tile boundary
// byte-aligned. For widths that divide a byte this is just values-per-byte
// (i1 -> 8, i2 -> 4, i4 -> 2). For widths that don't (i6) it is the smallest
// group that lands on a byte boundary: 4 i6 values = 24 bits = 3 bytes -> 4.
// Returns 1 for anything that is not a sub-byte integer (>= 8 bits), as those
// already fill whole bytes and need no sub-byte alignment.
int64_t typeValuesPerByte(Type type) {
    auto shapedType = dyn_cast<ShapedType>(type);
    if (!shapedType)
        return 1;
    auto intType = dyn_cast<IntegerType>(shapedType.getElementType());
    if (!intType)
        return 1;
    unsigned width = intType.getWidth();
    if (width == 0 || width >= 8)
        return 1;
    // Smallest number of values whose total bits are a multiple of 8, so a tile
    // that is a multiple of it always starts and ends on a byte boundary.
    return 8 / std::gcd(8u, width);
}

// How many sub-byte values are packed into a single byte for `op` and the
// producers that get tiled together with it.
//
// Some quantized weights use sub-byte integer types: e.g. i4 packs 2 values per
// byte, i2 packs 4, i1 packs 8. The matmul itself works on the *dequantized*
// (bf16) weight, so the sub-byte types live on its producers (the dequant
// generic and the reshape ops upstream). We therefore look back through the
// producers feeding `op`, not just `op` itself.
//
// The walk is bounded to `op`'s fuse group: we only follow a producer that
// shares the fuse group, so we stay inside this tile and never wander into the
// activation input or another matmul's tile. The leaf operand types are still
// inspected before that check, so the packed weight is counted even though its
// binding/load is outside the group.
//
// Returns 1 when nothing sub-byte is found (meaning "every value already fills a
// whole byte, no alignment needed"). When several sub-byte widths are present we
// keep the largest pack factor, because that's the strictest alignment.
int64_t getSubByteValuesPerByte(Operation *op) {
    int64_t valuesPerByte = 1;

    SmallVector<Operation *> queue = {op};
    DenseSet<Operation *> visitedOps = {op};

    while (!queue.empty()) {
        Operation *currentOp = queue.pop_back_val();

        for (Value operand : currentOp->getOperands()) {
            valuesPerByte = std::max(valuesPerByte, typeValuesPerByte(operand.getType()));

            Operation *producerOp = operand.getDefiningOp();
            if (!producerOp || visitedOps.contains(producerOp))
                continue;

            // Stay inside this tile: only follow producers that share `op`'s
            // fuse group. Anything else (the activation input, another tile)
            // hands `op` a finished value and does not constrain it.
            if (!checkShareFuseGroup(op, producerOp))
                continue;

            visitedOps.insert(producerOp);
            queue.push_back(producerOp);
        }
    }

    return valuesPerByte;
}

// Round a tile size DOWN so it covers a whole number of bytes for sub-byte
// types.
//
// Sub-byte values are packed two-or-more to a byte (i4 -> 2 per byte). The DMA
// can only address whole bytes, so a tile that started on an odd value would
// begin "half a byte in", which the descriptor can't express (this is what
// broke bufferization). We avoid that by keeping every tile size a multiple of
// `valuesPerByte`; tile starts are multiples of the tile size, so byte-aligned
// tile sizes give byte-aligned tile boundaries.
//
// We only ever round *down* (shrinking keeps the "fits in memory" guarantee).
// When `size` is smaller than one whole byte's worth of values (0 < size <
// valuesPerByte) there is no byte-aligned tile that small, so we return 0 to
// signal "too small".
int64_t makeByteAlignedTileSize(int64_t valuesPerByte, int64_t domainSize, int64_t size) {
    if (valuesPerByte <= 1 || domainSize < valuesPerByte || size <= 0)
        return size;
    int64_t remainder = size % valuesPerByte;
    if (remainder == 0)
        return size;
    // size - remainder is 0 exactly when size < valuesPerByte, i.e. too small
    // to hold one whole byte's worth of values. We return that 0 as-is.
    return size - remainder;
}

// Record in `steps[dim]` the LCM of the constant right-hand sides of every
// floordiv/mod/ceildiv sub-expression whose left-hand side references loop
// dimension `dim`, and flag in `ceilDivs[dim]` whether any of them is a
// ceildiv (ceildiv only composes with step-aligned tile sizes).
void collectSemiAffineSteps(
    AffineExpr expr, llvm::SmallVectorImpl<int64_t> &steps, llvm::SmallVectorImpl<bool> &ceilDivs
) {
    auto binOp = dyn_cast<AffineBinaryOpExpr>(expr);
    if (!binOp)
        return;

    auto kind = binOp.getKind();
    if (kind == AffineExprKind::FloorDiv || kind == AffineExprKind::Mod ||
        kind == AffineExprKind::CeilDiv) {
        if (auto constant = dyn_cast<AffineConstantExpr>(binOp.getRHS())) {
            binOp.getLHS().walk([&](AffineExpr subExpr) {
                if (auto dimExpr = dyn_cast<AffineDimExpr>(subExpr)) {
                    unsigned dim = dimExpr.getPosition();
                    steps[dim] = std::lcm(steps[dim], constant.getValue());
                    ceilDivs[dim] = ceilDivs[dim] || kind == AffineExprKind::CeilDiv;
                }
            });
        }
    }

    collectSemiAffineSteps(binOp.getLHS(), steps, ceilDivs);
    collectSemiAffineSteps(binOp.getRHS(), steps, ceilDivs);
}

// Record in `plain`/`strided`/`stepped` the loop dims referenced by `expr`,
// where dims under the left-hand side of a floordiv/mod/ceildiv by a constant
// count as stepped (transitively), and dims scaled by a non-unit constant
// factor (e.g. d0 * 64) count as strided: slicing a strided dim only shifts
// the accessed window, it does not disturb the stepped structure itself.
void collectDimUsage(
    AffineExpr expr, bool underStep, bool scaled, llvm::SmallVectorImpl<bool> &plain,
    llvm::SmallVectorImpl<bool> &strided, llvm::SmallVectorImpl<bool> &stepped
) {
    if (auto dimExpr = dyn_cast<AffineDimExpr>(expr)) {
        if (underStep)
            stepped[dimExpr.getPosition()] = true;
        else if (scaled)
            strided[dimExpr.getPosition()] = true;
        else
            plain[dimExpr.getPosition()] = true;
        return;
    }
    auto binOp = dyn_cast<AffineBinaryOpExpr>(expr);
    if (!binOp)
        return;
    auto kind = binOp.getKind();
    bool isStep = (kind == AffineExprKind::FloorDiv || kind == AffineExprKind::Mod ||
                   kind == AffineExprKind::CeilDiv) &&
                  isa<AffineConstantExpr>(binOp.getRHS());
    bool lhsScaled = scaled, rhsScaled = scaled;
    if (kind == AffineExprKind::Mul) {
        if (auto constant = dyn_cast<AffineConstantExpr>(binOp.getRHS()))
            lhsScaled = lhsScaled || constant.getValue() != 1;
        if (auto constant = dyn_cast<AffineConstantExpr>(binOp.getLHS()))
            rhsScaled = rhsScaled || constant.getValue() != 1;
    }
    collectDimUsage(binOp.getLHS(), underStep || isStep, lhsScaled, plain, strided, stepped);
    collectDimUsage(binOp.getRHS(), underStep || isStep, rhsScaled, plain, strided, stepped);
}

// A loop dim whose index in some input map shares an expression with a
// floordiv/mod/ceildiv over *other* dims is "entangled" with them: e.g.
// depth-to-space reads channel ((d2 mod 2)*2 + d3 mod 2)*C_out + d1, so d1 is
// entangled with the parity of d2/d3. Tiling an entangled dim produces slices
// whose shapes no longer satisfy the invariants the downstream
// DepthToSpace/SpaceToDepth conversions match on, so it must stay whole.
// Dims scaled by a non-unit constant (d0 * 64 in an im2col-style map
// d1 mod K + d0 * 64) are exempt: tiling them only shifts the accessed
// window by whole rows, which the downstream op's own stride arithmetic
// absorbs, so they may be tiled freely.
llvm::DenseSet<unsigned> findEntangledDims(linalg::LinalgOp linalgOp, size_t numDims) {
    llvm::DenseSet<unsigned> entangled;
    for (OpOperand *operand : linalgOp.getDpsInputOperands()) {
        for (AffineExpr result : linalgOp.getMatchingIndexingMap(operand).getResults()) {
            SmallVector<bool> plain(numDims, false), strided(numDims, false),
                stepped(numDims, false);
            collectDimUsage(result, false, false, plain, strided, stepped);
            if (llvm::none_of(stepped, [](bool b) { return b; }))
                continue;
            for (unsigned dim = 0; dim < numDims; ++dim)
                if (plain[dim])
                    entangled.insert(dim);
        }
    }
    return entangled;
}

TilingInfo getTilingInfo(TilingInterface tilingInterfaceOp, int64_t sliceCount) {
    TilingInfo tilingInfo;

    auto loopIteratorTypes = tilingInterfaceOp.getLoopIteratorTypes();

    for (size_t domain = 0; domain < loopIteratorTypes.size(); ++domain) {
        if (loopIteratorTypes[domain] == utils::IteratorType::parallel)
            tilingInfo.tilingOrder.insert(domain);
    }

    // Never tile a dim that is entangled with another dim's floordiv/mod step
    // in an input map (see findEntangledDims); only the stepped dims may tile.
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(tilingInterfaceOp.getOperation()))
        for (unsigned dim : findEntangledDims(linalgOp, loopIteratorTypes.size()))
            tilingInfo.tilingOrder.remove(dim);

    OpBuilder builder(tilingInterfaceOp->getContext());
    auto [iterDomainOffsets, iterDomainSizes, iterDomainStrides] =
        getOffsetsSizesAndStrides(tilingInterfaceOp.getIterationDomain(builder));

    std::optional<SmallVector<int64_t>> iterDomainConstSizes =
        getConstantIntValues(iterDomainSizes);
    assert(iterDomainConstSizes && "iteration domain sizes are not constants");

    // Reduction tiling can move a group's principal generic into a marked loop. For example,
    // a conv pattern can anchor a group on a one-reduction-dimension generic. Its outer group
    // output can no longer reach that principal through operands. Only conv/pool principals
    // receive special minSize values below, so use the current op in that case.
    Operation *principalOp = tilingInterfaceOp;
    if (isMarkedFuseGroup(tilingInterfaceOp))
        if (Operation *found = getFuseGroupPrincipalOpBackward(tilingInterfaceOp))
            principalOp = found;

    // A Q conv that QConv2DConvert refuses is not a fuse group principal, so ConvPattern never
    // slices it: let its output channels tile below the slicing chunk.
    bool slicedNchwConv =
        isa<linalg::Conv2DNchwFchwOp>(principalOp) ||
        (isa<linalg::Conv2DNchwFchwQOp>(principalOp) && isFuseGroupPrincipalOp(principalOp));

    tilingInfo.minSize.append(loopIteratorTypes.size(), 1);
    if (!clDisableSlicing && sliceCount > 1) {
        if (isa<linalg::Conv2DNhwcHwcfOp>(principalOp)) {
            constexpr size_t dim = SlicingIterationDomainIndex::Conv2DNhwcHwcfOp;
            tilingInfo.minSize[dim] = std::min(
                sliceCount * getConvChannelGrouping(principalOp, sliceCount),
                (*iterDomainConstSizes)[dim]
            );
        }
        else if (slicedNchwConv) {
            constexpr size_t dim = SlicingIterationDomainIndex::Conv2DNchwFchwOp;
            tilingInfo.minSize[dim] = std::min(
                sliceCount * getConvChannelGrouping(principalOp, sliceCount),
                (*iterDomainConstSizes)[dim]
            );
        }
        else if (isa<linalg::DepthwiseConv2DNhwcHwcOp>(principalOp)) {
            tilingInfo.minSize[SlicingIterationDomainIndex::DepthwiseConv2DNhwcHwcOp] =
                sliceCount * kGrouping;
        }
        else if (isa<linalg::DepthwiseConv2DNchwChwOp>(principalOp)) {
            tilingInfo.minSize[SlicingIterationDomainIndex::DepthwiseConv2DNchwChwOp] =
                sliceCount * kGrouping;
        }
        else if (isa<linalg::PoolingNhwcMaxOp>(principalOp)) {
            tilingInfo.minSize[SlicingIterationDomainIndex::PoolingNhwcMaxOp] =
                sliceCount * kGrouping;
        }
        else if (isa<linalg::PoolingNchwMaxOp>(principalOp)) {
            tilingInfo.minSize[SlicingIterationDomainIndex::PoolingNchwMaxOp] =
                sliceCount * kGrouping;
        }
        else if (isa<linalg::PoolingNcwMaxOp>(principalOp)) {
            tilingInfo.minSize[SlicingIterationDomainIndex::PoolingNcwMaxOp] =
                sliceCount * kGrouping;
        }
    }

    tilingInfo.adjustSize.reserve(loopIteratorTypes.size());
    for (size_t index = 0; index < loopIteratorTypes.size(); ++index) {
        auto domainSize = (*iterDomainConstSizes)[index];
        tilingInfo.adjustSize.push_back([=](int64_t size) {
            return makeSdimFriendlyTileSize(domainSize, size);
        });
    }

    // A loop dimension referenced under a floordiv/mod/ceildiv in an indexing
    // map (e.g. the strided transpose-conv decomposition reads its input at
    // `d floordiv 2`) can only be tiled with a size that composes with that
    // step: MLIR's TilingInterfaceImpl requires the tile size to be 1, a
    // multiple of the step, or (except for ceildiv) a divisor of it, and
    // rejects anything else. Shrink such dims to a step-safe size up front.
    {
        SmallVector<int64_t> semiAffineSteps(loopIteratorTypes.size(), 1);
        SmallVector<bool> semiAffineCeilDivs(loopIteratorTypes.size(), false);
        if (auto linalgOp = dyn_cast<linalg::LinalgOp>(tilingInterfaceOp.getOperation())) {
            for (AffineMap map : linalgOp.getIndexingMapsArray())
                for (AffineExpr expr : map.getResults())
                    collectSemiAffineSteps(expr, semiAffineSteps, semiAffineCeilDivs);
        }
        for (size_t index = 0; index < loopIteratorTypes.size(); ++index) {
            int64_t step = semiAffineSteps[index];
            if (step <= 1)
                continue;
            bool ceilDivOnly = semiAffineCeilDivs[index];
            auto makeStepSafe = [=](int64_t size) {
                while (size > 1 && size % step != 0 && (ceilDivOnly || step % size != 0))
                    --size;
                return size;
            };
            tilingInfo.adjustSize[index] =
                composeSizeAdjustments(makeStepSafe, tilingInfo.adjustSize[index]);
        }
    }

    // If any sub-byte (e.g. i4) weight feeds this op, the innermost tiled
    // dimension must be byte-aligned (a multiple of values-per-byte) so the DMA
    // never sees a half-byte offset. Only the contiguous (innermost) axis is
    // packed; the outer dimensions step over whole rows, so they are already
    // byte-aligned for any tile size.
    int64_t valuesPerByte = getSubByteValuesPerByte(tilingInterfaceOp);
    if (valuesPerByte > 1 && !tilingInfo.tilingOrder.empty()) {
        int64_t innerDim = tilingInfo.tilingOrder.back();
        auto domainSize = (*iterDomainConstSizes)[innerDim];
        auto makeByteAligned = [=](int64_t size) {
            return makeByteAlignedTileSize(valuesPerByte, domainSize, size);
        };
        tilingInfo.adjustSize[innerDim] =
            composeSizeAdjustments(makeByteAligned, tilingInfo.adjustSize[innerDim]);

        // Also raise the *minimum* tile size for this dim, mirroring the conv/pool
        // minSize handling above. The shrink pass in fitTileToMemory seeds each
        // domain directly from minSize (bypassing adjustSize), so without this it
        // would try a width-1 sub-byte tile (e.g. 640x1xi4) that the DMA can't
        // address on a byte boundary. getSmallestTileSize returns the smallest
        // byte-aligned, SDIM-friendly tile for this dim (2 for i4).
        tilingInfo.minSize[innerDim] = std::max(
            tilingInfo.minSize[innerDim], getSmallestTileSize(tilingInfo, innerDim, domainSize)
        );
    }

    /**********************************************************************************************
     * The commented code below forces convolutions with stride 2 to have even tile sizes for
     * the H channel
     **********************************************************************************************
     *
     * Operation *principalOp = isMarkedFuseGroup(tilingInterfaceOp)
     *                              ? getFuseGroupPrincipalOpBackward(tilingInterfaceOp)
     *                              : tilingInterfaceOp;
     *
     * assert(principalOp != nullptr && "could not find the principal op of the fuse group");
     *
     * auto getFixpointF = [](std::function<int64_t(int64_t)> f1, std::function<int64_t(int64_t)>
     *f2) { return [=](int64_t size) { int64_t newSize = f2(f1(size)); while (newSize != size) {
     *             size = newSize;
     *             newSize = f2(f1(size));
     *         }
     *         return newSize;
     *     };
     * };
     *
     * auto makeEven = [](int64_t size) {
     *     return size - (size % 2);
     * };
     *
     * if (auto conv = dyn_cast<linalg::Conv2DNchwFchwOp>(principalOp)) {
     *     if (llvm::all_of(conv.getStrides(), [](APInt value) { return value == 2; })) {
     *         tilingInfo.adjustSize[1] = getFixpointF(makeEven, tilingInfo.adjustSize[1]);
     *     }
     * }
     * else if (auto dw = dyn_cast<linalg::DepthwiseConv2DNchwChwOp>(principalOp)) {
     *     if (llvm::all_of(dw.getStrides(), [](APInt value) { return value == 2; }))
     *         tilingInfo.adjustSize[1] = getFixpointF(makeEven, tilingInfo.adjustSize[1]);
     * }
     * else if (auto pooling = dyn_cast<linalg::PoolingNchwSumOp>(principalOp)) {
     *     if (llvm::all_of(pooling.getStrides(), [](APInt value) { return value == 2; }))
     *         tilingInfo.adjustSize[1] = getFixpointF(makeEven, tilingInfo.adjustSize[1]);
     * }
     * else if (auto pooling = dyn_cast<linalg::PoolingNchwMaxOp>(principalOp)) {
     *     if (llvm::all_of(pooling.getStrides(), [](APInt value) { return value == 2; }))
     *         tilingInfo.adjustSize[1] = getFixpointF(makeEven, tilingInfo.adjustSize[1]);
     * }
     */
    return tilingInfo;
}

// Add to `ops` all the ops that need to be cloned to support `op` and
// `producerOps` (including those ops); and add to `inputs` all the values that
// are needed to drive `ops`, and are not in `ops`. An op is added to `ops` if
// it is accessed by an op in `ops`, and is from the same pattern-fuse-group, or
// it's not a TilingInterface.
void collectOpsForMemoryCheck(
    Operation *op, const SetVector<Operation *> &producerOps, SmallVector<Operation *> &ops,
    SmallVector<Value> &inputs
) {
    SmallVector<Operation *> queue = {op};
    queue.reserve(queue.size() + producerOps.size());
    llvm::append_range(queue, producerOps);

    DenseSet<Operation *> visitedOps(producerOps.size());
    llvm::set_union(visitedOps, queue);

    SmallVector<Value> maybeInputs;

    while (!queue.empty()) {
        Operation *currentOp = queue.pop_back_val();

        // TODO(sflur): use visitUsedValuesDefinedAbove instead (from
        // mlir/include/mlir/Transforms/RegionUtils.h)?
        currentOp->walk([&](Operation *walkOp) {
            for (Value operand : walkOp->getOperands()) {
                Block *operandBlock = operand.getParentBlock();
                if (operandBlock != currentOp->getBlock()) {
                    // Constants / empties hoisted outside scf.forall are inputs of
                    // the extracted function. Nested-region values (linalg body
                    // args, pad yields) are not.
                    if (Operation *parent = operandBlock->getParentOp();
                        parent && parent->isProperAncestor(currentOp))
                        inputs.push_back(operand);
                    continue;
                }

                // BlockArguments are definitely inputs
                if (isa<BlockArgument>(operand)) {
                    inputs.push_back(operand);
                    continue;
                }

                // Value is either a BlockArgument or the result of an operation
                Operation *operandOp = operand.getDefiningOp();
                assert(operandOp);

                if (visitedOps.contains(operandOp))
                    continue;

                // Don't collect tiled operations
                if (llvm::isa<scf::ForOp, scf::ForallOp>(operandOp)) {
                    maybeInputs.push_back(operand);
                    continue;
                }

                if (llvm::isa<TilingInterface>(operandOp) &&
                    !checkShareFuseGroup(currentOp, operandOp)) {
                    maybeInputs.push_back(operand);
                    continue;
                }

                visitedOps.insert(operandOp);
                queue.push_back(operandOp);
            }
        });
    }

    // Now that we know all the visited ops, add the real inputs from
    // `maybeInputs` to `inputs`.
    for (Value input : maybeInputs) {
        if (!visitedOps.contains(input.getDefiningOp()))
            inputs.push_back(input);
    }

    ops.reserve(ops.size() + visitedOps.size());
    llvm::append_range(ops, visitedOps);
}

// An elementwise op over a full-size tensor (no broadcast operand) is tiled in its
// own loop, so its result is loaded per tile like an activation, even when its body
// only yields a constant (a lookup table that folded to one value). Broadcast bias
// and scale operands fold into the consumer instead.
static bool isElementwiseOverFullTensor(Operation *op) {
    auto genericOp = dyn_cast_if_present<linalg::GenericOp>(op);
    return genericOp && linalg::isElementwise(genericOp) &&
           llvm::all_of(genericOp.getIndexingMapsArray(), [](AffineMap map) {
               return map.isIdentity();
           });
}

// A per-channel bias or scale: a value that its users only read through a linalg.broadcast.
// Its broadcast folds into the consumer, so the producer is not tiled in its own loop.
static bool isOnlyBroadcast(Value v) {
    return !v.use_empty() && llvm::all_of(v.getUsers(), [](Operation *user) {
        return isa<linalg::BroadcastOp>(user);
    });
}

// How the probe module gets a value that it does not compute.
enum class ProbeInputKind {
    ConstantLike, // a tensor.empty, or a fill of one for a contraction's accumulator
    Payload,      // an argument marked kLramPayloadArgAttr: its per-tile slices are charged in LRAM
    Passthrough,  // an argument that stays in XRAM
};

// The kind of probe input of `input`, a value that the probe module of `consumerOp` does not
// compute. Constant-like values stay tensor.empty so LinalgSlicing still sees a bias add, not
// a residual. Live activations (that have a defining op) are payload args: still XRAM until
// checkTileFitsInMemory replaces their slices with LRAM allocs. A full-size alloc_tensor here
// cannot be shrunk by tiling the consumer. Model BlockArguments have no defining op and stay
// XRAM, matching the real pipeline, so matmul tiles are not over-cut.
static ProbeInputKind classifyProbeInput(Value input, Operation *consumerOp) {
    auto ty = dyn_cast<RankedTensorType>(input.getType());
    if (!ty || !ty.hasStaticShape())
        return ProbeInputKind::Passthrough;
    Operation *def = input.getDefiningOp();
    if (isConstantLikeProducer(input) &&
        (!isElementwiseOverFullTensor(def) || isOnlyBroadcast(input)))
        return ProbeInputKind::ConstantLike;
    if (!def)
        return ProbeInputKind::Passthrough;
    bool otherGroupOutput = isFuseGroupOutput(def) && !checkShareFuseGroup(consumerOp, def);
    if (otherGroupOutput || peelToPointwiseNchwConv(def, consumerOp) ||
        isElementwiseOverFullTensor(def))
        return ProbeInputKind::Payload;
    return ProbeInputKind::Passthrough;
}

// Whether `root` is computed from a dispatch load or a tensor function arg that is not marked
// kProbeComputedArgAttr, also through the values that region bodies use from above.
static bool dependsOnRuntimeInput(Value root) {
    SmallVector<Value> worklist{root};
    DenseSet<Value> seen;
    while (!worklist.empty()) {
        Value v = worklist.pop_back_val();
        if (!seen.insert(v).second)
            continue;
        if (auto arg = dyn_cast<BlockArgument>(v)) {
            Operation *parent = arg.getOwner()->getParentOp();
            if (auto funcOp = dyn_cast<FunctionOpInterface>(parent)) {
                if (isa<TensorType>(arg.getType()) &&
                    !funcOp.getArgAttr(arg.getArgNumber(), kProbeComputedArgAttr))
                    return true;
                continue;
            }
            llvm::append_range(worklist, parent->getOperands());
            continue;
        }
        Operation *def = v.getDefiningOp();
        if (isa<IREE::TensorExt::DispatchTensorLoadOp, IREE::HAL::InterfaceBindingSubspanOp>(def))
            return true;
        llvm::append_range(worklist, def->getOperands());
        def->walk([&](Operation *nested) {
            for (Value operand : nested->getOperands())
                if (!def->isAncestor(operand.getParentRegion()->getParentOp()))
                    worklist.push_back(operand);
        });
    }
    return false;
}

// Construct a module with a single function, that includes tilingInterfaceOp
// and producerOps, and any other producers needed to keep pattern-fuse-groups
// intact. In addition, other ops that are not TilingInterface, that drive the
// included ops are included. The function arguments are, in order, the sizes
// of the domains that can be tiled as in tilingIterDomsOrder, then live
// activation tensors (marked kLramPayloadArgAttr), then passthrough
// non-tensor/dynamic drivers and model block args. Constant-like producers are
// tensor.empty. Live activations stay as args so tiling can extract_slice them;
// checkTileFitsInMemory then charges those slices to LRAM. Model block args
// stay XRAM. The tile size arguments are left unused here as we don't do the
// tiling yet. This allows the function to be used when we initially check if an
// untiled op requires tiling at all.
ModuleOp extractOpsForMemoryCheck(
    const std::string &moduleName, Operation *consumerOp, const TilingInfo &tilingInfo = {},
    const SetVector<Operation *> &producerOps = {}
) {
    MLIRContext *context = consumerOp->getContext();
    Location loc = consumerOp->getLoc();

    OpBuilder builder(context);

    ModuleOp moduleOp = ModuleOp::create(builder, loc, moduleName);
    builder.setInsertionPointToStart(moduleOp.getBody());

    SmallVector<Operation *> ops;
    SmallVector<Value> inputs;
    collectOpsForMemoryCheck(consumerOp, producerOps, ops, inputs);

    // Uncloned producers become function arguments, see classifyProbeInput.
    SmallVector<Value> passthroughInputs;
    SmallVector<Value> payloadTensors;
    SmallVector<Value> constantLikeInputs;
    for (Value input : inputs) {
        switch (classifyProbeInput(input, consumerOp)) {
        case ProbeInputKind::ConstantLike:
            constantLikeInputs.push_back(input);
            break;
        case ProbeInputKind::Payload:
            payloadTensors.push_back(input);
            break;
        case ProbeInputKind::Passthrough: {
            // Dynamic live activations stay XRAM here, so their tiles are never
            // charged to LRAM below. The fit check is unsound for them; warn so
            // a dynamic-shape model cannot pass silently.
            auto ty = dyn_cast<RankedTensorType>(input.getType());
            if (ty && !ty.hasStaticShape() && input.getDefiningOp()) {
                input.getDefiningOp()->emitWarning(
                    "tile-and-fuse memory probe: dynamic live activation left "
                    "uncharged in the LRAM fit check"
                );
            }
            passthroughInputs.push_back(input);
            break;
        }
        }
    }

    SmallVector<Type> inputTypes;
    inputTypes.reserve(
        tilingInfo.tilingOrder.size() + payloadTensors.size() + passthroughInputs.size()
    );

    for (size_t i = 0; i < tilingInfo.tilingOrder.size(); ++i)
        inputTypes.push_back(builder.getIndexType());
    for (Value input : payloadTensors)
        inputTypes.push_back(input.getType());
    for (Value input : passthroughInputs)
        inputTypes.push_back(input.getType());

    FunctionType functionType = builder.getFunctionType(inputTypes, consumerOp->getResultTypes());

    // This counter is to give the dumps different names.
    static unsigned instanceCount = 0;
    std::ostringstream funcName;
    funcName << "extracted_ops_" << std::setw(3) << std::setfill('0') << instanceCount++;

    func::FuncOp funcOp = func::FuncOp::create(builder, loc, funcName.str(), functionType);
    funcOp.addEntryBlock();

    IRMapping extractionMap;

    auto markComputed = [&](unsigned idx, Value input) {
        if (!dependsOnRuntimeInput(input))
            funcOp.setArgAttr(idx, kProbeComputedArgAttr, builder.getUnitAttr());
    };
    auto args = funcOp.getFunctionBody().getArguments();
    unsigned argIdx = tilingInfo.tilingOrder.size();
    for (Value input : payloadTensors) {
        funcOp.setArgAttr(argIdx, kLramPayloadArgAttr, builder.getUnitAttr());
        markComputed(argIdx, input);
        extractionMap.map(input, args[argIdx++]);
    }
    for (Value input : passthroughInputs) {
        markComputed(argIdx, input);
        extractionMap.map(input, args[argIdx++]);
    }
    assert(argIdx == args.size() && "payload and passthrough args must match function signature");

    // We have to clone `ops` in the order they appear in their parent block.
    llvm::sort(ops, [](auto lhsOp, auto rhsOp) {
        assert(lhsOp->getBlock() == rhsOp->getBlock() && "ops are not from the same block");
        return lhsOp->isBeforeInBlock(rhsOp);
    });

    builder.setInsertionPointToStart(&funcOp.getFunctionBody().front());

    for (Value input : constantLikeInputs) {
        auto ty = cast<RankedTensorType>(input.getType());
        Value mapped =
            tensor::EmptyOp::create(builder, loc, ty.getShape(), ty.getElementType()).getResult();
        // A fill that initializes a matmul's accumulator must stay a fill:
        // conversion folds a constant init but cannot add an uninitialized one.
        auto isContractionInit = [&](OpOperand &use) {
            auto linalgOp = dyn_cast<linalg::LinalgOp>(use.getOwner());
            return linalgOp && llvm::is_contained(ops, use.getOwner()) &&
                   linalg::isaContractionOpInterface(linalgOp) && linalgOp.isDpsInit(&use);
        };
        auto fillOp = input.getDefiningOp<linalg::FillOp>();
        if (fillOp && llvm::any_of(input.getUses(), isContractionInit)) {
            Operation *scalarDef = fillOp.getInputs()[0].getDefiningOp();
            if (scalarDef && scalarDef->hasTrait<OpTrait::ConstantLike>()) {
                Value scalar = builder.clone(*scalarDef)->getResult(0);
                mapped = linalg::FillOp::create(builder, loc, scalar, mapped).getResult(0);
            }
        }
        extractionMap.map(input, mapped);
    }

    for (Operation *op : ops)
        builder.clone(*op, extractionMap);

    Operation *clonedConsumerOp = extractionMap.lookupOrNull(consumerOp);
    assert(clonedConsumerOp);

    // NB: tileModuleForMemoryCheck relies on this being the last op in the
    // block, and clonedConsumerOp being it's immediate source.
    func::ReturnOp::create(builder, loc, clonedConsumerOp->getResults());

    return moduleOp;
}

// The probe input kind of each result of the TilingInterface ops in `funcOp`, the probe
// function of `consumerOp`, as if extractOpsForMemoryCheck had not cloned the op.
static DenseMap<Value, ProbeInputKind>
classifyProducerResults(func::FuncOp funcOp, Operation *consumerOp) {
    DenseMap<Value, ProbeInputKind> kinds;
    for (Operation &op : funcOp.getFunctionBody().front()) {
        if (!isa<TilingInterface>(op))
            continue;
        for (Value result : op.getResults())
            kinds[result] = classifyProbeInput(result, consumerOp);
    }
    return kinds;
}

// The ops of the body of `funcOp` that its results depend on, also through the regions of
// the tile loops. After tile-and-fuse, the originals of the fused producers stay in the body
// unused, or used only by other such originals, until a canonicalization erases them.
static DenseSet<Operation *> findLiveOps(func::FuncOp funcOp) {
    Block &body = funcOp.getFunctionBody().front();
    DenseSet<Operation *> live;
    SmallVector<Operation *> worklist = {body.getTerminator()};
    while (!worklist.empty()) {
        Operation *op = worklist.pop_back_val();
        op->walk([&](Operation *nested) {
            for (Value operand : nested->getOperands()) {
                Operation *def = operand.getDefiningOp();
                if (def && def->getBlock() == &body && live.insert(def).second)
                    worklist.push_back(def);
            }
        });
    }
    return live;
}

// Replace all the uses of `result` by a new last argument of `funcOp`, of kind `kind`.
static LogicalResult replaceWithArg(func::FuncOp funcOp, Value result, ProbeInputKind kind) {
    unsigned argIdx = funcOp.getNumArguments();
    if (failed(funcOp.insertArgument(argIdx, result.getType(), {}, result.getLoc())))
        return failure();
    if (kind == ProbeInputKind::Payload)
        funcOp.setArgAttr(argIdx, kLramPayloadArgAttr, UnitAttr::get(funcOp.getContext()));
    if (!dependsOnRuntimeInput(result))
        funcOp.setArgAttr(argIdx, kProbeComputedArgAttr, UnitAttr::get(funcOp.getContext()));
    result.replaceAllUsesWith(funcOp.getArgument(argIdx));
    return success();
}

// Replace each producer that the tiling of `funcOp` left outside the tile loop by function
// arguments of the kinds in `kinds` (see classifyProducerResults). The real tiling computes
// such a producer in its own loop and writes its result to XRAM. Left in the probe, it is
// computed whole, with its whole result in LRAM. Two kinds of producer stay:
// - constant-like producers: a fill that initializes a contraction's accumulator must stay a
//   fill for the conversion (see extractOpsForMemoryCheck);
// - reshapes: they are views, so their result is not a buffer of its own.
// The new arguments come after the others.
static LogicalResult
replaceUnfusedProducersWithArgs(func::FuncOp funcOp, const DenseMap<Value, ProbeInputKind> &kinds) {
    Block &body = funcOp.getFunctionBody().front();
    DenseSet<Operation *> live = findLiveOps(funcOp);
    SmallVector<Operation *> unfused;
    for (Operation &op : body) {
        if (live.contains(&op) && isa<TilingInterface>(op) &&
            !isa<tensor::ExpandShapeOp, tensor::CollapseShapeOp>(op))
            unfused.push_back(&op);
    }

    // Users first: a producer that only fed a replaced producer then has no live user and
    // gets no argument.
    auto isLiveUse = [&](OpOperand &use) {
        return live.contains(body.findAncestorOpInBlock(*use.getOwner()));
    };
    for (Operation *op : llvm::reverse(unfused)) {
        for (Value result : op->getResults()) {
            auto kind = kinds.find(result);
            if (kind == kinds.end() || kind->second == ProbeInputKind::ConstantLike ||
                llvm::none_of(result.getUses(), isLiveUse))
                continue;
            LLVM_DEBUG(llvm::dbgs() << "  probe: unfused " << op->getName() << " is an argument\n");
            if (failed(replaceWithArg(funcOp, result, kind->second)))
                return failure();
        }
        // Replaced, or left without a live user by the replacement of its users.
        if (llvm::none_of(op->getUses(), isLiveUse)) {
            live.erase(op);
            if (op->use_empty())
                op->erase();
        }
    }
    return success();
}

// True if `moduleOp` has a collapse of several non-unit dims into a batch dim, as in
// [B, D, K, N] -> [B*D, K, N]. A tile of such a batch is a box of the source (whole rows of D,
// or a slice inside one row) only for some sizes, and the collapse_shape tiling interface can
// only prove that for a constant size. With a symbolic size it slices the covering box of whole
// rows, so a symbolic memory probe charges whole rows for any tile and rejects tiles that fit.
// Probes of such modules are therefore tiled with each candidate's concrete sizes instead.
static bool needsConcreteProbe(ModuleOp moduleOp) {
    return moduleOp
        .walk([](tensor::CollapseShapeOp op) {
            if (op.getType().getRank() != 3)
                return WalkResult::advance();
            auto group = op.getReassociationIndices().front();
            int nonUnit = llvm::count_if(group, [&](int64_t dim) {
                return op.getSrcType().getDimSize(dim) != 1;
            });
            return nonUnit > 1 ? WalkResult::interrupt() : WalkResult::advance();
        })
        .wasInterrupted();
}

// "symbolically" tile and fuse everything in the only function in `moduleOp`.
// Tile sizes are non-constant (hence "symbolically"), and are the first
// arguments of the only function in the module. The producers left outside the
// tile loop then become arguments, see replaceUnfusedProducersWithArgs.
// With `concreteSizes` it tiles with those instead, see needsConcreteProbe.
llvm::LogicalResult tileModuleForMemoryCheck(
    ModuleOp moduleOp, const TilingInfo &tilingInfo, size_t tileSizesCount,
    ArrayRef<OpFoldResult> concreteSizes = {}
) {
    OpBuilder builder(moduleOp->getContext());

    auto funcOp = cast<func::FuncOp>(&moduleOp.getBody()->front());
    auto clonedConsumerOp = cast<func::ReturnOp>(&funcOp.getFunctionBody().front().back())
                                .getOperand(0)
                                .getDefiningOp();

    // Left untiled: checkTileFitsInMemory tiles it with each candidate's sizes.
    if (concreteSizes.empty() && needsConcreteProbe(moduleOp))
        return success();

    // Initially set all tile sizes to 0 (don't tile).
    SmallVector<OpFoldResult> tileSizes(tileSizesCount, builder.getIndexAttr(0));
    // Drive the sizes that we can tile by the appropriate function args.
    auto tileSizeArgs = llvm::make_range(
        funcOp.getFunctionBody().args_begin(),
        funcOp.getFunctionBody().args_begin() + tilingInfo.tilingOrder.size()
    );
    for (auto [domain, arg] : llvm::zip_equal(tilingInfo.tilingOrder, tileSizeArgs))
        tileSizes[domain] = arg;

    scf::SCFTileAndFuseOptions options{};
    options.tilingOptions.setTileSizes(concreteSizes.empty() ? tileSizes : concreteSizes);
    addTileAndFuseCleanupPatterns(moduleOp->getContext(), options);

    // The kinds need the untiled consumer, which the tiling replaces.
    DenseMap<Value, ProbeInputKind> producerKinds =
        classifyProducerResults(funcOp, clonedConsumerOp);

    // Do the tile and fuse.
    IRRewriter rewriter(moduleOp->getContext());
    auto tiledResults = scf::tileConsumerAndFuseProducersUsingSCF(
        rewriter, cast<TilingInterface>(clonedConsumerOp), options
    );
    if (failed(tiledResults)) {
        LLVM_DEBUG(assert(false));
        return llvm::failure();
    }
    applyTiledResults(rewriter, clonedConsumerOp, *tiledResults);

    return replaceUnfusedProducersWithArgs(funcOp, producerKinds);
}

// The dual-slice tile of heavy convs that fitSliceTile found without the full-position check
// (clDeferTilePositionCheck), and what checkTilePositions needs to check it later.
struct UncheckedDualTile {
    SetVector<Operation *> producerOps;
    TilingInfo tilingInfo;
    SmallVector<int64_t> iterDomainSizes;
    SmallVector<OpFoldResult> startOffsets, startSizes;
    // The heavy convs that had kSingleSliceAttr during the search.
    SmallVector<Operation *> singleSliced;
};

class TileAndFusePass : public impl::TileAndFuseBase<TileAndFusePass> {
  private:
    // Normally one should use OpPassManager, and run it with the pass'
    // runPipeline. This is not possible in this case as it requires that only
    // operations nested under the current operation can be scheduled, and we
    // want to run on a module. Hence, we have to use PassManager. PassManager
    // requires a context to be constructed (and is not copy constructable).
    // Hence, we delay the construction until its first use, and we don't copy
    // it (will be constructed again in the new pass).
    std::unique_ptr<PassManager> assignAddressesPipelineOptimized_;
    std::unique_ptr<PassManager> assignAddressesPipelineNotOptimized_;
    // The optimized pipeline with the slices of each scf.forall sharing their
    // buffers, as the real pipeline's first attempt does (see FoldConvert). Used
    // only while probing weight-heavy convs dual-sliced and batched matmul tiles,
    // see probeWithSharedSliceBuffers_.
    std::unique_ptr<PassManager> assignAddressesPipelineSharedSlices_;
    bool probeWithSharedSliceBuffers_ = false;

    // Set while findRelocationFreeTile probes; the LRAM plan must not relocate.
    bool probeRejectsRelocation_ = false;
    // Set while fitTileToMemory probes a group whose spills count, see clProbeAvoidSpills.
    bool probeCountsSpills_ = false;
    // Memory probe answers within one search, keyed by tile sizes only: the relocated bytes
    // of the LRAM plan, nullopt when the tile does not fit. Nothing else the probe reads,
    // `offsets` included, changes during a search. A search starts and returns with an
    // empty cache, so no probe of another kind reads its answers.
    std::map<SmallVector<int64_t>, std::optional<int64_t>> probeCache_;

    // Full validation and its retry must retain position-dependent producer shapes.
    bool probeAllTilePositions_ = false;

    // Memory probe answers of this function, keyed by getTileFitProbeKey: whether the module
    // fits, and the bytes its LRAM plan relocates. The repeated layers of a model give many
    // identical probe modules.
    struct ProbeAnswer {
        bool fits;
        int64_t relocatedBytes;
    };
    llvm::DenseMap<std::pair<uint64_t, uint64_t>, ProbeAnswer> moduleProbeCache_;

    // Bytes the LRAM plan of the last tile the probe accepted relocates.
    int64_t lastFitRelocatedBytes_ = 0;

    // The same probes built for a smaller tile budget, one set per budget percent.
    struct BudgetPipelines {
        std::unique_ptr<PassManager> optimized, notOptimized, sharedSlices;
    };
    std::map<int, BudgetPipelines> budgetPipelines_;
    // Budget percent for the tile loop being fitted, or -1 for the whole LRAM.
    int tileBudgetPercent_ = -1;
    // Whether this function's loops get the smaller budgets. See runOnOperation.
    bool reducedBudgets_ = false;
    // tileBudgetPercent_ outside the matmul loops: the smaller budget in a function with
    // reducedBudgets_, else -1 (the whole LRAM).
    int defaultBudgetPercent_ = -1;

    // Holds all the untiled ops we have already tiled, so we don't tile them
    // again.
    llvm::DenseSet<Operation *> untiledTiledOps_;

    // With probeConvFusion(): see ConvFusionDecisions.
    ConvFusionDecisions convDecisions_;

    // Weight tiles shared with the other exports of the executable, or null.
    SharedWeightTiles *sharedWeightTiles_ = nullptr;

    // Whether another export tiled an op that reads the weights `tiOp` reads.
    bool hasSharedWeightTile(TilingInterface tiOp) const;

    // The sizes of `tileSizes` with the dims that tile a weight operand set to the tile another
    // export chose for that operand. Unchanged if no export recorded one. Raises `budget` to the
    // largest budget those tiles were fitted against.
    SmallVector<OpFoldResult> getSharedWeightTile(
        TilingInterface tiOp, const SetVector<Operation *> &producerOps,
        ArrayRef<OpFoldResult> tileSizes, int &budget
    ) const;

    // Records the tile of each weight operand of a tiled op and its fused producers, or, in the
    // other exports, warns if one differs from the recorded tile: the tiling can refuse a producer
    // that the shared tile was mapped through.
    void shareWeightTiles(
        TilingInterface tiOp, const SetVector<Operation *> &fusedProducers,
        ArrayRef<OpFoldResult> tileSizes
    );

  public:
    TileAndFusePass() {}

    explicit TileAndFusePass(
        const TileAndFuseOptions &options, SharedWeightTiles *sharedWeightTiles = nullptr
    )
        : sharedWeightTiles_(sharedWeightTiles) {
        this->sliceCount = options.sliceCount;
    }

    TileAndFusePass(const TileAndFusePass &pass)
        : TileAndFuseBase(pass), sharedWeightTiles_(pass.sharedWeightTiles_) {
        this->sliceCount = pass.sliceCount;
    }

    void runOnOperation() override;

  private:
    void initPipelines(MLIRContext *context);

    llvm::LogicalResult runAssignAddressesPipeline(ModuleOp moduleOp, bool optimizeForTileAndFuse);

    llvm::FailureOr<bool> checkModuleFitsInMemory(ModuleOp moduleOp, bool optimizeForTileAndFuse);
    llvm::FailureOr<bool>
    runMemoryProbe(ModuleOp moduleOp, bool optimizeForTileAndFuse, bool &erred);

    bool needsTiling(TilingInterface tiOp);

    // True if a tile loop rooted at `tiOp` gets the matmul tile budget.
    bool getsMatmulTileBudget(TilingInterface tiOp) const;

    llvm::FailureOr<bool> checkTileFitsInMemory(
        ModuleOp moduleOp, const TilingInfo &tilingInfo, ArrayRef<OpFoldResult> offsets,
        ArrayRef<OpFoldResult> sizes
    );

    // checkTileFitsInMemory through probeCache_
    llvm::FailureOr<bool> probeTileFits(
        ModuleOp moduleOp, const TilingInfo &tilingInfo, ArrayRef<OpFoldResult> offsets,
        ArrayRef<OpFoldResult> sizes
    );

    void tileAndFuse(TilingInterface tiOp, const DenseSet<TilingInterface> &toTileOps);

    LogicalResult searchTileSizeForDim(
        IRRewriter &rewriter, ModuleOp moduleOp, const TilingInfo &tilingInfo,
        MutableArrayRef<OpFoldResult> offsets, MutableArrayRef<OpFoldResult> sizes, size_t dim,
        int64_t iterDomainSize, int64_t minFactor, int64_t maxFactor
    );

    void resetTilingInfoAndProducerOps(
        TilingInterface tiOp, ArrayRef<int64_t> iterDomainConstSizes,
        SetVector<Operation *> &producerOps, TilingInfo &tilingInfo
    );

    std::optional<llvm::SmallPtrSet<Operation *, 8>> findUnfusedProducers(
        IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainSizes,
        ArrayRef<OpFoldResult> tileSizes, SetVector<Operation *> &producerOps,
        const SetVector<Operation *> &requiredProducers, const DenseSet<TilingInterface> &toTileOps
    );

    TileFit fitSliceTile(
        TilingInterface tiOp, const SetVector<Operation *> &producerOps,
        const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainConstSizes,
        SmallVector<Operation *> &heavyConvs, MutableArrayRef<OpFoldResult> tileOffsets,
        MutableArrayRef<OpFoldResult> tileSizes,
        std::optional<UncheckedDualTile> *unchecked = nullptr
    );

    class SliceCandidates;

    TileFit probeSingleSliceTile(
        TilingInterface tiOp, ArrayRef<Operation *> heavyConvs,
        const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
        ArrayRef<int64_t> iterDomainConstSizes, ArrayRef<OpFoldResult> iterDomainOffsets,
        ArrayRef<OpFoldResult> iterDomainSizes, TileFit tileFit,
        SmallVector<OpFoldResult> &tileOffsets, SmallVector<OpFoldResult> &tileSizes,
        std::optional<UncheckedDualTile> unchecked
    );

    TileFit finishTileFit(
        TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
        ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
        const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
        SmallVector<Operation *> &heavyConvs, TileFit tileFit,
        SmallVector<OpFoldResult> &tileOffsets, SmallVector<OpFoldResult> &tileSizes,
        std::optional<UncheckedDualTile> unchecked = std::nullopt
    );

    TileFit fitAndFinishTile(
        TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
        ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
        const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
        SmallVector<Operation *> &heavyConvs, SmallVector<OpFoldResult> &tileOffsets,
        SmallVector<OpFoldResult> &tileSizes
    );

    void refitWithoutUnfusedProducers(
        IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
        ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
        const DenseSet<TilingInterface> &toTileOps, SetVector<Operation *> &producerOps,
        TilingInfo &tilingInfo, SmallVector<Operation *> &heavyConvs, TileFit tileFit,
        SmallVector<OpFoldResult> &tileOffsets, SmallVector<OpFoldResult> &tileSizes
    );

    bool isRefitBetter(
        IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainSizes,
        ArrayRef<int64_t> iterDomainConstSizes, const DenseSet<TilingInterface> &toTileOps,
        SetVector<Operation *> &producerOps, const SetVector<Operation *> &requiredProducers,
        TileFit refit, ArrayRef<OpFoldResult> previousSizes, ArrayRef<OpFoldResult> tileSizes
    );

    std::optional<NestCost> measureTiling(
        IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainSizes,
        ArrayRef<OpFoldResult> tileSizes, TileAndFuseProducersFuseMode fuseMode,
        SetVector<Operation *> &producerOps, const DenseSet<TilingInterface> &toTileOps,
        llvm::MapVector<Operation *, RecomputeCost> *recomputeCosts = nullptr
    );

    std::optional<NestCost> measureWithout(
        IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
        ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
        const DenseSet<TilingInterface> &toTileOps, SetVector<Operation *> kept
    );

    std::optional<NestCost> measureAlone(
        IRRewriter &rewriter, Operation *producer, const SetVector<Operation *> &chain,
        const DenseSet<TilingInterface> &toTileOps
    );

    void decideConvProducersByProbe(
        IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
        ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
        const DenseSet<TilingInterface> &toTileOps, SetVector<Operation *> &producerOps,
        ArrayRef<OpFoldResult> tileSizes
    );

    TileFit fitTileToMemory(
        Operation *consumerOp, const SetVector<Operation *> &producerOps,
        const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
        MutableArrayRef<OpFoldResult> offsets, MutableArrayRef<OpFoldResult> sizes
    );

    TileFit searchTile(
        Operation *consumerOp, const SetVector<Operation *> &producerOps,
        const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
        MutableArrayRef<OpFoldResult> offsets, MutableArrayRef<OpFoldResult> sizes
    );

    TileFit checkTilePositions(
        Operation *consumerOp, const SetVector<Operation *> &producerOps,
        const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
        ArrayRef<OpFoldResult> startOffsets, ArrayRef<OpFoldResult> startSizes, TileFit fit,
        MutableArrayRef<OpFoldResult> offsets, MutableArrayRef<OpFoldResult> sizes
    );

    FailureOr<bool> shrinkRejectedTile(
        ModuleOp validation, const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
        MutableArrayRef<OpFoldResult> offsets, MutableArrayRef<OpFoldResult> sizes
    );

    FailureOr<std::optional<int64_t>> cutDomainWithoutRelocation(
        ModuleOp moduleOp, const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
        ArrayRef<OpFoldResult> offsets, SmallVectorImpl<OpFoldResult> &sizes, int64_t domain,
        int64_t maxCount
    );

    FailureOr<std::optional<int64_t>> findRelocationFreeTile(
        Operation *consumerOp, const SetVector<Operation *> &producerOps,
        const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
        ArrayRef<OpFoldResult> offsets, SmallVectorImpl<OpFoldResult> &sizes, int64_t maxCount
    );

    TileFit fitTileToMemoryAnyPlan(
        Operation *consumerOp, const SetVector<Operation *> &producerOps,
        const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
        MutableArrayRef<OpFoldResult> offsets, MutableArrayRef<OpFoldResult> sizes
    );

    TileFit fitTileToMemoryWithOrder(
        Operation *consumerOp, const SetVector<Operation *> &producerOps,
        const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
        MutableArrayRef<OpFoldResult> offsets, MutableArrayRef<OpFoldResult> sizes,
        std::optional<ArrayRef<int64_t>> forcedShrinkOrder
    );

    std::optional<scf::SCFTileAndFuseOptions::ControlFnResult> fuseControlMaxSize(
        IRRewriter &rewriter, bool allDomains, const DenseSet<TilingInterface> &toTileOps,
        mlir::tensor::ExtractSliceOp candidateSliceOp, OpResult producerOpResult,
        bool isDestinationOperand
    );

    FailureOr<scf::SCFTileAndFuseResult> tileAndFuseToSize(
        IRRewriter &rewriter, TilingInterface tilingInterfaceOp,
        llvm::ArrayRef<OpFoldResult> iterDomainSizes, SmallVector<OpFoldResult> tileSizes,
        TileAndFuseProducersFuseMode fuseMode,
        std::optional<llvm::SetVector<Operation *> *> producerOps,
        const DenseSet<TilingInterface> &toTileOps
    );
};

// The probes only measure the memory of IR they then drop, and the real pipeline runs the same
// passes, so the probes don't verify the IR after each pass.
static LogicalResult applyProbePassManagerOptions(PassManager &pm) {
    pm.enableVerifier(false);
    return applyPassManagerCLOptions(pm);
}

void TileAndFusePass::initPipelines(MLIRContext *context) {
    if (assignAddressesPipelineOptimized_ == nullptr) {
        assignAddressesPipelineOptimized_ = std::make_unique<PassManager>(context);

        if (failed(applyProbePassManagerOptions(*assignAddressesPipelineOptimized_)))
            assert(false);

        addPassesPostTileAndFuseUpToAssignLramAddresses(*assignAddressesPipelineOptimized_, true);
    }

    if (assignAddressesPipelineNotOptimized_ == nullptr) {
        assignAddressesPipelineNotOptimized_ = std::make_unique<PassManager>(context);

        if (failed(applyProbePassManagerOptions(*assignAddressesPipelineNotOptimized_)))
            assert(false);

        addPassesPostTileAndFuseUpToAssignLramAddresses(
            *assignAddressesPipelineNotOptimized_, false
        );
    }

    if (assignAddressesPipelineSharedSlices_ == nullptr) {
        assignAddressesPipelineSharedSlices_ = std::make_unique<PassManager>(context);

        if (failed(applyProbePassManagerOptions(*assignAddressesPipelineSharedSlices_)))
            assert(false);

        addPassesPostTileAndFuseUpToAssignLramAddresses(
            *assignAddressesPipelineSharedSlices_, true, /*isRealPipeline=*/false,
            SliceBufferSharing::InputsAndOutputs
        );
    }
}

llvm::LogicalResult
TileAndFusePass::runAssignAddressesPipeline(ModuleOp moduleOp, bool optimizeForTileAndFuse) {
    initPipelines(moduleOp->getContext());

    if (tileBudgetPercent_ >= 0) {
        MLIRContext *context = moduleOp->getContext();
        BudgetPipelines &p = budgetPipelines_[tileBudgetPercent_];
        if (!p.optimized) {
            p.optimized = std::make_unique<PassManager>(context);
            p.notOptimized = std::make_unique<PassManager>(context);
            p.sharedSlices = std::make_unique<PassManager>(context);
            for (PassManager *pm :
                 {p.optimized.get(), p.notOptimized.get(), p.sharedSlices.get()}) {
                if (failed(applyProbePassManagerOptions(*pm)))
                    assert(false);
            }
            addPassesPostTileAndFuseUpToAssignLramAddresses(
                *p.optimized, true, /*isRealPipeline=*/false, SliceBufferSharing::None,
                tileBudgetPercent_
            );
            addPassesPostTileAndFuseUpToAssignLramAddresses(
                *p.notOptimized, false, /*isRealPipeline=*/false, SliceBufferSharing::None,
                tileBudgetPercent_
            );
            addPassesPostTileAndFuseUpToAssignLramAddresses(
                *p.sharedSlices, true, /*isRealPipeline=*/false,
                SliceBufferSharing::InputsAndOutputs, tileBudgetPercent_
            );
        }
        if (optimizeForTileAndFuse && probeWithSharedSliceBuffers_)
            return p.sharedSlices->run(moduleOp);
        if (optimizeForTileAndFuse)
            return p.optimized->run(moduleOp);
        return p.notOptimized->run(moduleOp);
    }

    LLVM_DEBUG(llvm::dbgs() << "*** Running the pipeline for: " << moduleOp.getName() << "\n");

    auto result = llvm::failure();
    if (optimizeForTileAndFuse && probeWithSharedSliceBuffers_)
        result = assignAddressesPipelineSharedSlices_->run(moduleOp);
    else if (optimizeForTileAndFuse)
        result = assignAddressesPipelineOptimized_->run(moduleOp);
    else
        result = assignAddressesPipelineNotOptimized_->run(moduleOp);

    LLVM_DEBUG(
        llvm::dbgs() << "*** pipeline finished (" << (succeeded(result) ? "succeeded" : "failed")
                     << ")\n"
    );

    return result;
}

// Bytes the LRAM plans of the functions in `moduleOp` relocate.
static int64_t relocatedBytes(ModuleOp moduleOp) {
    int64_t bytes = 0;
    moduleOp.walk([&](FunctionOpInterface funcOp) {
        if (auto attr = funcOp->getAttrOfType<IntegerAttr>(kLramPlanRelocatesAttr))
            bytes += attr.getInt();
    });
    return bytes;
}

// NB: moduleOp is mutated by this function, and can't be used again.
llvm::FailureOr<bool>
TileAndFusePass::checkModuleFitsInMemory(ModuleOp moduleOp, bool optimizeForTileAndFuse) {
    // Mark the module as a probe, so that AssignLramAddresses reports the bytes it
    // relocates and, in a strict probe, rejects a plan that relocates.
    moduleOp->setAttr(
        kTileFitProbeAttr, BoolAttr::get(moduleOp->getContext(), probeRejectsRelocation_)
    );
    if (probeCountsSpills_)
        moduleOp->setAttr(kTileFitProbeCountSpillsAttr, UnitAttr::get(moduleOp->getContext()));

    // The probe options that select the pipeline; the module attributes above are in the key.
    std::optional<std::pair<uint64_t, uint64_t>> key;
    if (clTileFitProbeCache)
        key = getTileFitProbeKey(
            moduleOp, {tileBudgetPercent_, optimizeForTileAndFuse, probeWithSharedSliceBuffers_},
            kMaxCachedProbeOps
        );
    auto cached = key ? moduleProbeCache_.find(*key) : moduleProbeCache_.end();
    if (cached != moduleProbeCache_.end() && !clVerifyTileFitProbeCache) {
        if (cached->second.fits)
            lastFitRelocatedBytes_ = cached->second.relocatedBytes;
        return cached->second.fits;
    }

    // A probe that printed an error runs again. One that printed only warnings is cached: its
    // warnings print once, for its first run.
    bool erred = false;
    FailureOr<bool> fits = runMemoryProbe(moduleOp, optimizeForTileAndFuse, erred);
    if (!key || failed(fits) || erred)
        return fits;
    ProbeAnswer answer{*fits, *fits ? lastFitRelocatedBytes_ : 0};
    if (cached != moduleProbeCache_.end() &&
        (cached->second.fits != answer.fits ||
         cached->second.relocatedBytes != answer.relocatedBytes))
        llvm::report_fatal_error("tile-fit probe cache: a cached answer differs from the probe");
    moduleProbeCache_.try_emplace(*key, answer);
    return fits;
}

// Run the probe pipelines on `moduleOp`: whether it fits in LRAM, or failure when the pipeline
// failed with another diagnostic. `erred` tells whether an error other than the LRAM overflow
// went through.
llvm::FailureOr<bool>
TileAndFusePass::runMemoryProbe(ModuleOp moduleOp, bool optimizeForTileAndFuse, bool &erred) {
    bool failure = false;
    erred = false;
    bool memoryOverflow = false;

    // The handler goes on the MLIRContext, which all worker threads share. But
    // these two flags belong to this call only. Sibling functions probe at the
    // same time, so skip diagnostics from other threads. Returning failure() is
    // safe. The engine tries handlers newest first and stops at the first one
    // that returns success, so the owner still gets it. This is what
    // mlir::ParallelDiagnosticHandler does.
    const uint64_t ownerThreadId = llvm::get_threadid();

    auto diagHandler = [&](mlir::Diagnostic &diag) -> LogicalResult {
        if (llvm::get_threadid() != ownerThreadId)
            return llvm::failure();

        if (memoryOverflow) {
            // If we already saw the OUT_OF_MEMORY_MESSAGE, suppress all messages.
            return llvm::success();
        }

        if (diag.str() == OUT_OF_MEMORY_MESSAGE) {
            memoryOverflow = true;
            // Signal that we are handling this issue (don't print error message).
            return llvm::success();
        }

        // Something else (other than the expected memory overflow) bad happened.
        failure = true;
        erred |= diag.getSeverity() == DiagnosticSeverity::Error;
        diag.append(" (encountered while running the pipeline to checking if a tile fits in memory)"
        );
        // Signal that we are not handling this issue (error message will be printed).
        return llvm::failure();
    };

    using DiagHandlerFn = std::function<LogicalResult(mlir::Diagnostic &)>;

    mlir::ScopedDiagnosticHandler diagHandlerRAII(
        moduleOp->getContext(),
        (optimizeForTileAndFuse ? DiagHandlerFn(diagHandler)
                                : DiagHandlerFn([&](mlir::Diagnostic &) {
                                      // Not reached today. Both callers pass true.
                                      // Kept the same so it cannot break the same way later.
                                      if (llvm::get_threadid() != ownerThreadId)
                                          return llvm::failure();
                                      failure = true;
                                      return llvm::failure();
                                  }))
    );

    if (failed(runAssignAddressesPipeline(moduleOp, optimizeForTileAndFuse))) {
        if (memoryOverflow)
            return false;

        // This assert is just to catch things early in debug
        LLVM_DEBUG(assert(!failure));

        if (failure)
            return llvm::failure();

        // The pipeline failed without OUT_OF_MEMORY_MESSAGE and without another
        // diagnostic. That is not a fit: grow-back must not grow to this size.
        // (Main's probe-diag race used to fall through as a false fit here.)
        return false;
    }

    assert(!memoryOverflow && "this should have been captured above");

    lastFitRelocatedBytes_ = relocatedBytes(moduleOp);
    return true;
}

// Peel tensor.cast to reach the underlying value.
static Value peelCasts(Value v) {
    while (auto castOp = v.getDefiningOp<tensor::CastOp>())
        v = castOp.getSource();
    return v;
}

// The extract_slice ops in `funcOp` that read a payload arg, directly or
// through other extract_slice ops (looking through tensor.cast). A payload arg
// is read through a chain such as
//   arg -> trim extract (full static shape) -> per-tile extract -> consumer
static llvm::SetVector<tensor::ExtractSliceOp> findPayloadSlices(func::FuncOp funcOp) {
    Block &body = funcOp.getFunctionBody().front();
    auto isPayloadArg = [&](Value v) -> bool {
        if (auto arg = dyn_cast<BlockArgument>(v))
            return arg.getOwner() == &body &&
                   funcOp.getArgAttr(arg.getArgNumber(), kLramPayloadArgAttr);
        return false;
    };

    SmallVector<tensor::ExtractSliceOp> allExtracts;
    funcOp.walk([&](tensor::ExtractSliceOp e) { allExtracts.push_back(e); });

    // Iterate to a fixpoint; the chains are short.
    llvm::SetVector<tensor::ExtractSliceOp> payloadSlices;
    bool changed = true;
    while (changed) {
        changed = false;
        for (auto e : allExtracts) {
            if (payloadSlices.contains(e))
                continue;
            Value src = peelCasts(e.getSource());
            auto srcExtract = src.getDefiningOp<tensor::ExtractSliceOp>();
            if (isPayloadArg(src) || (srcExtract && payloadSlices.contains(srcExtract))) {
                payloadSlices.insert(e);
                changed = true;
            }
        }
    }
    return payloadSlices;
}

// The innermost slice of each chain in `payloadSlices`: the ones no other
// payload slice reads (directly or through a tensor.cast). The real per-tile
// program reads only this region, not the outer full-shape trim.
static SmallVector<tensor::ExtractSliceOp>
keepInnermostSlices(const llvm::SetVector<tensor::ExtractSliceOp> &payloadSlices) {
    auto isPayloadSlice = [&](Operation *op) {
        auto extract = dyn_cast<tensor::ExtractSliceOp>(op);
        return extract && payloadSlices.contains(extract);
    };
    auto readByInnerSlice = [&](tensor::ExtractSliceOp e) {
        return llvm::any_of(e.getResult().getUsers(), [&](Operation *user) {
            if (auto castOp = dyn_cast<tensor::CastOp>(user))
                return llvm::any_of(castOp->getResult(0).getUsers(), isPayloadSlice);
            return isPayloadSlice(user);
        });
    };

    SmallVector<tensor::ExtractSliceOp> innermost;
    for (tensor::ExtractSliceOp e : payloadSlices) {
        if (!readByInnerSlice(e))
            innermost.push_back(e);
    }
    return innermost;
}

// Full-position placeholders must remain unencoded until shape specialization.
// AllocTensor's static-shape canonicalization preserves its location, but not
// arbitrary attributes. A probe-only name tracks these allocations across peeling.
// Between chargeLiveActivationSlices and encodeSpecializedProbePayloads, only
// FuseGroupPreservingCanonicalizerPass and PeelTileLoopsPass run (see
// checkTileFitsInMemory). A pattern added there that rebuilds an alloc_tensor
// with another location (e.g. a fused one) drops this name: that payload is then
// left unencoded, and the probe does not charge it to LRAM.
static constexpr StringLiteral kProbePayloadLocation = "torq.probe_lram_payload";

// Charge the slice the real pipeline keeps live. Sampled probes use its size at
// the first iteration; full-position probes specialize an unencoded placeholder
// before adding the LRAM encoding. Leave unresolved sampled slices in place.
static void
chargeSliceInLram(OpBuilder &builder, tensor::ExtractSliceOp extract, bool preserveDynamicSizes) {
    auto ty = dyn_cast<RankedTensorType>(extract.getType());
    if (!ty)
        return;
    if (!ty.hasStaticShape() && !preserveDynamicSizes) {
        SmallVector<int64_t> sizes;
        sizes.reserve(extract.getMixedSizes().size());
        for (OpFoldResult size : extract.getMixedSizes()) {
            llvm::FailureOr<int64_t> maybeSize = computeSizeAtFirstIteration(size);
            if (failed(maybeSize))
                break;
            sizes.push_back(*maybeSize);
        }
        // computeSizeAtFirstIteration already warned about the size it could
        // not resolve.
        if (static_cast<int64_t>(sizes.size()) != ty.getRank())
            return;
        ty = RankedTensorType::get(sizes, ty.getElementType());
    }
    builder.setInsertionPoint(extract);
    // The alloc carries the LRAM encoding the real pipeline would give the
    // slice, so the planner charges it. Its users (linalg operands) accept
    // the encoded, static type; the probe module still verifies.
    auto encodedTy = RankedTensorType::get(
        ty.getShape(), ty.getElementType(), createDenseEncoding(ty, torq_hl::MemorySpace::Lram)
    );
    // Full-position probes must specialize this allocation with the loop, not
    // freeze it at the first iteration before peeling has resolved the halo.
    SmallVector<Value> dynamicSizes;
    for (auto [dim, size] : llvm::enumerate(extract.getMixedSizes())) {
        if (ty.isDynamicDim(dim))
            dynamicSizes.push_back(getValueOrCreateConstantIndexOp(builder, extract.getLoc(), size)
            );
    }
    Location loc = extract.getLoc();
    if (preserveDynamicSizes)
        loc = NameLoc::get(builder.getStringAttr(kProbePayloadLocation), loc);
    Value alloc = bufferization::AllocTensorOp::create(
                      builder, loc, preserveDynamicSizes ? ty : encodedTy, dynamicSizes
    )
                      .getResult();
    extract.replaceAllUsesWith(alloc);
    extract.erase();
}

// True if `value` can change from one iteration of `loop` to the next: it is the loop's
// induction variable or one of its iter_args, or it is computed from one. A value defined
// inside the loop does not necessarily vary with it: in an interchanged nest
// for(n) { for(m) { ... } }, the inner m index is defined inside the n loop but does not
// depend on n. Values from ops with regions are conservatively assumed to vary.
static bool variesWithLoop(Value value, scf::ForOp loop, DenseSet<Value> &visited) {
    if (loop.isDefinedOutsideOfLoop(value) || !visited.insert(value).second)
        return false;
    if (auto arg = dyn_cast<BlockArgument>(value)) {
        Operation *owner = arg.getOwner()->getParentOp();
        if (owner == loop.getOperation())
            return true;
        // A nested loop's induction variable varies with `loop` only if its bounds or step do.
        // Its iter_args carry values from its body, so they are assumed to vary.
        auto nested = dyn_cast<scf::ForOp>(owner);
        if (!nested || value != nested.getInductionVar())
            return true;
        return llvm::any_of(
            ValueRange{nested.getLowerBound(), nested.getUpperBound(), nested.getStep()},
            [&](Value bound) { return variesWithLoop(bound, loop, visited); }
        );
    }
    Operation *def = value.getDefiningOp();
    if (def->getNumRegions() > 0)
        return true;
    return llvm::any_of(def->getOperands(), [&](Value operand) {
        return variesWithLoop(operand, loop, visited);
    });
}

// True if the offsets or sizes of `extract` vary with an enclosing scf.for, so
// each tile reads a different slice.
static bool isPerTileSlice(tensor::ExtractSliceOp extract) {
    for (auto loop = extract->getParentOfType<scf::ForOp>(); loop;
         loop = loop->getParentOfType<scf::ForOp>()) {
        DenseSet<Value> visited;
        if (llvm::any_of(extract->getOperands(), [&](Value operand) {
                return operand != extract.getSource() && variesWithLoop(operand, loop, visited);
            }))
            return true;
    }
    return false;
}

// Charge the live activation slices of the probe module in LRAM: each tile
// reads only its slice of a payload arg, and the real pipeline keeps that slice
// live in LRAM, so the probe must count it too. A fixed slice is not a per-tile
// read (for example the halves of a slice + concat that feed
// tensor.insert_slice), inside or outside the tile loop; its size does not
// change with the tile, so charging it can make every tile fail the probe.
// A full-position probe also leaves a slice that a tensor.pad reads: the conv lowering folds
// that pad into the conv's own padding only when it reads the slice, and an explicit pad of
// the placeholder would make the probe allocate a padded copy of the input that the real
// compile never has.
static void chargeLiveActivationSlices(func::FuncOp funcOp, bool preserveDynamicSizes) {
    OpBuilder builder(funcOp.getContext());
    for (tensor::ExtractSliceOp extract : keepInnermostSlices(findPayloadSlices(funcOp))) {
        if (preserveDynamicSizes && llvm::any_of(extract->getUsers(), [](Operation *user) {
                return isa<tensor::PadOp>(user);
            }))
            continue;
        if (isPerTileSlice(extract))
            chargeSliceInLram(builder, extract, preserveDynamicSizes);
    }
}

// Charge only the placeholders selected as per-tile reads BEFORE peeling: fully
// peeled reads no longer depend on a loop, and fixed non-tile reads must stay free.
// Delaying encoding also lets pad/cast shape inference run on ordinary tensors.
static LogicalResult encodeSpecializedProbePayloads(func::FuncOp funcOp) {
    bool unresolved = false;
    funcOp.walk([&](bufferization::AllocTensorOp alloc) {
        auto loc = dyn_cast<NameLoc>(alloc.getLoc());
        if (!loc || loc.getName().getValue() != kProbePayloadLocation)
            return;
        auto ty = dyn_cast<RankedTensorType>(alloc.getType());
        if (!ty || !ty.hasStaticShape()) {
            unresolved = true;
            return;
        }
        alloc->setLoc(loc.getChildLoc());
        // A payload can also be the init of a DPS op that writes over it (e.g. an elementwise
        // op on its own input). Its tied result would need the encoded type too, which the
        // lowering of the op does not accept, so leave such a payload unencoded, like a sampled
        // probe leaves a slice it cannot resolve.
        for (OpOperand &use : alloc->getUses()) {
            auto dps = dyn_cast<DestinationStyleOpInterface>(use.getOwner());
            if (dps && dps.isDpsInit(&use))
                return;
        }
        alloc->getResult(0).setType(RankedTensorType::get(
            ty.getShape(), ty.getElementType(), createDenseEncoding(ty, torq_hl::MemorySpace::Lram)
        ));
    });
    return failure(unresolved);
}

// Return true iff the tile fits in memory
llvm::FailureOr<bool> TileAndFusePass::checkTileFitsInMemory(
    ModuleOp moduleOp, const TilingInfo &tilingInfo, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes
) {
    OpBuilder builder(moduleOp->getContext());

    // Clone the module, as the check is distructive
    IRMapping map;
    OwningOpRef<ModuleOp> fixedModuleOp = cast<ModuleOp>(builder.clone(*moduleOp, map));

    auto funcOp = cast<func::FuncOp>(&fixedModuleOp->getBody()->front());
    // This counter is to give the dumps different names.
    static unsigned instanceCount = 0;
    std::ostringstream funcName;
    funcName << funcOp.getName().str() << "_" << std::setw(3) << std::setfill('0')
             << instanceCount++;
    funcOp.setName(funcName.str());

    builder.setInsertionPointToStart(&funcOp.getFunctionBody().front());
    SmallVector<OpFoldResult> concreteSizes(sizes.size(), builder.getIndexAttr(0));
    auto tileSizeArgs = llvm::make_range(
        funcOp.getFunctionBody().args_begin(),
        funcOp.getFunctionBody().args_begin() + tilingInfo.tilingOrder.size()
    );
    for (auto [domain, arg] : llvm::zip_equal(tilingInfo.tilingOrder, tileSizeArgs)) {
        // NB1: sizes[domain] is a Value/Attribute in the original module, so we
        // need to copy it to the fixedModuleOp before we can use it there.
        // NB2: as far as I can tell, it is almost always an attribute, except
        // when called from fuseControlMaxSize/Producers, where it is an affine
        // op, in which case we will try to evaluate its value in the first tile (ignoring offsets).
        llvm::FailureOr<int64_t> maybeSize = computeSizeAtFirstIteration(sizes[domain]);
        if (failed(maybeSize)) {
            LLVM_DEBUG(assert(false));
            return llvm::failure();
        }

        Value size = arith::ConstantOp::create(
            builder, funcOp->getLoc(), builder.getIntegerAttr(builder.getIndexType(), *maybeSize)
        );

        arg.replaceAllUsesWith(size);
        concreteSizes[domain] = builder.getIndexAttr(*maybeSize);
    }
    if (needsConcreteProbe(*fixedModuleOp) &&
        failed(tileModuleForMemoryCheck(*fixedModuleOp, tilingInfo, sizes.size(), concreteSizes)))
        return failure();

    // Tile sizes were function args. Charge live-activation slices at the tile
    // shape, preserving position-dependent sizes for full-position checks.
    chargeLiveActivationSlices(funcOp, probeAllTilePositions_);

    if (probeAllTilePositions_) {
        // Do this BEFORE the shared optimized pipeline samples middle iterations.
        // Repeated peeling resolves the actual producer halos at each boundary;
        // loops whose shapes are already invariant need not be expanded.
        // The extracted module is detached, so use a standalone pass manager,
        // just like the allocation pipeline, rather than a nested dynamic pipeline.
        PassManager shapes(fixedModuleOp->getContext());
        auto &funcPm = shapes.nest<func::FuncOp>();
        funcPm.addPass(createFuseGroupPreservingCanonicalizerPass());
        funcPm.addPass(createPeelTileLoopsPass());
        if (failed(applyProbePassManagerOptions(shapes)) || failed(shapes.run(*fixedModuleOp)))
            return llvm::failure();
        if (failed(encodeSpecializedProbePayloads(funcOp)))
            return llvm::failure();
        // The check asks whether the real compile can place the tile, so plan its LRAM like
        // the real compile does.
        (*fixedModuleOp)->setAttr(kTileFitReplanAttr, UnitAttr::get(fixedModuleOp->getContext()));
    }

    return checkModuleFitsInMemory(*fixedModuleOp, true);
}

llvm::FailureOr<bool> TileAndFusePass::probeTileFits(
    ModuleOp moduleOp, const TilingInfo &tilingInfo, ArrayRef<OpFoldResult> offsets,
    ArrayRef<OpFoldResult> sizes
) {
    auto constSizes = getConstantIntValues(sizes);
    assert(constSizes && "sizes are not constant");
    SmallVector<int64_t> key = *constSizes;
    auto [cached, isNew] = probeCache_.try_emplace(key);
    if (!isNew) {
        if (cached->second)
            lastFitRelocatedBytes_ = *cached->second;
        return cached->second.has_value();
    }
    llvm::FailureOr<bool> fits = checkTileFitsInMemory(moduleOp, tilingInfo, offsets, sizes);
    if (failed(fits)) {
        probeCache_.erase(cached);
        return llvm::failure();
    }
    if (*fits)
        cached->second = lastFitRelocatedBytes_;
    return *fits;
}

// Binary-search for the largest tile size along a single iteration domain that fits in memory.
// Precondition: the tile fits when sizes[domain] = div_ceil(iterDomainSize, maxFactor),
//               and does not fit when sizes[domain] = div_ceil(iterDomainSize, minFactor).
// Postcondition: sizes[domain] is set to the largest fitting tile size.
LogicalResult TileAndFusePass::searchTileSizeForDim(
    IRRewriter &rewriter, ModuleOp moduleOp, const TilingInfo &tilingInfo,
    MutableArrayRef<OpFoldResult> offsets, MutableArrayRef<OpFoldResult> sizes, size_t domain,
    int64_t iterDomainSize, int64_t minFactor, int64_t maxFactor
) {
    // TODO(sflur): rethinking the whole search. benchmark an example with
    // different tile sizes but the same factor and see if there's a difference.
    // I suspect the size does matter.
    // TODO(sflur): given the double div_ceil optimization below, the factor
    // space is not linear, hence the binary search is not splitting it in half
    // correctly in each step. The result is still valid, just could converge
    // faster. There are only about 2*sqrt(iterDomainSize) effective factors,
    // which optimally can reduce the search from log(iterDomainSize) to
    // log(sqrt(iterDomainSize)).
    // nth_factor(n) = if n <= sqrt(iterDomainSize) then n
    //                 else iterDomainSize / (2*sqrt(iterDomainSize) - n)
    // Now we can do a binary search over n between 1 and 2*sqrt(iterDomainSize).
    // For each n we calculate midFactor = nth_factor(n).
    while (maxFactor > minFactor + 1) {
        int64_t midFactor = midpoint(minFactor, maxFactor);

        int64_t tileSize = div_ceil(iterDomainSize, midFactor);
        tileSize = tilingInfo.adjustSize[domain](tileSize);
        assert(tileSize != 0); // assuming the initial maxFactor was valid

        sizes[domain] = rewriter.getIndexAttr(tileSize);

        llvm::FailureOr<bool> tileFits = probeTileFits(moduleOp, tilingInfo, offsets, sizes);
        if (failed(tileFits))
            return LogicalResult::failure();

        if (*tileFits) {
            // At the very end of the file there's a proof that the assignment
            // below is better than `maxFactor = midFactor`.
            maxFactor = div_ceil(iterDomainSize, div_ceil(iterDomainSize, midFactor));
        }
        else {
            // At the very end of the file there's a proof that the assignment
            // below is better than `minFactor = midFacto`.
            minFactor = div_ceil(iterDomainSize, div_ceil(iterDomainSize, midFactor) - 1) - 1;
        }
    }

    int64_t tileSize = div_ceil(iterDomainSize, maxFactor);
    tileSize = tilingInfo.adjustSize[domain](tileSize);
    assert(tileSize != 0); // assuming the initial maxFactor was valid

    sizes[domain] = rewriter.getIndexAttr(tileSize);

    return LogicalResult::success();
}

// True when `value` is `conv`'s result, or reaches it through producers of the
// tile that keep its shape (the rescale chain of the conv's fuse group).
static bool carriesConvResult(
    Value value, Operation *conv, const SetVector<Operation *> &producerOps, int depth = 0
) {
    Operation *def = value.getDefiningOp();
    if (def == conv)
        return true;
    if (!def || depth > 8 || !producerOps.contains(def))
        return false;
    ShapedType convType = cast<ShapedType>(conv->getResult(0).getType());
    return llvm::any_of(def->getOperands(), [&](Value operand) {
        auto type = dyn_cast<ShapedType>(operand.getType());
        return type && type.getShape() == convType.getShape() &&
               carriesConvResult(operand, conv, producerOps, depth + 1);
    });
}

// For each dim of `conv`'s [N, F, OH, OW] output, the domain of `tiOp` that tiles it:
// the conv's own dims, or the dims tiOp's indexing map sends to the operand carrying
// the conv result (e.g. the NCHW -> NHWC transpose after the conv). std::nullopt for
// a dim no domain tiles; an empty result when no operand carries the conv result.
static SmallVector<std::optional<int64_t>> getConvOutputDomains(
    TilingInterface tiOp, Operation *conv, const SetVector<Operation *> &producerOps
) {
    if (tiOp.getOperation() == conv)
        return {0, 1, 2, 3};
    auto linalgOp = dyn_cast<linalg::LinalgOp>(tiOp.getOperation());
    if (!linalgOp)
        return {};
    ShapedType convType = cast<ShapedType>(conv->getResult(0).getType());
    for (OpOperand *operand : linalgOp.getDpsInputOperands()) {
        auto type = dyn_cast<ShapedType>(operand->get().getType());
        if (!type || type.getShape() != convType.getShape() ||
            !carriesConvResult(operand->get(), conv, producerOps))
            continue;
        SmallVector<std::optional<int64_t>> domains;
        for (AffineExpr expr : linalgOp.getMatchingIndexingMap(operand).getResults()) {
            auto dim = dyn_cast<AffineDimExpr>(expr);
            domains.push_back(dim ? std::optional<int64_t>(dim.getPosition()) : std::nullopt);
        }
        return domains;
    }
    return {};
}

static int64_t staticBytes(Value value) {
    auto type = dyn_cast<ShapedType>(value.getType());
    if (!type || !type.hasStaticShape())
        return -1;
    return type.getNumElements() * llvm::divideCeil(type.getElementTypeBitWidth(), 8);
}

// How many times the tile `sizes` makes the matmul loop `linalgOp` load its weight (its
// largest input): once per row tile, the tiles of the parallel domains the weight does
// not index. 1 when the weight loads only once.
static int64_t countMatmulWeightLoads(
    linalg::LinalgOp linalgOp, ArrayRef<int64_t> iterDomainSizes, ArrayRef<OpFoldResult> sizes
) {
    OpOperand *weight = nullptr;
    for (OpOperand *input : linalgOp.getDpsInputOperands())
        if (staticBytes(input->get()) > (weight ? staticBytes(weight->get()) : -1))
            weight = input;
    if (!weight)
        return 1;
    llvm::SmallBitVector weightDims(iterDomainSizes.size());
    for (AffineExpr expr : linalgOp.getMatchingIndexingMap(weight).getResults())
        if (auto dim = dyn_cast<AffineDimExpr>(expr))
            weightDims.set(dim.getPosition());
    int64_t loads = 1;
    for (auto [d, iterator] : llvm::enumerate(linalgOp.getIteratorTypesArray())) {
        if (iterator != utils::IteratorType::parallel || weightDims.test(d) ||
            d >= iterDomainSizes.size())
            continue;
        std::optional<int64_t> tile = getConstantIntValue(sizes[d]);
        if (tile && *tile > 0)
            loads *= llvm::divideCeil(iterDomainSizes[d], *tile);
    }
    return loads;
}

// Number of tiles `sizes` splits the iteration domain into, or the int64 max
// when `fit` is not a fit or the count is unknown.
static int64_t countTiles(
    TileFit fit, ArrayRef<OpFoldResult> sizes, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainSizes
) {
    if (fit != TileFit::FitsUnchanged && fit != TileFit::FitsShrunk)
        return std::numeric_limits<int64_t>::max();

    int64_t count = 1;
    for (int64_t domain : tilingInfo.tilingOrder) {
        std::optional<int64_t> size = getConstantIntValue(sizes[domain]);
        if (!size || *size <= 0)
            return std::numeric_limits<int64_t>::max();
        int64_t domainCount = div_ceil(iterDomainSizes[domain], *size);
        if (domainCount == 0)
            return 0;
        if (count > std::numeric_limits<int64_t>::max() / domainCount)
            return std::numeric_limits<int64_t>::max();
        count *= domainCount;
    }
    return count;
}

// The most tiles worth a tile whose LRAM plan does not relocate, for a tile of
// `count` tiles that relocates. A relocation moves a whole tile buffer to XRAM and
// back, so a few more tiles with their halo and weight reads cost less. Many more
// tiles do not. 7 -> 8 tiles in the MobileNetV2 block 1 group on SR200 is worth it.
// 14 -> 64 tiles in google_proxy_modelA on SR200 is not. The result rounds down, so
// with the default 50% a tiling of 1 tile keeps its relocation.
//
// A tile that relocates more than half of the LRAM (`relocatedBytes`) is worth twice the
// tiles, unless --torq-probe-relocation-max-tile-growth allows more, or is 0 (no additional
// tile is worth it). For example a 3x3 stride-4 maxpool on 113x113x64 int8 on SL2610 fits
// 4 tiles of 16 channels by relocating 308 KB per tile, and 8 tiles of 8 channels without
// relocation.
//
// An elementwise group (`elementwise`) is worth twice the tiles too: its tiles have no halo
// or weights to read again. The tanh GELU on 1x4096x64 bf16 on SL2610 runs twice as fast
// with 7 tiles that do not spill as with 4 that do.
static int64_t maxRelocationFreeTiles(int64_t count, int64_t relocatedBytes, bool elementwise) {
    unsigned growth = clProbeRelocationMaxTileGrowth;
    if (growth > 0 &&
        (elementwise || relocatedBytes * 2 > static_cast<int64_t>(TorqHw::get().getLramSize())))
        growth = std::max(growth, 100u);
    return count * (100 + growth) / 100;
}

// The size of `domain` that splits it into `factor` tiles, or 0 when none does.
static int64_t tileSizeForFactor(
    const TilingInfo &tilingInfo, int64_t domain, int64_t domainSize, int64_t factor
) {
    return tilingInfo.adjustSize[domain](div_ceil(domainSize, factor));
}

// The alignment worth keeping for a tile of `size`: the largest power of 2 that divides
// it, up to 4. Kernels process rows in blocks of 4 (the WRAM transpose height) and
// handle a remainder with an extra, slower task in every tile.
static int64_t tileAlignment(int64_t size) { return std::min<int64_t>(4, size & -size); }

// The sizes to try for a tile count whose smallest size is `smallest`: first the
// smallest size with `alignment` that gives the same count, then `smallest` itself.
static SmallVector<int64_t, 2> candidateTileSizes(
    const TilingInfo &tilingInfo, int64_t domain, int64_t domainSize, int64_t smallest,
    int64_t alignment
) {
    int64_t aligned = div_ceil(smallest, alignment) * alignment;
    bool sameCount = div_ceil(domainSize, aligned) == div_ceil(domainSize, smallest);
    if (aligned != smallest && sameCount && tilingInfo.adjustSize[domain](aligned) == aligned)
        return {aligned, smallest};
    return {smallest};
}

// The sizes to try for `domain` of `sizes`, largest first: for 1, 2, ... more tiles in
// that domain, the candidates of candidateTileSizes, while the whole tiling has at most
// `maxCount` tiles. A larger size never has more tiles, so the order is also by tile count,
// and for one count the aligned size comes first.
static SmallVector<int64_t> relocationFreeCandidateSizes(
    const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes, ArrayRef<OpFoldResult> sizes,
    int64_t domain, int64_t maxCount
) {
    std::optional<int64_t> constSize = getConstantIntValue(sizes[domain]);
    assert(constSize && *constSize > 0 && "a fitted tile has a positive constant size");
    int64_t size = *constSize;
    int64_t domainSize = iterDomainSizes[domain];
    // Tiles in the other domains: the whole tiling has this many times the tiles of `domain`.
    int64_t otherTiles = countTiles(TileFit::FitsShrunk, sizes, tilingInfo, iterDomainSizes) /
                         div_ceil(domainSize, size);

    SmallVector<int64_t> candidates;
    // adjustSize rounds down, so several factors can give the same size, one after the
    // other. Probe each size once.
    int64_t previous = 0;
    for (int64_t factor = div_ceil(domainSize, size) + 1; factor <= domainSize; ++factor) {
        int64_t smallest = tileSizeForFactor(tilingInfo, domain, domainSize, factor);
        // Rounding to the LinalgSlicing chunk can cut the domain into more tiles than
        // allowed: then try the size without the rounding, which leaves a remainder on
        // one slice but no relocation
        if (smallest > 0 && otherTiles * div_ceil(domainSize, smallest) > maxCount &&
            tilingInfo.unalignedAdjustSize && tilingInfo.unalignedAdjustSize->first == domain)
            smallest = tilingInfo.unalignedAdjustSize->second(div_ceil(domainSize, factor));
        if (smallest == 0 || smallest >= size || smallest == previous)
            continue;
        previous = smallest;
        // candidateTileSizes keeps the count of `smallest`, so this bounds every candidate.
        if (otherTiles * div_ceil(domainSize, smallest) > maxCount)
            break;
        llvm::append_range(
            candidates,
            candidateTileSizes(tilingInfo, domain, domainSize, smallest, tileAlignment(size))
        );
    }
    // adjustSize can round the sizes of two factors out of order; the binary search in
    // cutDomainWithoutRelocation needs them sorted.
    llvm::sort(candidates, std::greater<int64_t>());
    candidates.erase(llvm::unique(candidates), candidates.end());
    return candidates;
}

// Cut `domain` of `sizes` into more tiles, as few as possible, until the probe
// places the tile without relocating buffers. Stop at `maxCount` tiles. Return the
// tile count, nullopt when no such tile fits, or failure when the probe breaks.
// `sizes` holds the tile on success.
//
// A smaller tile needs less LRAM, so whether a tile fits without relocation is
// (almost) monotonic in its size. Binary search the largest candidate that fits: about
// log2 probes instead of one per candidate, which matters when the tiling has many
// tiles. Where it is not monotonic, the search can return a tile with more tiles than
// needed, but always one that the strict probe accepted.
FailureOr<std::optional<int64_t>> TileAndFusePass::cutDomainWithoutRelocation(
    ModuleOp moduleOp, const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
    ArrayRef<OpFoldResult> offsets, SmallVectorImpl<OpFoldResult> &sizes, int64_t domain,
    int64_t maxCount
) {
    SmallVector<int64_t> candidates =
        relocationFreeCandidateSizes(tilingInfo, iterDomainSizes, sizes, domain, maxCount);
    if (candidates.empty())
        return std::optional<int64_t>();

    Builder builder(moduleOp->getContext());
    auto fitsWithoutRelocation = [&](size_t index) {
        sizes[domain] = builder.getIndexAttr(candidates[index]);
        return checkTileFitsInMemory(moduleOp, tilingInfo, offsets, sizes);
    };

    // The smallest candidate first: when it does not fit, no candidate does.
    size_t low = 0;
    size_t high = candidates.size() - 1;
    FailureOr<bool> fits = fitsWithoutRelocation(high);
    if (failed(fits))
        return failure();
    if (!*fits)
        return std::optional<int64_t>();

    // candidates[high] fits; the candidates before `low` do not.
    while (low < high) {
        size_t mid = low + (high - low) / 2;
        fits = fitsWithoutRelocation(mid);
        if (failed(fits))
            return failure();
        if (*fits)
            high = mid;
        else
            low = mid + 1;
    }
    sizes[domain] = builder.getIndexAttr(candidates[high]);
    return std::optional<int64_t>(
        countTiles(TileFit::FitsShrunk, sizes, tilingInfo, iterDomainSizes)
    );
}

// The domains the relocation-free search may cut: the tiled domains except the output
// channels of the group's weight-bearing principal op. A channel tile reads the whole
// activation again and leaves a partial channel vector in every tile. Empty when the
// channel domain is ambiguous, so that no channel is cut.
static SmallVector<int64_t> relocationFreeSearchDomains(
    Operation *consumerOp, const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainSizes
) {
    FailureOr<std::optional<int64_t>> channel =
        findPrincipalChannelDomain(consumerOp, producerOps, tilingInfo, iterDomainSizes);
    if (failed(channel))
        return {};
    // nullopt when the group has no output-channel domain to skip
    std::optional<int64_t> channelDomain = *channel;
    SmallVector<int64_t> domains;
    for (int64_t domain : tilingInfo.tilingOrder)
        if (domain != channelDomain)
            domains.push_back(domain);
    return domains;
}

// Find the tile with the fewest tiles, at most `maxCount`, that cuts one domain of
// `sizes` further and that the probe places without relocating buffers. Return the
// tile count, nullopt when there is none, or failure when the probe breaks. `sizes`
// holds the tile on success.
FailureOr<std::optional<int64_t>> TileAndFusePass::findRelocationFreeTile(
    Operation *consumerOp, const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainSizes, ArrayRef<OpFoldResult> offsets,
    SmallVectorImpl<OpFoldResult> &sizes, int64_t maxCount
) {
    OwningOpRef<ModuleOp> moduleOp = extractOpsForMemoryCheck(
        "fit_tile_to_memory", cast<TilingInterface>(consumerOp), tilingInfo, producerOps
    );
    if (failed(tileModuleForMemoryCheck(*moduleOp, tilingInfo, iterDomainSizes.size())))
        return failure();
    probeRejectsRelocation_ = true;
    llvm::scope_exit allowRelocation([&] { probeRejectsRelocation_ = false; });

    std::optional<int64_t> bestCount;
    SmallVector<OpFoldResult> bestSizes;
    for (int64_t domain :
         relocationFreeSearchDomains(consumerOp, producerOps, tilingInfo, iterDomainSizes)) {
        SmallVector<OpFoldResult> candidate(sizes.begin(), sizes.end());
        FailureOr<std::optional<int64_t>> count = cutDomainWithoutRelocation(
            *moduleOp, tilingInfo, iterDomainSizes, offsets, candidate, domain,
            bestCount ? *bestCount - 1 : maxCount
        );
        if (failed(count))
            return failure();
        if (!*count)
            continue;
        bestCount = *count;
        bestSizes = std::move(candidate);
    }
    if (bestCount)
        llvm::copy(bestSizes, sizes.begin());
    return bestCount;
}

// True if every tiled op of the probe of `consumerOp` and `producerOps` is elementwise.
static bool isElementwiseGroup(Operation *consumerOp, const SetVector<Operation *> &producerOps) {
    SmallVector<Operation *> ops;
    SmallVector<Value> inputs;
    collectOpsForMemoryCheck(consumerOp, producerOps, ops, inputs);
    return llvm::all_of(ops, [](Operation *op) {
        auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
        return !isa<TilingInterface>(op) || (linalgOp && linalg::isElementwise(linalgOp));
    });
}

// Find a tile for `consumerOp` that the memory probe accepts (searchTile) and, with
// clValidateTilePositions, check it at every tile position (checkTilePositions). `offsets` and
// `sizes` hold the starting tile, then the tile found.
TileFit TileAndFusePass::fitTileToMemory(
    Operation *consumerOp, const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainSizes, MutableArrayRef<OpFoldResult> offsets,
    MutableArrayRef<OpFoldResult> sizes
) {
    SmallVector<OpFoldResult> startOffsets(offsets.begin(), offsets.end());
    SmallVector<OpFoldResult> startSizes(sizes.begin(), sizes.end());
    TileFit fit = searchTile(consumerOp, producerOps, tilingInfo, iterDomainSizes, offsets, sizes);
    return checkTilePositions(
        consumerOp, producerOps, tilingInfo, iterDomainSizes, startOffsets, startSizes, fit,
        offsets, sizes
    );
}

// Find a tile for `consumerOp` that the memory probe accepts, and write it to
// `sizes`. Prefer a tile whose LRAM plan does not relocate buffers, if it needs
// only a few more tiles than the largest tile the probe accepts.
TileFit TileAndFusePass::searchTile(
    Operation *consumerOp, const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainSizes, MutableArrayRef<OpFoldResult> offsets,
    MutableArrayRef<OpFoldResult> sizes
) {
    llvm::SaveAndRestore countSpills(
        probeCountsSpills_, clProbeAvoidSpills && isElementwiseGroup(consumerOp, producerOps)
    );
    TileFit fit = fitTileToMemoryAnyPlan(
        consumerOp, producerOps, tilingInfo, iterDomainSizes, offsets, sizes
    );
    // The returned tile is the last one the probe accepted.
    // A small relocation costs less than the extra tile, see clProbeRelocationMinBytes.
    if (!clProbeAvoidRelocation || fit != TileFit::FitsShrunk || lastFitRelocatedBytes_ == 0 ||
        lastFitRelocatedBytes_ < clProbeRelocationMinBytes)
        return fit;

    int64_t count = countTiles(fit, sizes, tilingInfo, iterDomainSizes);
    SmallVector<OpFoldResult> strictSizes(sizes.begin(), sizes.end());
    FailureOr<std::optional<int64_t>> strictCount = findRelocationFreeTile(
        consumerOp, producerOps, tilingInfo, iterDomainSizes, offsets, strictSizes,
        maxRelocationFreeTiles(count, lastFitRelocatedBytes_, probeCountsSpills_)
    );
    // The relocating tile is valid, so a broken strict probe keeps it.
    if (failed(strictCount)) {
        LLVM_DEBUG(llvm::dbgs() << "relocation-free probe failed, keeping the tile\n");
        return fit;
    }
    LLVM_DEBUG({
        llvm::dbgs() << "relocating tile: " << count << " tiles, relocation-free: "
                     << (*strictCount ? std::to_string(**strictCount) : "none") << "\n";
    });
    if (*strictCount)
        llvm::copy(strictSizes, sizes.begin());
    return fit;
}

// With clValidateTilePositions, check the tile that searchTile found from `startOffsets` and
// `startSizes` (`fit`, `offsets` and `sizes`) at every tile position, where the search probes
// sampled ones. A tile that fails is shrunk, or else searched for again from the starting tile
// with the full-position probe. Returns the fit; `offsets` and `sizes` hold its tile.
TileFit TileAndFusePass::checkTilePositions(
    Operation *consumerOp, const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainSizes, ArrayRef<OpFoldResult> startOffsets,
    ArrayRef<OpFoldResult> startSizes, TileFit fit, MutableArrayRef<OpFoldResult> offsets,
    MutableArrayRef<OpFoldResult> sizes
) {
    if (!clValidateTilePositions || fit != TileFit::FitsShrunk)
        return fit;

    llvm::SaveAndRestore countSpills(
        probeCountsSpills_, clProbeAvoidSpills && isElementwiseGroup(consumerOp, producerOps)
    );
    OwningOpRef<ModuleOp> validation = extractOpsForMemoryCheck(
        "validate_tile_positions", cast<TilingInterface>(consumerOp), tilingInfo, producerOps
    );
    // The sampled tile is valid on its own, so a check that cannot run keeps it, as before this
    // check existed: returning ProbeFail would leave the op untiled.
    if (failed(tileModuleForMemoryCheck(*validation, tilingInfo, iterDomainSizes.size()))) {
        LLVM_DEBUG(llvm::dbgs() << "full-position validation failed to tile, keeping the tile\n");
        return fit;
    }

    probeAllTilePositions_ = true;
    llvm::scope_exit restoreSampling([&] { probeAllTilePositions_ = false; });
    probeCache_.clear();
    llvm::scope_exit clearValidationProbes([&] { probeCache_.clear(); });
    FailureOr<bool> allPositionsFit =
        checkTileFitsInMemory(*validation, tilingInfo, offsets, sizes);
    if (failed(allPositionsFit)) {
        LLVM_DEBUG(llvm::dbgs() << "full-position validation probe failed, keeping the tile\n");
        return fit;
    }
    if (*allPositionsFit)
        return fit;

    LLVM_DEBUG(llvm::dbgs() << "sampled tile fails full-position validation; shrinking it\n");
    FailureOr<bool> shrunk =
        shrinkRejectedTile(*validation, tilingInfo, iterDomainSizes, offsets, sizes);
    if (succeeded(shrunk) && *shrunk)
        return TileFit::FitsShrunk;

    // Retry once with the SAME search strategies and objective, but the sound
    // predicate. Do not repeatedly shrink the winning dimension or reselect the
    // same sampled false fit. All candidates of this retry see the full shapes.
    LLVM_DEBUG(llvm::dbgs() << "shrinking the rejected tile found no fit; retrying search\n");
    llvm::copy(startOffsets, offsets.begin());
    llvm::copy(startSizes, sizes.begin());
    return searchTile(consumerOp, producerOps, tilingInfo, iterDomainSizes, offsets, sizes);
}

// Shrink the tile in `sizes` that the full-position probe of `validation` rejected: a smaller
// tile in the domains the search shrank is the likely fit, and each full-position probe peels
// the tile loops, so restarting the search from the full domain costs many of them.
// Binary-search each shrunk domain, in tiling order, between its rejected size and its minimum,
// stopping at the first one whose minimum fits; a domain whose minimum does not fit stays at its
// minimum. True when a domain was searched, false when no minimum fits.
FailureOr<bool> TileAndFusePass::shrinkRejectedTile(
    ModuleOp validation, const TilingInfo &tilingInfo, ArrayRef<int64_t> iterDomainSizes,
    MutableArrayRef<OpFoldResult> offsets, MutableArrayRef<OpFoldResult> sizes
) {
    IRRewriter rewriter(validation->getContext());
    for (int64_t domain : tilingInfo.tilingOrder) {
        int64_t domainSize = iterDomainSizes[domain];
        int64_t rejected = *getConstantIntValue(sizes[domain]);
        int64_t minSize = tilingInfo.minSize[domain];
        if (rejected == domainSize || rejected <= minSize)
            continue;
        sizes[domain] = rewriter.getIndexAttr(minSize);
        FailureOr<bool> minFits = checkTileFitsInMemory(validation, tilingInfo, offsets, sizes);
        if (failed(minFits))
            return failure();
        if (!*minFits)
            continue;
        if (failed(searchTileSizeForDim(
                rewriter, validation, tilingInfo, offsets, sizes, domain, domainSize,
                /*minFactor=*/div_ceil(domainSize, rejected),
                /*maxFactor=*/div_ceil(domainSize, minSize)
            )))
            return failure();
        return true;
    }
    return false;
}

// Find a tile for `consumerOp` that the memory probe accepts, and write it to
// `sizes`. If the first tile is too big, shrink every domain to its minimum,
// then grow them back with binary search, as far as they still fit. See TileFit
// for the return values. NoFit is a normal answer, not an error.
TileFit TileAndFusePass::fitTileToMemoryAnyPlan(
    Operation *consumerOp, const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainSizes, MutableArrayRef<OpFoldResult> offsets,
    MutableArrayRef<OpFoldResult> sizes
) {
    probeCache_.clear();
    llvm::scope_exit clearSearchProbes([&] { probeCache_.clear(); });
    std::optional<SmallVector<int64_t>> channelFirstOrder =
        computeChannelFirstShrinkOrder(consumerOp, producerOps, tilingInfo, iterDomainSizes);
    if (!channelFirstOrder)
        return fitTileToMemoryWithOrder(
            consumerOp, producerOps, tilingInfo, iterDomainSizes, offsets, sizes, std::nullopt
        );

    SmallVector<OpFoldResult> originalOffsets(offsets.begin(), offsets.end());
    SmallVector<OpFoldResult> originalSizes(sizes.begin(), sizes.end());
    TileFit heuristicFit = fitTileToMemoryWithOrder(
        consumerOp, producerOps, tilingInfo, iterDomainSizes, offsets, sizes, std::nullopt
    );
    int64_t heuristicRelocatedBytes = lastFitRelocatedBytes_;

    // Both strategies return the unchanged full tile, so avoid a redundant
    // module clone and memory probe in the common no-tiling case.
    if (heuristicFit == TileFit::FitsUnchanged)
        return heuristicFit;

    SmallVector<OpFoldResult> channelOffsets(std::move(originalOffsets));
    SmallVector<OpFoldResult> channelSizes(std::move(originalSizes));
    TileFit channelFit = fitTileToMemoryWithOrder(
        consumerOp, producerOps, tilingInfo, iterDomainSizes, channelOffsets, channelSizes,
        ArrayRef<int64_t>(*channelFirstOrder)
    );

    int64_t heuristicCount = countTiles(heuristicFit, sizes, tilingInfo, iterDomainSizes);
    int64_t channelCount = countTiles(channelFit, channelSizes, tilingInfo, iterDomainSizes);
    // Prefer channel tiling on equal tile counts. Spatial tiling can introduce
    // overlapping halo reads and dynamic boundary padding, while channel tiles
    // are independent. Exclude the max sentinel so two failed probes do not
    // accidentally select the channel candidate.
    bool chooseChannel =
        channelCount != std::numeric_limits<int64_t>::max() && channelCount <= heuristicCount;

    LLVM_DEBUG({
        llvm::dbgs() << "weighted tile candidates: heuristic=" << heuristicCount
                     << " channel-first=" << channelCount
                     << " choose=" << (chooseChannel ? "channel-first" : "heuristic") << "\n";
    });

    if (chooseChannel) {
        llvm::copy(channelOffsets, offsets.begin());
        llvm::copy(channelSizes, sizes.begin());
        return channelFit;
    }
    // the channel-first search ran last; report the plan of the heuristic tile
    lastFitRelocatedBytes_ = heuristicRelocatedBytes;
    return heuristicFit;
}

TileFit TileAndFusePass::fitTileToMemoryWithOrder(
    Operation *consumerOp, const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainSizes, MutableArrayRef<OpFoldResult> offsets,
    MutableArrayRef<OpFoldResult> sizes, std::optional<ArrayRef<int64_t>> forcedShrinkOrder
) {
    // The grow-back pass below bounds every domain by iterDomainSizes, so the
    // caller's candidate must be the full domain (a pre-shrunk candidate would
    // have its bound lifted).
    assert(llvm::all_of(llvm::enumerate(iterDomainSizes), [&](auto it) {
        return getConstantIntValue(sizes[it.index()]) == it.value();
    }));

    OwningOpRef<ModuleOp> moduleOp = extractOpsForMemoryCheck(
        "fit_tile_to_memory", cast<TilingInterface>(consumerOp), tilingInfo, producerOps
    );

    if (failed(tileModuleForMemoryCheck(*moduleOp, tilingInfo, iterDomainSizes.size())))
        return TileFit::ProbeFail;

    // First establish that the original tile is not big enough.
    llvm::FailureOr<bool> tileFits = probeTileFits(*moduleOp, tilingInfo, offsets, sizes);
    if (failed(tileFits))
        return TileFit::ProbeFail;
    if (*tileFits) {
        if (!pointwiseChainNeedsSpatialTile(consumerOp))
            return TileFit::FitsUnchanged;
        // C-sliced dest still fits, but a live 1x1 producer dest will not
        // shrink with output-channel tiles. Continue so MaxProducers can
        // stream both groups in one loop.
    }

    IRRewriter rewriter(moduleOp->getContext());

    size_t growBackEnd = 0;
    const bool isMatmulTile = findTiledMatmul(consumerOp, producerOps) != nullptr;

    // Set when a shrink pass bailed out because the fit check itself failed
    // (as opposed to sweeping every domain without finding a fit).
    bool fitCheckFailed = false;

    // Shrink pass: set domains to their smallest valid tile, one by one, until
    // the tile fits. The smallest valid tile is usually 1, but for sub-byte
    // (e.g. i4) dimensions it is one byte's worth of values (2 for i4), because
    // a width-1 sub-byte slice can't be addressed on a byte boundary.
    //
    // Domain order: weight-bearing principals prioritize domains indexing the
    // larger of their activation and weight operands. Other matmul groups pick
    // the domain whose shrink removes the most group operand bytes first.
    //
    // The fallback pass continues from the first pass's all-minSize tile rather
    // than restarting from the full domain: that tile is already known not to
    // fit, and restarting would replay every first-pass fit check (each a full
    // LRAM-allocator run) for domains whose minSize equals the smallest size.
    auto shrinkPass = [&](bool fallback) {
        growBackEnd = 0;
        fitCheckFailed = false;

        SmallVector<int64_t> order;
        if (forcedShrinkOrder) {
            order.assign(forcedShrinkOrder->begin(), forcedShrinkOrder->end());
        }
        else {
            order.assign(tilingInfo.tilingOrder.begin(), tilingInfo.tilingOrder.end());
        }
        if (!forcedShrinkOrder) {
            if (std::optional<SmallVector<int64_t>> reordered = computeShrinkOrderByReduction(
                    consumerOp, producerOps, tilingInfo, iterDomainSizes, sizes, fallback
                ))
                order = std::move(*reordered);
        }

        for (int64_t domain : order) {
            int64_t minTileSize =
                fallback ? getSmallestTileSize(tilingInfo, domain, iterDomainSizes[domain])
                         : tilingInfo.minSize[domain];
            if (getConstantIntValue(sizes[domain]) == minTileSize)
                continue;

            auto position = llvm::find(tilingInfo.tilingOrder, domain);
            growBackEnd = std::max(
                growBackEnd, size_t(std::distance(tilingInfo.tilingOrder.begin(), position)) + 1
            );
            sizes[domain] = rewriter.getIndexAttr(minTileSize);
            tileFits = probeTileFits(*moduleOp, tilingInfo, offsets, sizes);
            if (failed(tileFits)) {
                fitCheckFailed = true;
                return LogicalResult::failure();
            }

            if (*tileFits)
                return LogicalResult::success();
        }
        return LogicalResult::failure();
    };

    // We try the shrinking pass twice, once with the preferred minSize, and if that is not small
    // enough, we try again with 1's.
    if (shrinkPass(false).failed()) {
        if (fitCheckFailed)
            return TileFit::ProbeFail;

        if (shrinkPass(true).failed()) {
            if (fitCheckFailed)
                return TileFit::ProbeFail;

            // Every domain is at its minimum and still nothing fits. That does
            // not make the op impossible. The probe is stricter than the real
            // pipeline (see TileFit), so a block it rejects at every tile size
            // can still compile.
            //
            // Keep the minimum tile in `sizes` and let the caller decide. Return
            // here: the grow-back loop below needs a tile that fits, and would
            // read a past-the-end iterator.
            LLVM_DEBUG(llvm::dbgs() << "  no probe tile fits; keeping the minimum tile\n");
            return TileFit::NoFit;
        }
    }

    // Both grow-back orders start from the same fitting tile left by shrinkPass.
    // Preserve the legacy boundary for non-matmul tiles: only domains through the
    // last one shrunk are eligible. Matmuls also revisit the first pass's N floor.
    if (isMatmulTile)
        growBackEnd = tilingInfo.tilingOrder.size();
    auto growBackDomains = tilingInfo.tilingOrder.getArrayRef().take_front(growBackEnd);
    SmallVector<OpFoldResult> minimumSizes(sizes.begin(), sizes.end());
    // Fails if a probe breaks while growing. Otherwise returns whether the final
    // re-probe confirms that the grown tile fits.
    auto growTile = [&](MutableArrayRef<OpFoldResult> candidate,
                        ArrayRef<int64_t> order) -> FailureOr<bool> {
        for (int64_t domain : order) {
            if (iterDomainSizes[domain] == 1 ||
                getConstantIntValue(candidate[domain]) == iterDomainSizes[domain])
                continue;

            int64_t fittingSize = *getConstantIntValue(candidate[domain]);
            int64_t maxFactor = div_ceil(iterDomainSizes[domain], fittingSize);
            candidate[domain] = rewriter.getIndexAttr(iterDomainSizes[domain]);
            FailureOr<bool> fits = probeTileFits(*moduleOp, tilingInfo, offsets, candidate);
            if (failed(fits))
                return failure();
            if (*fits)
                continue;

            if (failed(searchTileSizeForDim(
                    rewriter, *moduleOp, tilingInfo, offsets, candidate, domain,
                    iterDomainSizes[domain], /*minFactor=*/1, maxFactor
                )))
                return failure();
        }
        // The last search probe may have tested a different size. Restore the
        // selected tile's relocation count for the caller, including cache hits.
        FailureOr<bool> fits = probeTileFits(*moduleOp, tilingInfo, offsets, candidate);
        return succeeded(fits) && *fits;
    };

    // Here the final re-probe only restores the relocation count: keep the grown
    // tile even if the re-probe can't confirm it.
    SmallVector<int64_t> reverseOrder(llvm::reverse(growBackDomains));
    if (failed(growTile(sizes, reverseOrder)))
        return TileFit::ProbeFail;

    // Growing dimensions one at a time is order-dependent: a wider tile may fit only
    // by relocating, then prevent the height from growing. For example, 1x320 tiles
    // can relocate and need 12 iterations while 6x214 tiles fit without relocation
    // and need only 3. Retry in the opposite order from the original fitting tile
    // before the relocation-free search cuts the first candidate into even more tiles.
    //
    // Limit the extra probes to substantial relocations with multiple shrunk domains.
    // Keep matmul's tuned order and honor the options that disable relocation avoidance.
    int64_t relocated = lastFitRelocatedBytes_;
    auto shrunkDomains = llvm::count_if(growBackDomains, [&](int64_t domain) {
        return getConstantIntValue(minimumSizes[domain]) != iterDomainSizes[domain];
    });
    if (!isMatmulTile && clProbeAvoidRelocation && clProbeRelocationMaxTileGrowth > 0 &&
        relocated >= clProbeRelocationMinBytes && relocated > 0 && shrunkDomains > 1) {
        SmallVector<OpFoldResult> alternative(minimumSizes);
        // The retry probes tiles the first growth never tried. If one of them
        // breaks the probe, keep the tile found above instead of leaving the op
        // untiled.
        FailureOr<bool> alternativeFits = growTile(alternative, growBackDomains);
        // Do not exchange fewer tiles for more relocated bytes. Equal tile counts
        // keep the existing choice, including its established alignment preferences.
        if (succeeded(alternativeFits) && *alternativeFits && lastFitRelocatedBytes_ <= relocated &&
            countTiles(TileFit::FitsShrunk, alternative, tilingInfo, iterDomainSizes) <
                countTiles(TileFit::FitsShrunk, sizes, tilingInfo, iterDomainSizes)) {
            llvm::copy(alternative, sizes.begin());
        }
        else {
            // searchTile consumes the relocation count of whichever tile we keep.
            lastFitRelocatedBytes_ = relocated;
        }
    }

    return TileFit::FitsShrunk;
}

// Keep in sync with getPeelingTileSize, getSlicingTileSize and peelAndSlice in
// LinalgSlicingPass.cpp.
//
// Rows per slice that LinalgSlicing runs for one tile of `size` rows. The part
// that fills all slices is split evenly. The rest runs on fewer slices, or on
// one slice if it is shorter than two groupings.
static int64_t slicedTileCost(int64_t size, int64_t sliceCount, int64_t grouping) {
    if (size < 2 * grouping)
        return size;
    int64_t chunk = sliceCount * grouping;
    if (size >= chunk) {
        int64_t rem = size % chunk;
        return (size - rem) / sliceCount + slicedTileCost(rem, sliceCount, grouping);
    }
    int64_t rem = size % grouping;
    return grouping + slicedTileCost(rem, sliceCount, grouping);
}

// Rows per slice for the whole domain, tiled by `size`.
static int64_t
slicedDomainCost(int64_t domainSize, int64_t size, int64_t sliceCount, int64_t grouping) {
    int64_t full = domainSize / size, tail = domainSize % size;
    return full * slicedTileCost(size, sliceCount, grouping) +
           (tail ? slicedTileCost(tail, sliceCount, grouping) : 0);
}

// Round `size` down to a multiple of the chunk (slice count x grouping), but
// only if that lowers slicedDomainCost.
static int64_t
makeSliceAlignedTileSize(int64_t sliceCount, int64_t domainSize, int64_t size, int64_t grouping) {
    int64_t chunk = sliceCount * grouping;
    if (size <= chunk || size >= domainSize || size % chunk == 0)
        return size;
    int64_t aligned = size - size % chunk;
    if (slicedDomainCost(domainSize, aligned, sliceCount, grouping) <
        slicedDomainCost(domainSize, size, sliceCount, grouping))
        return aligned;
    return size;
}

// The domain of `consumerOp` that LinalgSlicing slices for this principal, or
// nullopt if LinalgSlicing leaves the principal on one slice. The slicing checks
// are shared with ElementwisePattern, ReciprocalPattern and ConvPattern.
static std::optional<int64_t> getSlicedDomain(
    Operation *principalOp, TilingInterface consumerOp, ArrayRef<int64_t> iterDomainSizes,
    int64_t sliceCount
) {
    std::optional<int64_t> dim;
    if (std::optional<int64_t> convDim = getConvSlicingDim(principalOp, sliceCount)) {
        if (consumerOp.getOperation() == principalOp)
            return convDim;
        // The consumer (e.g. the rescale of a conv) indexes the principal's result: slice
        // along the result dim of the principal's sliced loop dim
        AffineMap outMap = cast<linalg::LinalgOp>(principalOp)
                               .getIndexingMapMatchingResult(principalOp->getResult(0));
        if (std::optional<unsigned> pos =
                outMap.getResultPosition(getAffineDimExpr(*convDim, principalOp->getContext())))
            dim = *pos;
    }
    else {
        dim = getElementwiseSlicingDim(principalOp, sliceCount);
    }
    if (!dim)
        return std::nullopt;

    // The consumer must index the principal's result domain one to one.
    auto consumer = dyn_cast<linalg::LinalgOp>(consumerOp.getOperation());
    if (!consumer || !linalg::isElementwise(consumer))
        return std::nullopt;
    if (principalOp->getNumResults() != 1 || consumer->getNumResults() != 1)
        return std::nullopt;
    auto pType = dyn_cast<ShapedType>(principalOp->getResultTypes()[0]);
    auto cType = dyn_cast<ShapedType>(consumer->getResultTypes()[0]);
    if (!pType || !cType || pType.getShape() != cType.getShape() ||
        (int64_t)iterDomainSizes.size() != cType.getRank())
        return std::nullopt;
    if (!consumer.getIndexingMapMatchingResult(consumer->getResult(0)).isIdentity())
        return std::nullopt;
    return dim;
}

// The 1D depthwise lowering computes whole blocks of channels (getDepthwise1DChannelBlock), and a
// partial block costs as much as a whole one: tile the channels of a conv that it takes, `tiOp`
// or a producer fused into its tiles, in whole blocks.
static void applyDepthwise1DChannelTiles(
    TilingInfo &tilingInfo, TilingInterface tiOp, ArrayRef<int64_t> iterDomainSizes,
    const SetVector<Operation *> &producerOps
) {
    SmallVector<Operation *> convs(producerOps.begin(), producerOps.end());
    convs.push_back(tiOp);
    for (Operation *conv : convs) {
        int64_t block = getDepthwise1DChannelBlock(conv);
        if (!block)
            continue;
        // The channel dim of the [N, C, H, W] or [N, H, W, C] conv output
        int64_t channelDim = isa<linalg::DepthwiseConv2DNhwcHwcOp>(conv) ? 3 : 1;
        SmallVector<std::optional<int64_t>> domains = getConvOutputDomains(tiOp, conv, producerOps);
        if (domains.size() != 4 || !domains[channelDim])
            continue;
        int64_t domain = *domains[channelDim];
        int64_t domainSize = iterDomainSizes[domain];
        tilingInfo.minSize[domain] =
            std::max(tilingInfo.minSize[domain], std::min(block, domainSize));
        auto wholeBlocks = [=](int64_t size) {
            return size > block && size < domainSize ? size - size % block : size;
        };
        tilingInfo.adjustSize[domain] =
            composeSizeAdjustments(wholeBlocks, tilingInfo.adjustSize[domain]);
    }
}

// Make the tile on the slicing domain a multiple of the chunk. This runs on the
// consumer only, not in getTilingInfo, so the producer fusion checks do not
// change.
static void applySliceAlignedTiles(
    TilingInfo &tilingInfo, TilingInterface tiOp, ArrayRef<int64_t> iterDomainSizes,
    int64_t sliceCount
) {
    if (clDisableSlicing || sliceCount < 2)
        return;
    Operation *principalOp = tiOp;
    if (isMarkedFuseGroup(tiOp))
        if (Operation *found = getFuseGroupPrincipalOpBackward(tiOp))
            principalOp = found;

    std::optional<int64_t> dim = getSlicedDomain(principalOp, tiOp, iterDomainSizes, sliceCount);
    if (!dim || !tilingInfo.tilingOrder.contains(*dim))
        return;
    int64_t domainSize = iterDomainSizes[*dim];
    // Approximates the per-tile grouping using the untiled principal conv (full HxW and OC):
    // adjustSize runs per dimension before the final spatial tile is known and must stay
    // monotonic for searchTileSizeForDim, while LinalgSlicing and ConvPoolKernelLayout recompute
    // the grouping on each resulting tile.
    int64_t grouping = getConvChannelGrouping(principalOp, sliceCount);
    tilingInfo.unalignedAdjustSize = {*dim, tilingInfo.adjustSize[*dim]};
    tilingInfo.adjustSize[*dim] = composeSizeAdjustments(
        [=](int64_t size) {
            return makeSliceAlignedTileSize(sliceCount, domainSize, size, grouping);
        },
        tilingInfo.adjustSize[*dim]
    );
    LLVM_DEBUG(llvm::dbgs() << "  slice-aligned tiles on domain " << *dim << "\n");
}

bool shouldFuseMultiUsersOp(Operation *op) {
    if (std::distance(op->getUsers().begin(), op->getUsers().end()) <= 2)
        return true;

    if (llvm::all_of(op->getOperands(), [](Value operand) {
            return llvm::isa_and_nonnull<
                arith::ConstantOp, arith::ConstantIndexOp, arith::ConstantIntOp,
                arith::ConstantFloatOp>(operand.getDefiningOp());
        }))
        return true;

    return false;
}

// ConvertNhwc is a singleton NHWC/NCHW transpose group. It may fuse with the
// adjacent compute group in either direction so the layout convert is sliced
// with the conv/pool. A second compute group (e.g. a depthwise pulled into a
// following 1x1's NHWC transpose) stays a fusion boundary.
//
// Two 1x1 conv groups are an exception: if they stay separate, T&F materializes
// a full Cin x H x W dest in LRAM and the consumer cannot shrink it. One tile
// loop streams the intermediate. 1x1+depthwise stays a boundary.
static bool isPointwiseNchwConv(Operation *op) {
    if (!op)
        return false;
    Operation *principal = op;
    if (isMarkedFuseGroup(op)) {
        if (Operation *p = getFuseGroupPrincipalOpBackward(op))
            principal = p;
    }
    if (!isNchwFchwConv(principal))
        return false;
    auto filterTy =
        dyn_cast<RankedTensorType>(cast<linalg::LinalgOp>(principal).getDpsInputs()[1].getType());
    return filterTy && filterTy.getRank() == 4 && filterTy.getDimSize(2) == 1 &&
           filterTy.getDimSize(3) == 1;
}

// Walk transpose and elementwise (rescale/clamp) to the producing 1x1. YOLO
// stacks 1x1 groups with ConvertNhwc and QDQ between them; C-slicing the
// consumer does not shrink that live Cin x H x W dest. Ops in the consumer's
// own fuse group are layout/epilogue, not a producer 1x1.
static Operation *peelToPointwiseNchwConv(Operation *op, Operation *consumerOp) {
    DenseSet<Operation *> seen;
    while (op && seen.insert(op).second) {
        bool inConsumerGroup = consumerOp && checkShareFuseGroup(op, consumerOp);
        if (!inConsumerGroup && isPointwiseNchwConv(op))
            return op;
        if (auto transposeOp = dyn_cast<linalg::TransposeOp>(op)) {
            op = transposeOp.getDpsInputs()[0].getDefiningOp();
            continue;
        }
        if (auto castOp = dyn_cast<tensor::CastOp>(op)) {
            op = castOp.getSource().getDefiningOp();
            continue;
        }
        auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
        if (!linalgOp)
            break;
        if (!inConsumerGroup && !linalg::isElementwise(linalgOp))
            break;
        // A residual add (or swish mul) joins two full-size live inputs.
        // Crossing it pulls the previous block into this loop and recomputes it
        // per tile (MobileNetV2, EfficientNet on sr200). A broadcast operand
        // such as a squeeze-excite scale does not count. Compare shapes, since
        // an input can have a wider element type than the result (a rescale).
        SmallVector<Value> liveInputs;
        for (Value in : linalgOp.getDpsInputs())
            if (!isConstantLikeProducer(in))
                liveInputs.push_back(in);
        ArrayRef<int64_t> outShape = cast<ShapedType>(linalgOp->getResult(0).getType()).getShape();
        auto isFullSize = [&](Value in) {
            auto type = dyn_cast<ShapedType>(in.getType());
            return type && type.getShape() == outShape;
        };
        if (llvm::count_if(liveInputs, isFullSize) > 1)
            break;
        // Follow the full-size input: a broadcast operand can be listed first
        // (a squeeze-excite mul(scale, x)).
        auto fullSize = llvm::find_if(liveInputs, isFullSize);
        Value next = fullSize != liveInputs.end() ? *fullSize
                     : liveInputs.empty()         ? Value()
                                                  : liveInputs.front();
        op = next ? next.getDefiningOp() : nullptr;
    }
    return nullptr;
}

// C-slicing a 1x1 dest does not shrink a live Cin x H x W producer. A concat
// dest stays at full rank-4 size, so skip FitsUnchanged when the 1x1 reads
// one larger than LRAM/3. MaxProducers can then stream the producer in one
// spatial loop. Elementwise producers are left alone: spatially tiling their
// 1x1 only adds tiles (EfficientNet squeeze-excite on sr200).
static bool pointwiseChainNeedsSpatialTile(Operation *op) {
    if (!isPointwiseNchwConv(op))
        return false;
    Operation *principal = op;
    if (isMarkedFuseGroup(op)) {
        if (Operation *p = getFuseGroupPrincipalOpBackward(op))
            principal = p;
    }
    auto linalgOp = dyn_cast<linalg::LinalgOp>(principal);
    if (!linalgOp)
        return false;
    // Live on-device inputs above LRAM / kLramLiveInputDenom cannot coexist
    // with the C-sliced dests around them.
    constexpr int64_t kLramLiveInputDenom = 3;
    const int64_t threshold = TorqHw::get().getLramSize() / kLramLiveInputDenom;
    for (Value in : linalgOp.getDpsInputs()) {
        if (!isa_and_present<tensor::InsertSliceOp, tensor::ConcatOp>(in.getDefiningOp()))
            continue;
        auto ty = dyn_cast<RankedTensorType>(in.getType());
        if (!ty || !ty.hasStaticShape())
            continue;
        int64_t bits = ty.getElementTypeBitWidth();
        if (bits != 0 && ty.getNumElements() * bits / 8 > threshold)
            return true;
    }
    return false;
}

// A fused producer is recomputed on every iteration of an enclosing tiled loop
// whose induction variable its result slice does not depend on: the identical
// producer tile is materialized again and again. E.g. fusing the gelu chain
// that feeds a matmul's LHS into the matmul recomputes the whole chain for
// every N tile (the LHS slice does not index N), turning a single pass over
// the activations into numColTiles passes. Detected by checking, for every
// enclosing multi-trip scf.for, whether any operand of the candidate slice
// (offsets/sizes) varies with that loop.
static bool isRecomputedInEnclosingLoop(tensor::ExtractSliceOp sliceOp, Operation *producerOp) {
    for (auto loop = sliceOp->getParentOfType<scf::ForOp>(); loop;
         loop = loop->getParentOfType<scf::ForOp>()) {
        // The producer already runs on every iteration of a loop that contains it; fusing it
        // into an inner tile does not add recomputation relative to that loop.
        if (loop->isAncestor(producerOp))
            continue;

        // A single-iteration loop does not recompute anything.
        std::optional<int64_t> lb = getConstantIntValue(loop.getLowerBound());
        std::optional<int64_t> ub = getConstantIntValue(loop.getUpperBound());
        std::optional<int64_t> step = getConstantIntValue(loop.getStep());
        if (lb && ub && step && *ub - *lb <= *step)
            continue;

        DenseSet<Value> visited;
        bool dependsOnLoop = llvm::any_of(sliceOp->getOperands(), [&](Value operand) {
            return operand != sliceOp.getSource() && variesWithLoop(operand, loop, visited);
        });
        if (!dependsOnLoop)
            return true;
    }
    return false;
}

// True when `producerOp` must not be fused into the tile `candidateSliceOp` reads, because an
// enclosing tiled loop would recompute it on every iteration. Leaving it unfused costs one DRAM
// round trip of its result; fusing it costs (tripCount - 1) redundant evaluations of the
// producer (and re-reads of ITS inputs). Fills are exempt: recomputing a fill is free, and it
// is the canonical destination producer.
//
// Only meaningful for the tiling actually applied: the loops must be those of the domains the
// tile really cuts. The producer-discovery probe (MaxSizeAllDoms) cuts every parallel domain
// to its smallest tile, so there every producer that does not index some domain would look
// recomputed, e.g. a matmul LHS producer when only the rows are tiled in the end.
static bool wouldRecomputeProducer(Operation *producerOp, tensor::ExtractSliceOp candidateSliceOp) {
    return !clDisableAvoidProducerRecompute && !isa<linalg::FillOp>(producerOp) &&
           isRecomputedInEnclosingLoop(candidateSliceOp, producerOp);
}

// The value of the slice size `extent` when the induction variable of `loop` is `iv` and the
// other loops are at their first iteration (`loop` and `iv` may be empty).
static std::optional<int64_t>
evaluateSliceSize(OpFoldResult extent, scf::ForOp loop, std::optional<int64_t> iv) {
    if (std::optional<int64_t> constant = getConstantIntValue(extent))
        return constant;
    llvm::DenseMap<Value, Attribute> values;
    if (loop && iv)
        values[loop.getInductionVar()] = IntegerAttr::get(IndexType::get(loop.getContext()), *iv);
    FailureOr<Attribute> result = computeValueAtFirstIteration(cast<Value>(extent), values);
    if (failed(result))
        return std::nullopt;
    if (auto integer = dyn_cast<IntegerAttr>(*result))
        return integer.getInt();
    return std::nullopt;
}

// Count the result elements computed across the new loop nest, including halo overlap and
// clipped edge tiles. Keep the estimate cheap: each slice dimension must depend on at most
// one loop, and each loop must affect exactly one dimension. Then the total work is the
// product of per-dimension sums, not a traversal of the Cartesian product of the tiles.
static std::optional<double>
estimateFusedResultElements(tensor::ExtractSliceOp slice, Operation *producer) {
    struct TileLoop {
        scf::ForOp op;
        int64_t lower;
        int64_t upper;
        int64_t step;
        bool accountedFor = false;
    };
    SmallVector<TileLoop> loops;
    for (auto loop = slice->getParentOfType<scf::ForOp>(); loop;
         loop = loop->getParentOfType<scf::ForOp>()) {
        if (loop->isAncestor(producer))
            break;
        auto lower = getConstantIntValue(loop.getLowerBound());
        auto upper = getConstantIntValue(loop.getUpperBound());
        auto step = getConstantIntValue(loop.getStep());
        if (!lower || !upper || !step || *lower < 0 || *upper <= *lower || *step <= 0)
            return std::nullopt;
        if (*upper - *lower > *step)
            loops.push_back({loop, *lower, *upper, *step});
    }

    double elements = 1;
    unsigned samplesLeft = 256;
    auto offsets = slice.getMixedOffsets();
    auto sizes = slice.getMixedSizes();
    for (auto [offset, size] : llvm::zip_equal(offsets, sizes)) {
        TileLoop *dimensionLoop = nullptr;
        for (TileLoop &loop : loops) {
            auto dependsOnLoop = [&](OpFoldResult expr) {
                DenseSet<Value> visited;
                Value value = expr.dyn_cast<Value>();
                return value && variesWithLoop(value, loop.op, visited);
            };
            if (!dependsOnLoop(offset) && !dependsOnLoop(size))
                continue;
            if (dimensionLoop || loop.accountedFor)
                return std::nullopt;
            dimensionLoop = &loop;
        }

        if (!dimensionLoop) {
            auto extent = evaluateSliceSize(size, scf::ForOp(), std::nullopt);
            if (!extent || *extent <= 0)
                return std::nullopt;
            elements *= static_cast<double>(*extent);
            continue;
        }

        dimensionLoop->accountedFor = true;
        double extentSum = 0;
        for (int64_t iv = dimensionLoop->lower;; iv += dimensionLoop->step) {
            if (samplesLeft == 0)
                return std::nullopt;
            --samplesLeft;
            auto extent = evaluateSliceSize(size, dimensionLoop->op, iv);
            if (!extent || *extent <= 0)
                return std::nullopt;
            extentSum += static_cast<double>(*extent);
            if (dimensionLoop->upper - iv <= dimensionLoop->step)
                break;
        }
        elements *= extentSum;
    }
    if (llvm::any_of(loops, [](const TileLoop &loop) { return !loop.accountedFor; }))
        return std::nullopt;
    return elements;
}

static std::optional<RecomputeCost>
estimateRecomputeCost(OpResult producerResult, tensor::ExtractSliceOp slice, int64_t sliceCount) {
    Operation *producer = producerResult.getOwner();
    Operation *principal = producer;
    if (isMarkedFuseGroup(producer))
        principal = getFuseGroupPrincipalOpBackward(producer);
    if (!isa_and_present<linalg::Conv2DNchwFchwOp, linalg::Conv2DNchwFchwQOp>(principal) ||
        principal->getNumResults() != 1)
        return std::nullopt;

    auto conv = cast<linalg::LinalgOp>(principal);
    auto input = dyn_cast<RankedTensorType>(conv.getDpsInputs().front().getType());
    auto weight = dyn_cast<RankedTensorType>(conv.getDpsInputs()[1].getType());
    auto result = dyn_cast<RankedTensorType>(producerResult.getType());
    auto convResult = dyn_cast<RankedTensorType>(principal->getResult(0).getType());
    if (!input || !input.getElementType().isInteger(8) || !weight ||
        !weight.getElementType().isInteger(8) || !result || !result.hasStaticShape() ||
        !isa<IntegerType>(result.getElementType()) || !convResult || !convResult.hasStaticShape() ||
        result.getNumElements() <= 0 || result.getNumElements() != convResult.getNumElements())
        return std::nullopt;

    double macsPerElement = 1;
    auto ranges = conv.getStaticLoopRanges();
    for (auto [extent, iterator] : llvm::zip_equal(ranges, conv.getIteratorTypesArray())) {
        if (extent <= 0)
            return std::nullopt;
        if (iterator == utils::IteratorType::reduction)
            macsPerElement *= static_cast<double>(extent);
    }

    auto fusedElements = estimateFusedResultElements(slice, producer);
    double dmaRate = TorqHw::get().getDmaThroughputBytesPerCycle();
    if (!fusedElements || !(dmaRate > 0))
        return std::nullopt;
    double elements = static_cast<double>(result.getNumElements());
    // Use peak compute throughput and charge a full write + reload. These favor retaining
    // fusion when a decision is close. This model does not include weight reloads or DMA overlap.
    constexpr double int8MacsPerSliceCycle = 256;
    double macRate = int8MacsPerSliceCycle * sliceCount;
    if (!(macRate > 0))
        return std::nullopt;
    double recomputeCycles = std::max(0.0, *fusedElements - elements) * macsPerElement / macRate;
    double dmaCycles = 2 * elements * result.getElementTypeBitWidth() / (8 * dmaRate);
    return RecomputeCost{principal, *fusedElements / elements, recomputeCycles, dmaCycles};
}

static bool
costsMoreToRecompute(OpResult producerResult, tensor::ExtractSliceOp slice, int64_t sliceCount) {
    std::optional<RecomputeCost> cost = estimateRecomputeCost(producerResult, slice, sliceCount);
    if (!cost)
        return false;
    bool reject = cost->recomputeCycles > cost->xramCycles;
    LLVM_DEBUG(
        llvm::dbgs() << "  cost-aware producer fusion: " << cost->principal->getName()
                     << ", work factor " << cost->workFactor << ", recompute "
                     << cost->recomputeCycles << " cycles vs XRAM " << cost->xramCycles
                     << " cycles: " << (reject ? "reject" : "keep") << "\n"
    );
    return reject;
}

// an SCFTileAndFuseOptions::ControlFnTy for the max-size fuse mode.
std::optional<scf::SCFTileAndFuseOptions::ControlFnResult> TileAndFusePass::fuseControlMaxSize(
    IRRewriter &rewriter, bool allDomains, const DenseSet<TilingInterface> &toTileOps,
    mlir::tensor::ExtractSliceOp candidateSliceOp, OpResult producerOpResult,
    bool isDestinationOperand
) {
    Operation *producerOp = producerOpResult.getOwner();

    // Refuse to fuse across executor boundaries (NSS vs Host etc).
    Operation *consumerOp = *candidateSliceOp->getUsers().begin();
    if (!canFuse(consumerOp, producerOp))
        return std::nullopt;

    if (readsWholeSourceEveryTile(candidateSliceOp))
        return std::nullopt;

    auto doNotFuse = [&]() {
        assert(
            !isMarkedFuseGroup(producerOp) ||
            isFuseGroupOutput(producerOp) && "Unable to fuse a pattern fuse group member"
        );
        return std::nullopt;
    };

    const scf::SCFTileAndFuseOptions::ControlFnResult fuseAndDoNotYieldProducer{false};

    auto producerTi = dyn_cast<TilingInterface>(producerOp);
    if (!producerTi)
        return doNotFuse();

    // FIXME: should we not fuse destination operands?
    // if (isDestinationOperand) {
    //     return doNotFuse;
    // }

    std::optional<int64_t> distance;
    if (auto distanceAttr = producerOp->getAttrOfType<mlir::IntegerAttr>(TORQ_TNF_DISTANCE))
        distance = distanceAttr.getSInt();

    // Must come before the operand-slice computation below: slicing fails for some producers
    // (e.g. a reduction), and doNotFuse() on a group member the driver cannot skip loops forever.
    if (isMarkedFuseGroup(producerOp) && !isFuseGroupOutput(producerOp)) {
        setSourcesDistance(producerOp, distance);
        return fuseAndDoNotYieldProducer;
    }

    // Never fuse a producer that an enclosing tiled loop would recompute on every iteration.
    // Not in the producer-discovery probe (allDomains), whose loops are not the real tiling:
    // see wouldRecomputeProducer.
    if (!allDomains && wouldRecomputeProducer(producerOp, candidateSliceOp)) {
        LLVM_DEBUG(
            llvm::dbgs() << "  not fusing (would be recomputed in an enclosing tiled loop): "
                         << producerOp->getName() << "\n"
        );
        return doNotFuse();
    }

    // Get the producer's operand tiles
    SmallVector<OpFoldResult> mappedOffsets, mappedSizes;
    if (failed(producerTi.getIterationDomainTileFromResultTile(
            rewriter, producerOpResult.getResultNumber(), candidateSliceOp.getMixedOffsets(),
            candidateSliceOp.getMixedSizes(), mappedOffsets, mappedSizes
        ))) {
        producerOp->emitWarning(
            "tile-and-fuse: failed to compute producer's operand slices, skipping producer."
        );
        // LLVM_DEBUG(assert(false));
        return doNotFuse();
    }

    auto [iterOffsets, iterSizes, iterStrides] =
        getOffsetsSizesAndStrides(producerTi.getIterationDomain(rewriter));

    assert(
        mappedSizes.size() == iterSizes.size() && "expected mapped and iter sizes to be the same"
    );

    TilingInfo tilingInfo = getTilingInfo(producerTi, this->sliceCount);

    // FitsUnchanged 1x1 producers stay out of toTileOps, but C-slicing a
    // following 1x1 does not shrink that dest. Fuse them into one spatial loop.
    if (!toTileOps.contains(producerTi) && !isa<linalg::FillOp>(producerOp) &&
        !(isPointwiseNchwConv(consumerOp) && peelToPointwiseNchwConv(producerOp, consumerOp))) {
        return doNotFuse();
    }

    if (!shouldFuseMultiUsersOp(producerOp)) {
        return doNotFuse();
    }

    if (distance && *distance <= 0)
        return doNotFuse();

    if (!allDomains) {
        for (size_t index = 0; index < iterSizes.size(); ++index) {
            if (mappedSizes[index] != iterSizes[index]) {
                // Don't fuse if we are tiling a domain the producer can not be tiled over
                if (!tilingInfo.tilingOrder.contains(index))
                    return doNotFuse();

                // If the required size needs adjusting, we can't fuse this producer
                llvm::FailureOr<int64_t> maybeSize =
                    computeSizeAtFirstIteration(mappedSizes[index]);
                if (failed(maybeSize)) {
                    LLVM_DEBUG(assert(false));
                    return doNotFuse();
                }
                if (tilingInfo.adjustSize[index](*maybeSize) != *maybeSize)
                    return doNotFuse();
            }
        }
    }

    OwningOpRef<ModuleOp> moduleOp =
        extractOpsForMemoryCheck("fuse_control_max_size_output", producerTi, tilingInfo);
    if (failed(tileModuleForMemoryCheck(*moduleOp, tilingInfo, iterSizes.size())))
        assert(false && "failed to compute producer's tiled memory size");

    llvm::FailureOr<bool> producerFits =
        checkTileFitsInMemory(*moduleOp, tilingInfo, mappedOffsets, mappedSizes);
    if (failed(producerFits)) {
        producerOp->emitWarning("tile-and-fuse: failed to check if tiled "
                                "producer overflows, skipping producer.");
        LLVM_DEBUG(assert(false));
        return doNotFuse();
    }
    if (!*producerFits)
        return doNotFuse();

    if (!clDisableCostAwareFusion && !allDomains && !isDestinationOperand &&
        costsMoreToRecompute(producerOpResult, candidateSliceOp, this->sliceCount))
        return doNotFuse();

    // Fuse iff producer fits in the tile
    return fuseAndDoNotYieldProducer;
}

// The iterations of a loop with constant bounds, or nullopt.
static std::optional<int64_t> loopTrips(OpFoldResult lb, OpFoldResult ub, OpFoldResult step) {
    auto l = getConstantIntValue(lb), u = getConstantIntValue(ub), s = getConstantIntValue(step);
    if (!l || !u || !s || *s <= 0)
        return std::nullopt;
    return (*u - *l + *s - 1) / *s;
}

// The iterations of the loops around `op`, up to and including `outer`.
static std::optional<double> tripsAround(Operation *op, Operation *outer) {
    double trips = 1;
    for (Operation *parent = op->getParentOp(); parent; parent = parent->getParentOp()) {
        if (auto forOp = dyn_cast<scf::ForOp>(parent)) {
            auto n = loopTrips(forOp.getLowerBound(), forOp.getUpperBound(), forOp.getStep());
            if (!n)
                return std::nullopt;
            trips *= static_cast<double>(*n);
        }
        else if (auto forall = dyn_cast<scf::ForallOp>(parent)) {
            for (auto [lb, ub, step] : llvm::zip_equal(
                     forall.getMixedLowerBound(), forall.getMixedUpperBound(), forall.getMixedStep()
                 )) {
                auto n = loopTrips(lb, ub, step);
                if (!n)
                    return std::nullopt;
                trips *= static_cast<double>(*n);
            }
        }
        if (parent == outer)
            break;
    }
    return trips;
}

static double typeBytes(RankedTensorType type) {
    return static_cast<double>(type.getNumElements()) * type.getElementTypeBitWidth() / 8;
}

// The MACs of a whole conv or matmul (any linalg op with reductions but a pool).
static double opMacs(Operation *op) {
    auto linalgOp = dyn_cast<linalg::LinalgOp>(op);
    if (!linalgOp || linalgOp.getNumReductionLoops() == 0 ||
        isa<linalg::PoolingNchwMaxOp, linalg::PoolingNhwcMaxOp, linalg::PoolingNchwSumOp,
            linalg::PoolingNhwcSumOp>(op))
        return 0;
    double macs = 1;
    for (int64_t extent : linalgOp.getStaticLoopRanges()) {
        if (ShapedType::isDynamic(extent) || extent <= 0)
            return 0;
        macs *= static_cast<double>(extent);
    }
    return macs;
}

// True for the result of a broadcast (e.g. a bias spread over the whole output): a linalg op
// without reductions whose inputs are much smaller than its result.
static bool isBroadcastResult(Value value) {
    auto linalgOp = value.getDefiningOp<linalg::LinalgOp>();
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!linalgOp || linalgOp.getNumReductionLoops() != 0 || !type || !type.hasStaticShape())
        return false;
    int64_t inputElements = 0;
    for (Value input : linalgOp.getDpsInputs()) {
        auto inputType = dyn_cast<RankedTensorType>(input.getType());
        if (inputType && inputType.hasStaticShape())
            inputElements += inputType.getNumElements();
    }
    return isa<linalg::BroadcastOp>(linalgOp.getOperation()) ||
           inputElements * 4 <= type.getNumElements();
}

// The cycles of the ops of `producerOps` outside `covered`, each run on its own: its compute, and
// a write and a read of its result (once per fuse group).
static double producersAloneCycles(
    const SetVector<Operation *> &producerOps, const llvm::SmallPtrSetImpl<Operation *> &covered,
    double dmaRate, double macRate
) {
    double cycles = 0;
    for (Operation *op : producerOps) {
        if (covered.contains(op))
            continue;
        cycles += opMacs(op) / macRate;
        if (isMarkedFuseGroup(op) && !isFuseGroupOutput(op))
            continue;
        for (Value result : op->getResults()) {
            auto type = dyn_cast<RankedTensorType>(result.getType());
            if (type && type.hasStaticShape())
                cycles += 2 * typeBytes(type) / dmaRate;
        }
    }
    return cycles;
}

// The fewest bytes any tiling of `root` and `fused` can read: each tensor they use from outside,
// once. Inits, empties and broadcasts are not read, as in measureNestReadBytes.
static double minReadBytes(Operation *root, const llvm::SmallPtrSetImpl<Operation *> &fused) {
    llvm::DenseSet<Value> seen;
    double bytes = 0;
    SmallVector<Operation *> ops(fused.begin(), fused.end());
    ops.push_back(root);
    for (Operation *op : ops) {
        auto dps = dyn_cast<DestinationStyleOpInterface>(op);
        for (Value operand : op->getOperands()) {
            auto type = dyn_cast<RankedTensorType>(operand.getType());
            Operation *def = operand.getDefiningOp();
            if (!type || !type.hasStaticShape() || (def && (def == root || fused.contains(def))) ||
                (dps && llvm::is_contained(dps.getDpsInits(), operand)) ||
                isa_and_present<tensor::EmptyOp>(def) || isBroadcastResult(operand) ||
                !seen.insert(operand).second)
                continue;
            bytes += typeBytes(type);
        }
    }
    return bytes;
}

// True when `value` is defined outside the loop nest `outer`.
static bool isOutsideNest(Value value, Operation *outer) {
    Operation *owner = value.getDefiningOp();
    if (!owner)
        owner = cast<BlockArgument>(value).getOwner()->getParentOp();
    return !outer->isAncestor(owner);
}

// True when `a` and `b` take the same tile of the same tensor in the same block.
static bool isSameSlice(tensor::ExtractSliceOp a, tensor::ExtractSliceOp b) {
    return a.getSource() == b.getSource() && a->getBlock() == b->getBlock() &&
           llvm::equal(a.getMixedOffsets(), b.getMixedOffsets()) &&
           llvm::equal(a.getMixedSizes(), b.getMixedSizes()) &&
           llvm::equal(a.getMixedStrides(), b.getMixedStrides());
}

// The bytes `slice`, in the loop nest `outer`, loads from outside the nest at each iteration, at
// the sizes of the first one. Nothing when its source is inside the nest, empty or a broadcast,
// when it only gives an op its output buffer, or when a slice of `counted` already loads the same
// tile (several ops of a group take it). Nullopt when a size is unknown.
static std::optional<double> sliceReadBytes(
    tensor::ExtractSliceOp slice, Operation *outer, SmallVectorImpl<tensor::ExtractSliceOp> &counted
) {
    bool onlyInit = llvm::all_of(slice->getUses(), [](OpOperand &use) {
        auto dps = dyn_cast<DestinationStyleOpInterface>(use.getOwner());
        return dps && dps.isDpsInit(&use);
    });
    if (!isOutsideNest(slice.getSource(), outer) || onlyInit ||
        slice.getSource().getDefiningOp<tensor::EmptyOp>() ||
        isBroadcastResult(slice.getSource()) ||
        llvm::any_of(counted, [&](auto other) { return isSameSlice(slice, other); }))
        return 0.0;
    counted.push_back(slice);
    double elements = 1;
    for (OpFoldResult size : slice.getMixedSizes()) {
        FailureOr<int64_t> extent = computeSizeAtFirstIteration(size);
        if (failed(extent) || *extent <= 0)
            return std::nullopt;
        elements *= static_cast<double>(*extent);
    }
    return elements * slice.getSourceType().getElementTypeBitWidth() / 8;
}

// The bytes `op`, in the loop nest `outer`, reads whole from outside the nest (e.g. weights).
static double wholeReadBytes(Operation *op, Operation *outer) {
    auto dps = dyn_cast<DestinationStyleOpInterface>(op);
    double bytes = 0;
    for (Value operand : op->getOperands()) {
        auto type = dyn_cast<RankedTensorType>(operand.getType());
        bool init = dps && llvm::is_contained(dps.getDpsInits(), operand);
        if (type && type.hasStaticShape() && isOutsideNest(operand, outer) && !init &&
            !operand.getDefiningOp<tensor::EmptyOp>() && !isBroadcastResult(operand))
            bytes += typeBytes(type);
    }
    return bytes;
}

// True for the ops that only build the loop nest structure: they read no data.
static bool isNestStructureOp(Operation *op) {
    return isa<
        scf::ForOp, scf::ForallOp, scf::YieldOp, scf::InParallelOp, tensor::InsertSliceOp,
        tensor::ParallelInsertSliceOp, tensor::EmptyOp, tensor::DimOp>(op);
}

// The bytes the loop nest `outer` reads from outside it: the slices of outside tensors, and the
// outside tensors that ops use whole, times the iterations of the loops around them.
static std::optional<double> measureNestReadBytes(Operation *outer) {
    double bytes = 0;
    SmallVector<tensor::ExtractSliceOp> counted;
    WalkResult walk = outer->walk([&](Operation *op) {
        if (op == outer || isNestStructureOp(op))
            return WalkResult::advance();
        auto slice = dyn_cast<tensor::ExtractSliceOp>(op);
        std::optional<double> perTrip = slice ? sliceReadBytes(slice, outer, counted)
                                              : std::optional<double>(wholeReadBytes(op, outer));
        std::optional<double> trips = tripsAround(op, outer);
        if (!perTrip || !trips)
            return WalkResult::interrupt();
        bytes += *perTrip * *trips;
        return WalkResult::advance();
    });
    if (walk.wasInterrupted())
        return std::nullopt;
    return bytes;
}

// an SCFTileAndFuseOptions::ControlFnTy for the max-producers fuse mode.
std::optional<scf::SCFTileAndFuseOptions::ControlFnResult> fuseControlMaxProducers(
    IRRewriter &rewriter, std::optional<llvm::SetVector<Operation *> *> producerOps,
    mlir::tensor::ExtractSliceOp candidateSliceOp, OpResult producerOpResult,
    bool isDestinationOperand, int64_t sliceCount, ConvFusionDecisions *convDecisions
) {
    Operation *producerOp = producerOpResult.getOwner();

    // Refuse to fuse across executor boundaries (NSS vs Host etc).
    Operation *consumerOp = *candidateSliceOp->getUsers().begin();
    if (!canFuse(consumerOp, producerOp))
        return std::nullopt;

    if (readsWholeSourceEveryTile(candidateSliceOp))
        return std::nullopt;

    auto doNotFuse = [&]() {
        assert(
            !isMarkedFuseGroup(producerOp) ||
            isFuseGroupOutput(producerOp) && "Unable to fuse a pattern fuse group member"
        );
        return std::nullopt;
    };

    const scf::SCFTileAndFuseOptions::ControlFnResult fuseAndDoNotYieldProducer{false};

    auto producerTi = dyn_cast<TilingInterface>(producerOp);
    if (!producerTi)
        return doNotFuse();

    if (producerOps && !(*producerOps)->contains(producerOp))
        return doNotFuse();

    // FIXME: should we not fuse destination operands?
    // if (isDestinationOperand) {
    //     return doNotFuse;
    // }

    std::optional<int64_t> distance;
    if (auto distanceAttr = producerOp->getAttrOfType<mlir::IntegerAttr>(TORQ_TNF_DISTANCE))
        distance = distanceAttr.getSInt();

    // Before the operand-slice computation below, as in fuseControlMaxSize.
    if (isMarkedFuseGroup(producerOp) && !isFuseGroupOutput(producerOp)) {
        setSourcesDistance(producerOp, distance);
        return fuseAndDoNotYieldProducer;
    }

    // Never fuse a producer that an enclosing tiled loop would recompute on every iteration.
    // The discovery probe keeps such producers in `producerOps`; this is the real tiling, whose
    // loops are the domains actually cut, so the check is decided here (see
    // wouldRecomputeProducer).
    if (wouldRecomputeProducer(producerOp, candidateSliceOp)) {
        LLVM_DEBUG(
            llvm::dbgs() << "  not fusing (would be recomputed in an enclosing tiled loop): "
                         << producerOp->getName() << "\n"
        );
        return doNotFuse();
    }

    SmallVector<OpFoldResult> mappedOffsets, mappedSizes;
    if (failed(producerTi.getIterationDomainTileFromResultTile(
            rewriter, producerOpResult.getResultNumber(), candidateSliceOp.getMixedOffsets(),
            candidateSliceOp.getMixedSizes(), mappedOffsets, mappedSizes
        ))) {
        producerOp->emitWarning(
            "tile-and-fuse: failed to compute producer's operand slices, skipping producer."
        );
        // LLVM_DEBUG(assert(false));
        return doNotFuse();
    }

    auto [iterOffsets, iterSizes, iterStrides] =
        getOffsetsSizesAndStrides(producerTi.getIterationDomain(rewriter));

    assert(
        mappedSizes.size() == iterSizes.size() && "expected mapped and iter sizes to be the same"
    );

    TilingInfo tilingInfo = getTilingInfo(producerTi, sliceCount);

    for (size_t index = 0; index < iterSizes.size(); ++index) {
        if (mappedSizes[index] != iterSizes[index]) {
            // Don't fuse if we are tiling a domain the producer can not be tiled over
            if (!tilingInfo.tilingOrder.contains(index))
                return doNotFuse();

            // If the required size needs adjusting, we can't fuse this producer
            llvm::FailureOr<int64_t> maybeSize = computeSizeAtFirstIteration(mappedSizes[index]);
            if (failed(maybeSize)) {
                LLVM_DEBUG(assert(false));
                return doNotFuse();
            }
            if (tilingInfo.adjustSize[index](*maybeSize) != *maybeSize)
                return doNotFuse();
        }
    }

    if (distance && *distance <= 0)
        return doNotFuse();
    if (convDecisions) {
        if (convDecisions->rejected.contains(producerOp))
            return doNotFuse();
        if (convDecisions->recompute && !isDestinationOperand) {
            if (auto cost = estimateRecomputeCost(producerOpResult, candidateSliceOp, sliceCount))
                (*convDecisions->recompute)[producerOp] = *cost;
        }
    }
    else if (!clDisableCostAwareFusion && !isDestinationOperand &&
             costsMoreToRecompute(producerOpResult, candidateSliceOp, sliceCount))
        return doNotFuse();
    setSourcesDistance(producerOp, distance);

    // Producer can be fused
    return fuseAndDoNotYieldProducer;
}

FailureOr<scf::SCFTileAndFuseResult> TileAndFusePass::tileAndFuseToSize(
    IRRewriter &rewriter, TilingInterface tilingInterfaceOp,
    llvm::ArrayRef<OpFoldResult> iterDomainSizes, SmallVector<OpFoldResult> tileSizes,
    TileAndFuseProducersFuseMode fuseMode,
    std::optional<llvm::SetVector<Operation *> *> producerOps,
    const DenseSet<TilingInterface> &toTileOps
) {
    // set domains that are not being tiled to 0
    OpFoldResult zero = getAsIndexOpFoldResult(&getContext(), 0);
    for (auto &&[iterDomainSize, tileSize] : llvm::zip_equal(iterDomainSizes, tileSizes)) {
        if (iterDomainSize == tileSize)
            tileSize = zero;
    }

    LLVM_DEBUG({
        llvm::dbgs() << "  tile sizes: ";
        llvm::interleave(*getConstantIntValues(tileSizes), llvm::dbgs(), "x");
        llvm::dbgs() << "\n";
    });

    scf::SCFTileAndFuseOptions options{};
    options.tilingOptions.setTileSizes(tileSizes);

    // Visit matmul tiles for(n)for(m) when that streams fewer bytes. Not for the
    // producer-discovery probe (MaxSizeAllDoms), whose nest is discarded.
    if (fuseMode != TileAndFuseProducersFuseMode::MaxSizeAllDoms) {
        static const llvm::SetVector<Operation *> noProducers;
        SmallVector<int64_t> interchange = chooseMatmulLoopInterchange(
            tilingInterfaceOp.getOperation(), tileSizes, producerOps ? **producerOps : noProducers
        );
        if (!interchange.empty()) {
            options.tilingOptions.setInterchange(interchange);
            LLVM_DEBUG(llvm::dbgs() << "  loop order: for(n)for(m) [reversed]\n");
        }
    }

    scf::SCFTileAndFuseOptions::ControlFnTy fusionControlFn;
    switch (fuseMode) {
    case TileAndFuseProducersFuseMode::MaxSize:
        fusionControlFn = [&](mlir::tensor::ExtractSliceOp candidateSliceOp,
                              OpResult producerOpResult, bool isDestinationOperand) {
            return fuseControlMaxSize(
                rewriter, false, toTileOps, candidateSliceOp, producerOpResult, isDestinationOperand
            );
        };
        break;

    case TileAndFuseProducersFuseMode::MaxSizeAllDoms:
        fusionControlFn = [&](mlir::tensor::ExtractSliceOp candidateSliceOp,
                              OpResult producerOpResult, bool isDestinationOperand) {
            return fuseControlMaxSize(
                rewriter, true, toTileOps, candidateSliceOp, producerOpResult, isDestinationOperand
            );
        };
        break;

    case TileAndFuseProducersFuseMode::MaxProducers:
        fusionControlFn = [&](mlir::tensor::ExtractSliceOp candidateSliceOp,
                              OpResult producerOpResult, bool isDestinationOperand) {
            return fuseControlMaxProducers(
                rewriter, producerOps, candidateSliceOp, producerOpResult, isDestinationOperand,
                this->sliceCount, probeConvFusion() ? &convDecisions_ : nullptr
            );
        };
        break;

    case TileAndFuseProducersFuseMode::OnlyPatterns:
        fusionControlFn = [&](mlir::tensor::ExtractSliceOp candidateSliceOp,
                              OpResult producerOpResult, bool isDestinationOperand
                          ) -> std::optional<scf::SCFTileAndFuseOptions::ControlFnResult> {
            bool shouldFuse = checkShareFuseGroup(tilingInterfaceOp, producerOpResult.getOwner()) &&
                              !readsWholeSourceEveryTile(candidateSliceOp);

            if (!shouldFuse) {
                return std::nullopt;
            }

            return scf::SCFTileAndFuseOptions::ControlFnResult{false};
        };
        break;
    }

    options.setFusionControlFn(fusionControlFn);
    addTileAndFuseCleanupPatterns(&getContext(), options);

    return scf::tileConsumerAndFuseProducersUsingSCF(rewriter, tilingInterfaceOp, options);
}

// Add to `producerOps` every producer of `tiOp`, transitively, that shares its
// pattern fuse group: the producers any fuse mode must fuse with `tiOp`.
static void updatePatternProducers(TilingInterface tiOp, SetVector<Operation *> &producerOps) {
    SmallVector<Operation *> worklist{tiOp.getOperation()};
    while (!worklist.empty()) {
        Operation *current = worklist.pop_back_val();
        for (Value operand : current->getOperands()) {
            Operation *producer = operand.getDefiningOp();
            if (producer && checkShareFuseGroup(tiOp, producer) && producerOps.insert(producer))
                worklist.push_back(producer);
        }
    }
}

// Collect weight-heavy convs using the candidate's execution slice count.
static SmallVector<Operation *>
collectHeavyConvs(TilingInterface tiOp, const SetVector<Operation *> &producerOps, int sliceCount) {
    auto isHeavyConv = [sliceCount](Operation *op) {
        return sliceCount == 1 ? needsChannelAlignment(op) : isWeightHeavyConv(op, sliceCount);
    };
    SmallVector<Operation *> heavyConvs;
    if (isHeavyConv(tiOp))
        heavyConvs.push_back(tiOp);
    for (Operation *producer : producerOps) {
        if (isHeavyConv(producer))
            heavyConvs.push_back(producer);
    }
    return heavyConvs;
}

// Align selected conv channel tiles for the requested slice count.
// LinalgSlicing splits a heavy conv's output channels evenly across the slices
// when a tile is a multiple of sliceCount * getConvChannelGrouping(conv, sliceCount)
// (for example 32 channels for a 16x16 conv on two slices); otherwise it peels a
// remainder that loads the weights once more. So round those channels down to
// such a multiple, even at the cost of a tile. The grouping is approximated from
// the untiled conv (full HxW and OC) because adjustSize runs before the final
// spatial tile is known and must stay monotonic for the tile-size search.
// A tile of at least one hardware tile per slice rounds to whole hardware tiles:
// with 84 channels per slice, a yolo26s conv moved 2.3x the DMA bytes of 64 per
// slice.
//
// With `sliceCount` 1 there is no slice split, so only the rounding to whole
// hardware tiles applies. A smaller tile keeps its size: rounding it down to a
// multiple of kGrouping makes the tile-size search accept a size for one tile
// count that gives one more, uneven tile. For example, 384 channels in 7 tiles
// of 55 become 52, which needs 8 tiles of 52, the last of 20, where 8 tiles of
// 48 also fit (an InceptionResNetV2 3x3 conv on SR200 ran 55% slower).
static TilingInfo getAlignedTilingInfo(
    TilingInterface tiOp, TilingInfo tilingInfo, const SetVector<Operation *> &producerOps,
    ArrayRef<Operation *> heavyConvs, int sliceCount, ArrayRef<int64_t> iterDomainConstSizes
) {
    const int64_t hwGranularity = sliceCount * kConvOutputChannelTile;
    for (Operation *conv : heavyConvs) {
        const int64_t convGrouping = getConvChannelGrouping(conv, sliceCount);
        const int64_t granularity =
            sliceCount == 1 ? kConvOutputChannelTile : sliceCount * convGrouping;
        SmallVector<std::optional<int64_t>> domains = getConvOutputDomains(tiOp, conv, producerOps);
        if (domains.size() != 4 || !domains[1])
            continue;
        int64_t domain = *domains[1];
        int64_t domainSize = iterDomainConstSizes[domain];
        auto alignToSlices = [=](int64_t size) {
            if (size >= domainSize || size < granularity)
                return size;
            return size - size % (size >= hwGranularity ? hwGranularity : granularity);
        };
        tilingInfo.adjustSize[domain] =
            composeSizeAdjustments(alignToSlices, tilingInfo.adjustSize[domain]);
    }
    return tilingInfo;
}

// MaxProducers fallback: reset `producerOps` to only what pattern-fuse-groups
// strictly require (as OnlyPatterns fuses), and rebuild `tilingInfo` for that
// set. The caller resets the tile and probes again.
void TileAndFusePass::resetTilingInfoAndProducerOps(
    TilingInterface tiOp, ArrayRef<int64_t> iterDomainConstSizes,
    SetVector<Operation *> &producerOps, TilingInfo &tilingInfo
) {
    LLVM_DEBUG(llvm::dbgs() << "  max-producers does not fit, falling back to only-patterns\n");
    producerOps.clear();
    updatePatternProducers(tiOp, producerOps);
    tilingInfo = getTilingInfo(tiOp, this->sliceCount);
    applyMatmulTilingHeuristics(tilingInfo, tiOp, iterDomainConstSizes, producerOps);
    applyDepthwise1DChannelTiles(tilingInfo, tiOp, iterDomainConstSizes, producerOps);
    applySliceAlignedTiles(tilingInfo, tiOp, iterDomainConstSizes, this->sliceCount);
}

// The producers in `producerOps` that `root` still reaches without going through one in
// `dropped`, plus `required`.
static SetVector<Operation *> producersReachableWithout(
    Operation *root, const SetVector<Operation *> &producerOps,
    const llvm::SmallPtrSetImpl<Operation *> &dropped, const SetVector<Operation *> &required
) {
    SetVector<Operation *> kept(required.begin(), required.end());
    // The root reaches its producers through its pattern group too.
    SmallVector<Operation *> worklist(required.begin(), required.end());
    worklist.push_back(root);
    while (!worklist.empty()) {
        Operation *op = worklist.pop_back_val();
        for (Value operand : op->getOperands()) {
            Operation *producer = operand.getDefiningOp();
            if (producer && producerOps.contains(producer) && !dropped.contains(producer) &&
                kept.insert(producer))
                worklist.push_back(producer);
        }
    }
    return kept;
}

// Bytes the tile loop of `linalgOp` reads with `tileSizes`: each input's slice, once per tile.
// Only to compare two tile shapes of the same op: thin channel tiles read the whole input again
// for each channel tile, one-row tiles load the weights again for each row.
static std::optional<int64_t> estimateTileLoopReadBytes(
    linalg::LinalgOp linalgOp, ArrayRef<int64_t> iterDomainSizes, ArrayRef<OpFoldResult> tileSizes
) {
    if (linalgOp.getNumLoops() != tileSizes.size())
        return std::nullopt;
    SmallVector<int64_t> lastIndex;
    int64_t tiles = 1;
    for (auto [whole, size] : llvm::zip_equal(iterDomainSizes, tileSizes)) {
        std::optional<int64_t> tile = getConstantIntValue(size);
        int64_t extent = tile && *tile > 0 ? std::min(*tile, whole) : whole;
        if (extent <= 0)
            return std::nullopt;
        lastIndex.push_back(extent - 1);
        tiles *= llvm::divideCeil(whole, extent);
    }
    int64_t bits = 0;
    for (OpOperand *input : linalgOp.getDpsInputOperands()) {
        auto type = dyn_cast<ShapedType>(input->get().getType());
        if (!type)
            continue;
        // The slice extent of each operand dimension: its index expression at the last index
        // of the tile, plus one (the expressions grow with the loop indices: h * stride + kh).
        int64_t elements = 1;
        for (int64_t last : linalgOp.getMatchingIndexingMap(input).compose(lastIndex))
            elements *= last + 1;
        bits += elements * type.getElementTypeBitWidth();
    }
    return tiles * llvm::divideCeil(bits, 8);
}

// Tile `tiOp` to `tileSizes` in max-producers mode, return the producers of `producerOps` the
// tiling does not fuse, and throw the loop nest away. Pattern fuse group members follow their
// group's output, so they are not returned; neither are `requiredProducers`.
std::optional<llvm::SmallPtrSet<Operation *, 8>> TileAndFusePass::findUnfusedProducers(
    IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainSizes,
    ArrayRef<OpFoldResult> tileSizes, SetVector<Operation *> &producerOps,
    const SetVector<Operation *> &requiredProducers, const DenseSet<TilingInterface> &toTileOps
) {
    FailureOr<scf::SCFTileAndFuseResult> tiled = tileAndFuseToSize(
        rewriter, tiOp, iterDomainSizes, SmallVector<OpFoldResult>(tileSizes),
        TileAndFuseProducersFuseMode::MaxProducers, &producerOps, toTileOps
    );
    if (failed(tiled) || tiled->loops.empty() || !tiled->loops.front()->use_empty())
        return std::nullopt;
    llvm::SmallPtrSet<Operation *, 8> unfused;
    for (Operation *producer : producerOps) {
        if (requiredProducers.contains(producer) ||
            (isMarkedFuseGroup(producer) && !isFuseGroupOutput(producer)))
            continue;
        if (!tiled->fusedProducers.contains(producer))
            unfused.insert(producer);
    }
    LLVM_DEBUG(
        llvm::dbgs() << "  tiling fuses " << tiled->fusedProducers.size() << " of "
                     << producerOps.size() << " producers\n"
    );
    rewriter.eraseOp(tiled->loops.front());
    return unfused;
}

// Whether the tile of `tiOp` is a batched matmul: under its M split both slices read one B tile.
static bool isBatchedMatmulTile(
    TilingInterface tiOp, const SetVector<Operation *> &producerOps,
    ArrayRef<int64_t> iterDomainConstSizes
) {
    return getBatchedMatmulRootDomains(
               findTiledMatmul(tiOp, producerOps), tiOp, iterDomainConstSizes
    )
        .has_value();
}

// Find a tile size that fits `tiOp` and `producerOps` in memory. Sets
// `heavyConvs` to the convs modeled with dual slicing, or clears it for
// single-slice execution.
//
// With slicing enabled on a multi-slice target, heavy convs are first tiled for
// dual-slice execution. The real pipeline tries loading their input once for
// all slices (FoldConvert's slice-buffer sharing; LinalgSlicing leaves the input
// producer outside the forall for it), and so do batched matmuls for the B tile
// both slices read under an M split. Probe with the same sharing so this fit
// matches the real pipeline's first attempt. With slicing disabled or one slice,
// fit directly with single-slice channel alignment and no shared slice buffers.
TileFit TileAndFusePass::fitSliceTile(
    TilingInterface tiOp, const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainConstSizes, SmallVector<Operation *> &heavyConvs,
    MutableArrayRef<OpFoldResult> tileOffsets, MutableArrayRef<OpFoldResult> tileSizes,
    std::optional<UncheckedDualTile> *unchecked
) {
    if (unchecked)
        unchecked->reset();
    if (clDisableSlicing || this->sliceCount == 1) {
        heavyConvs.clear();
        // Align selected convs to one hardware tile. Leave heavyConvs empty: they
        // do not need shared slice buffers or the dual-versus-single-slice probe.
        auto alignedConvs = collectHeavyConvs(tiOp, producerOps, 1);
        return fitTileToMemory(
            tiOp, producerOps,
            getAlignedTilingInfo(
                tiOp, tilingInfo, producerOps, alignedConvs, 1, iterDomainConstSizes
            ),
            iterDomainConstSizes, tileOffsets, tileSizes
        );
    }
    heavyConvs = collectHeavyConvs(tiOp, producerOps, this->sliceCount);
    probeWithSharedSliceBuffers_ =
        !heavyConvs.empty() || isBatchedMatmulTile(tiOp, producerOps, iterDomainConstSizes);
    llvm::scope_exit stopSharingSliceBuffers([&] { probeWithSharedSliceBuffers_ = false; });
    TilingInfo dualTilingInfo = getAlignedTilingInfo(
        tiOp, tilingInfo, producerOps, heavyConvs, this->sliceCount, iterDomainConstSizes
    );

    // probeSingleSliceTile also fits the heavy convs on one slice and keeps one of the two
    // tiles: given `unchecked`, leave the full-position check of the dual-slice tile to it. The
    // matmul tile budget (finishTileFit) reads the checked tile, so it is checked here.
    if (!unchecked || !clDeferTilePositionCheck || !clValidateTilePositions || heavyConvs.empty() ||
        getsMatmulTileBudget(tiOp))
        return fitTileToMemory(
            tiOp, producerOps, dualTilingInfo, iterDomainConstSizes, tileOffsets, tileSizes
        );
    UncheckedDualTile dual{
        producerOps,
        dualTilingInfo,
        llvm::to_vector(iterDomainConstSizes),
        llvm::to_vector(tileOffsets),
        llvm::to_vector(tileSizes),
        llvm::filter_to_vector(
            heavyConvs, [](Operation *conv) { return conv->hasAttr(kSingleSliceAttr); }
        )
    };
    TileFit fit =
        searchTile(tiOp, producerOps, dualTilingInfo, iterDomainConstSizes, tileOffsets, tileSizes);
    // checkTilePositions checks only a shrunk tile
    if (fit == TileFit::FitsShrunk)
        *unchecked = std::move(dual);
    return fit;
}

// A loop that tiles only the output channels of the heavy convs loads each
// weight once, however many tiles it has. One slice saves no weight traffic
// there and gives up the compute of the other slice. True for such `tileSizes`.
static bool tilesOnlyHeavyConvChannels(
    TilingInterface tiOp, ArrayRef<Operation *> heavyConvs,
    const SetVector<Operation *> &producerOps, ArrayRef<int64_t> iterDomainConstSizes,
    ArrayRef<OpFoldResult> tileSizes
) {
    for (auto [domain, size] : llvm::enumerate(tileSizes)) {
        std::optional<int64_t> constSize = getConstantIntValue(size);
        if (constSize && *constSize >= iterDomainConstSizes[domain])
            continue;
        for (Operation *conv : heavyConvs) {
            SmallVector<std::optional<int64_t>> domains =
                getConvOutputDomains(tiOp, conv, producerOps);
            if (domains.size() != 4 || domains[1] != static_cast<int64_t>(domain))
                return false;
        }
    }
    return true;
}

// Give kSingleSliceAttr to the convs of `singleSliced` among `heavyConvs`, and remove it from the
// others.
static void setSingleSlice(ArrayRef<Operation *> heavyConvs, ArrayRef<Operation *> singleSliced) {
    for (Operation *conv : heavyConvs) {
        if (llvm::is_contained(singleSliced, conv))
            conv->setAttr(kSingleSliceAttr, UnitAttr::get(conv->getContext()));
        else
            conv->removeAttr(kSingleSliceAttr);
    }
}

// Whether probeSingleSliceTile keeps the dual-slice tile without trying one slice: a failed or
// unchanged fit, or a tile of the heavy convs' output channels only.
static bool keepsDualSliceTile(
    TilingInterface tiOp, ArrayRef<Operation *> heavyConvs,
    const SetVector<Operation *> &producerOps, ArrayRef<int64_t> iterDomainConstSizes, TileFit fit,
    ArrayRef<OpFoldResult> sizes
) {
    return clDisableSlicing || heavyConvs.empty() ||
           (fit != TileFit::FitsShrunk && fit != TileFit::NoFit) ||
           tilesOnlyHeavyConvChannels(tiOp, heavyConvs, producerOps, iterDomainConstSizes, sizes);
}

// The dual- and single-slice tiles that probeSingleSliceTile compares (its fits, offsets and
// sizes), with the full-position check of the dual-slice tile that fitSliceTile left to it
// (`unchecked`). While that check is pending, the single-slice tile is searched without its own
// check too, and each tile is checked only when the choice needs it (checkFewerTilesFirst).
class TileAndFusePass::SliceCandidates {
  public:
    struct Tile {
        TileFit &fit;
        SmallVector<OpFoldResult> &offsets, &sizes;
    };

    SliceCandidates(
        TileAndFusePass &pass, TilingInterface tiOp, ArrayRef<Operation *> heavyConvs,
        const SetVector<Operation *> &producerOps, ArrayRef<int64_t> iterDomainConstSizes,
        ArrayRef<OpFoldResult> iterDomainOffsets, ArrayRef<OpFoldResult> iterDomainSizes,
        std::optional<UncheckedDualTile> unchecked, Tile dual, Tile single
    )
        : pass_(pass), tiOp_(tiOp), heavyConvs_(heavyConvs), producerOps_(producerOps),
          iterDomainConstSizes_(iterDomainConstSizes), iterDomainOffsets_(iterDomainOffsets),
          iterDomainSizes_(iterDomainSizes), unchecked_(std::move(unchecked)), dual_(dual),
          single_(single) {}

    bool dualChecked() const { return !unchecked_; }

    // Check the dual-slice tile, with the kSingleSliceAttr and the shared slice buffers of its
    // search.
    void checkDual() {
        SmallVector<Operation *> singleSliced =
            llvm::filter_to_vector(heavyConvs_, [](Operation *conv) {
                return conv->hasAttr(kSingleSliceAttr);
            });
        setSingleSlice(heavyConvs_, unchecked_->singleSliced);
        llvm::scope_exit restoreSingleSlice([&] { setSingleSlice(heavyConvs_, singleSliced); });
        llvm::SaveAndRestore shareSliceBuffers(pass_.probeWithSharedSliceBuffers_, true);
        dual_.fit = pass_.checkTilePositions(
            tiOp_, unchecked_->producerOps, unchecked_->tilingInfo, unchecked_->iterDomainSizes,
            unchecked_->startOffsets, unchecked_->startSizes, dual_.fit, dual_.offsets, dual_.sizes
        );
        unchecked_.reset();
    }

    // Fit the single-slice tile with `tilingInfo` from the whole iteration domain, without the
    // full-position check while the one of the dual-slice tile is pending.
    void fitSingle(const TilingInfo &tilingInfo) {
        singleTilingInfo_ = &tilingInfo;
        single_.offsets.assign(iterDomainOffsets_.begin(), iterDomainOffsets_.end());
        single_.sizes.assign(iterDomainSizes_.begin(), iterDomainSizes_.end());
        single_.fit = dualChecked() ? pass_.fitTileToMemory(
                                          tiOp_, producerOps_, tilingInfo, iterDomainConstSizes_,
                                          single_.offsets, single_.sizes
                                      )
                                    : pass_.searchTile(
                                          tiOp_, producerOps_, tilingInfo, iterDomainConstSizes_,
                                          single_.offsets, single_.sizes
                                      );
    }

    // Check the tile fitSingle searched.
    void checkSingle() {
        single_.fit = pass_.checkTilePositions(
            tiOp_, producerOps_, *singleTilingInfo_, iterDomainConstSizes_, iterDomainOffsets_,
            iterDomainSizes_, single_.fit, single_.offsets, single_.sizes
        );
    }

    // Check the candidate with fewer tiles (`singleFirst`), and the other one too only if the
    // check changed the first. Returns true when the checked dual-slice tile ends the choice
    // (`keepsDual`), as it would without the deferral.
    bool checkFewerTilesFirst(bool singleFirst, function_ref<bool()> keepsDual) {
        Tile first = singleFirst ? single_ : dual_;
        TileFit uncheckedFit = first.fit;
        SmallVector<OpFoldResult> uncheckedSizes = first.sizes;
        if (singleFirst)
            checkSingle();
        else
            checkDual();
        bool changed = first.fit != uncheckedFit || first.sizes != uncheckedSizes;
        if (changed && singleFirst)
            checkDual();
        if (!(singleFirst && !changed) && keepsDual())
            return true;
        if (changed && !singleFirst)
            checkSingle();
        return false;
    }

  private:
    TileAndFusePass &pass_;
    TilingInterface tiOp_;
    ArrayRef<Operation *> heavyConvs_;
    const SetVector<Operation *> &producerOps_;
    ArrayRef<int64_t> iterDomainConstSizes_;
    ArrayRef<OpFoldResult> iterDomainOffsets_, iterDomainSizes_;
    std::optional<UncheckedDualTile> unchecked_;
    Tile dual_, single_;
    const TilingInfo *singleTilingInfo_ = nullptr;
};

// The dual-slice probe (fitSliceTile) lets LinalgSlicing dual-slice big-weight
// convs. Each slice keeps its own weight copy, which can force a smaller tile that
// re-streams the weights. Probe again with such convs on one slice, and keep
// them there only when that needs fewer tiles.
//
// `tileFit`, `tileOffsets` and `tileSizes` are the dual-slice result. Returns the
// chosen fit; when single-slice wins, the heavy convs keep kSingleSliceAttr and
// `tileOffsets`/`tileSizes` hold the single-slice tile.
//
// When fitSliceTile left the full-position check of the dual-slice tile to it (`unchecked`), the
// two candidates are first compared unchecked. The check keeps a tile or shrinks the domains it
// tiles, so it can only add tiles: the candidate with fewer tiles is checked, and the other one
// too only if the check changed it. The choice is then the one of two checked candidates. The
// check keeps the set of tiled domains and the fit unless it shrinks nothing and searches again
// (its last resort), so the result differs from checking both candidates only when that search
// runs for an unchecked candidate: when it would find fewer tiles than the unchecked tile, or
// for the dual-slice tile, no tile at all (see the fallback in tileAndFuse).
TileFit TileAndFusePass::probeSingleSliceTile(
    TilingInterface tiOp, ArrayRef<Operation *> heavyConvs,
    const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    ArrayRef<int64_t> iterDomainConstSizes, ArrayRef<OpFoldResult> iterDomainOffsets,
    ArrayRef<OpFoldResult> iterDomainSizes, TileFit tileFit, SmallVector<OpFoldResult> &tileOffsets,
    SmallVector<OpFoldResult> &tileSizes, std::optional<UncheckedDualTile> unchecked
) {
    TileFit singleFit = TileFit::NoFit;
    SmallVector<OpFoldResult> singleOffsets, singleSizes;
    SliceCandidates candidates(
        *this, tiOp, heavyConvs, producerOps, iterDomainConstSizes, iterDomainOffsets,
        iterDomainSizes, std::move(unchecked), {tileFit, tileOffsets, tileSizes},
        {singleFit, singleOffsets, singleSizes}
    );
    auto keepsDualSlice = [&] {
        return keepsDualSliceTile(
            tiOp, heavyConvs, producerOps, iterDomainConstSizes, tileFit, tileSizes
        );
    };
    if (keepsDualSlice()) {
        if (candidates.dualChecked())
            return tileFit;
        candidates.checkDual();
        if (keepsDualSlice())
            return tileFit;
    }

    MLIRContext *context = tiOp->getContext();
    for (Operation *conv : heavyConvs)
        conv->setAttr(kSingleSliceAttr, UnitAttr::get(context));

    // Keep the candidate's existing spatial minimums and tiling heuristics,
    // while aligning heavy-convolution channels for its single-slice execution.
    TilingInfo singleTilingInfo =
        getAlignedTilingInfo(tiOp, tilingInfo, producerOps, heavyConvs, 1, iterDomainConstSizes);
    candidates.fitSingle(singleTilingInfo);
    auto countBoth = [&] {
        return std::pair{
            countTiles(tileFit, tileSizes, tilingInfo, iterDomainConstSizes),
            countTiles(singleFit, singleSizes, singleTilingInfo, iterDomainConstSizes)
        };
    };
    auto [dualCount, singleCount] = countBoth();
    if (!candidates.dualChecked()) {
        if (candidates.checkFewerTilesFirst(singleCount < dualCount, keepsDualSlice)) {
            for (Operation *conv : heavyConvs)
                conv->removeAttr(kSingleSliceAttr);
            return tileFit;
        }
        std::tie(dualCount, singleCount) = countBoth();
    }
    LLVM_DEBUG(
        llvm::dbgs() << "  heavy-weight conv tiles: dual-slice=" << dualCount
                     << " single-slice=" << singleCount << "\n"
    );

    if (singleCount < dualCount) {
        tileOffsets = std::move(singleOffsets);
        tileSizes = std::move(singleSizes);
        return singleFit;
    }

    for (Operation *conv : heavyConvs)
        conv->removeAttr(kSingleSliceAttr);
    return tileFit;
}

// The last steps of a fit, after fitSliceTile: the matmul tile budget and the single- versus
// dual-slice choice. Returns the fit; `tileOffsets` and `tileSizes` hold its tile.
TileFit TileAndFusePass::finishTileFit(
    TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
    ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
    const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    SmallVector<Operation *> &heavyConvs, TileFit tileFit, SmallVector<OpFoldResult> &tileOffsets,
    SmallVector<OpFoldResult> &tileSizes, std::optional<UncheckedDualTile> unchecked
) {
    // The smaller budget pays only when the matmul streams its weight once. If the tile
    // also splits the rows (the domains the weight does not index), every row tile loads
    // the whole weight again: fit against the whole LRAM instead.
    auto linalgRoot = dyn_cast<linalg::LinalgOp>(tiOp.getOperation());
    if (getsMatmulTileBudget(tiOp) && tileFit == TileFit::FitsShrunk &&
        countMatmulWeightLoads(linalgRoot, iterDomainConstSizes, tileSizes) > 1) {
        tileBudgetPercent_ = -1;
        tileOffsets.assign(iterDomainOffsets.begin(), iterDomainOffsets.end());
        tileSizes.assign(iterDomainSizes.begin(), iterDomainSizes.end());
        tileFit = fitSliceTile(
            tiOp, producerOps, tilingInfo, iterDomainConstSizes, heavyConvs, tileOffsets, tileSizes
        );
    }

    // Dual-sliced heavy convs keep a weight copy per slice; keep them on one
    // slice instead when that needs fewer tiles.
    return probeSingleSliceTile(
        tiOp, heavyConvs, producerOps, tilingInfo, iterDomainConstSizes, iterDomainOffsets,
        iterDomainSizes, tileFit, tileOffsets, tileSizes, std::move(unchecked)
    );
}

// Fit the tile of `tiOp` from its whole iteration domain: fitSliceTile, then finishTileFit.
// Returns the fit; `tileOffsets` and `tileSizes` hold its tile.
TileFit TileAndFusePass::fitAndFinishTile(
    TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
    ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
    const SetVector<Operation *> &producerOps, const TilingInfo &tilingInfo,
    SmallVector<Operation *> &heavyConvs, SmallVector<OpFoldResult> &tileOffsets,
    SmallVector<OpFoldResult> &tileSizes
) {
    tileOffsets.assign(iterDomainOffsets.begin(), iterDomainOffsets.end());
    tileSizes.assign(iterDomainSizes.begin(), iterDomainSizes.end());
    std::optional<UncheckedDualTile> unchecked;
    TileFit fit = fitSliceTile(
        tiOp, producerOps, tilingInfo, iterDomainConstSizes, heavyConvs, tileOffsets, tileSizes,
        &unchecked
    );
    return finishTileFit(
        tiOp, iterDomainOffsets, iterDomainSizes, iterDomainConstSizes, producerOps, tilingInfo,
        heavyConvs, fit, tileOffsets, tileSizes, std::move(unchecked)
    );
}

// True if `tileSizes`, fitted again with fewer producers, is better than `previousSizes`, which
// still fits with them:
// - its loop reads no more bytes: the search shrinks dimensions in an order that depends on the
//   producers, so it can settle on another shape, e.g. a few channels per tile that read the
//   whole input again for each channel tile;
// - it still fuses every producer in `producerOps`: a larger tile can make the tiling refuse
//   more of them, and each one refused writes its whole result to XRAM.
bool TileAndFusePass::isRefitBetter(
    IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainSizes,
    ArrayRef<int64_t> iterDomainConstSizes, const DenseSet<TilingInterface> &toTileOps,
    SetVector<Operation *> &producerOps, const SetVector<Operation *> &requiredProducers,
    TileFit refit, ArrayRef<OpFoldResult> previousSizes, ArrayRef<OpFoldResult> tileSizes
) {
    auto linalgRoot = dyn_cast<linalg::LinalgOp>(tiOp.getOperation());
    if (refit != TileFit::FitsShrunk || !linalgRoot)
        return false;
    std::optional<int64_t> before =
        estimateTileLoopReadBytes(linalgRoot, iterDomainConstSizes, previousSizes);
    std::optional<int64_t> after =
        estimateTileLoopReadBytes(linalgRoot, iterDomainConstSizes, tileSizes);
    LLVM_DEBUG(
        llvm::dbgs() << "  tile loop reads " << (before ? *before : -1) << " bytes before, "
                     << (after ? *after : -1) << " after\n"
    );
    if (!before || !after || *after > *before)
        return false;
    std::optional<llvm::SmallPtrSet<Operation *, 8>> lost = findUnfusedProducers(
        rewriter, tiOp, iterDomainSizes, tileSizes, producerOps, requiredProducers, toTileOps
    );
    return lost && lost->empty();
}

// MaxProducers fitted the tile for every producer the smallest-tile probe fused, but the tiling
// at that size can refuse some of them, for example a producer that a channel tile loop would
// recompute (see wouldRecomputeProducer). Those producers only made the tile smaller: drop them
// (and the producers only they feed) and fit again. Keep the new fit if isRefitBetter, else
// restore the previous one, including its single-slice choice.
void TileAndFusePass::refitWithoutUnfusedProducers(
    IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
    ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
    const DenseSet<TilingInterface> &toTileOps, SetVector<Operation *> &producerOps,
    TilingInfo &tilingInfo, SmallVector<Operation *> &heavyConvs, TileFit tileFit,
    SmallVector<OpFoldResult> &tileOffsets, SmallVector<OpFoldResult> &tileSizes
) {
    if (tileFit != TileFit::FitsShrunk)
        return;
    SetVector<Operation *> requiredProducers;
    updatePatternProducers(tiOp, requiredProducers);
    std::optional<llvm::SmallPtrSet<Operation *, 8>> unfused = findUnfusedProducers(
        rewriter, tiOp, iterDomainSizes, tileSizes, producerOps, requiredProducers, toTileOps
    );
    if (!unfused || unfused->empty())
        return;

    SetVector<Operation *> savedProducerOps = producerOps;
    TilingInfo savedTilingInfo = tilingInfo;
    SmallVector<Operation *> savedHeavyConvs = heavyConvs;
    SmallVector<OpFoldResult> savedOffsets = tileOffsets, savedSizes = tileSizes;
    int savedBudgetPercent = tileBudgetPercent_;
    SmallVector<Operation *> savedSingleSliceConvs =
        llvm::filter_to_vector(heavyConvs, [](Operation *conv) {
            return conv->hasAttr(kSingleSliceAttr);
        });

    LLVM_DEBUG(
        llvm::dbgs() << "  fitting again without " << unfused->size()
                     << " producers the tiling does not fuse\n"
    );
    for (Operation *conv : heavyConvs)
        conv->removeAttr(kSingleSliceAttr);
    producerOps =
        producersReachableWithout(tiOp.getOperation(), producerOps, *unfused, requiredProducers);
    tilingInfo = getTilingInfo(tiOp, this->sliceCount);
    applyMatmulTilingHeuristics(tilingInfo, tiOp, iterDomainConstSizes, producerOps);
    applyDepthwise1DChannelTiles(tilingInfo, tiOp, iterDomainConstSizes, producerOps);
    applySliceAlignedTiles(tilingInfo, tiOp, iterDomainConstSizes, this->sliceCount);
    tileBudgetPercent_ =
        getsMatmulTileBudget(tiOp) ? clMatmulTileBudgetPercent.getValue() : defaultBudgetPercent_;
    TileFit refit = fitAndFinishTile(
        tiOp, iterDomainOffsets, iterDomainSizes, iterDomainConstSizes, producerOps, tilingInfo,
        heavyConvs, tileOffsets, tileSizes
    );
    if (isRefitBetter(
            rewriter, tiOp, iterDomainSizes, iterDomainConstSizes, toTileOps, producerOps,
            requiredProducers, refit, savedSizes, tileSizes
        ))
        return;

    LLVM_DEBUG(llvm::dbgs() << "  keeping the previous tile\n");
    for (Operation *conv : heavyConvs)
        conv->removeAttr(kSingleSliceAttr);
    for (Operation *conv : savedSingleSliceConvs)
        conv->setAttr(kSingleSliceAttr, UnitAttr::get(conv->getContext()));
    producerOps = std::move(savedProducerOps);
    tilingInfo = std::move(savedTilingInfo);
    heavyConvs = std::move(savedHeavyConvs);
    tileOffsets = std::move(savedOffsets);
    tileSizes = std::move(savedSizes);
    tileBudgetPercent_ = savedBudgetPercent;
}

// Restores kSingleSliceAttr on the ops of a function as it was when constructed: the fits of the
// probe set and remove it.
class SingleSliceAttrs {
  public:
    explicit SingleSliceAttrs(Operation *funcOp) : funcOp_(funcOp) {
        funcOp->walk([&](Operation *op) {
            if (op->hasAttr(kSingleSliceAttr))
                ops_.push_back(op);
        });
    }
    void restore() {
        funcOp_->walk([](Operation *op) { op->removeAttr(kSingleSliceAttr); });
        for (Operation *op : ops_)
            op->setAttr(kSingleSliceAttr, UnitAttr::get(op->getContext()));
    }

  private:
    Operation *funcOp_;
    SmallVector<Operation *> ops_;
};

// Tiles `tiOp` to `tileSizes`, measures the cost of its loop nest (each int8 conv producer's
// recompute cost goes to `recomputeCosts` if given), and throws the nest away.
std::optional<NestCost> TileAndFusePass::measureTiling(
    IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainSizes,
    ArrayRef<OpFoldResult> tileSizes, TileAndFuseProducersFuseMode fuseMode,
    SetVector<Operation *> &producerOps, const DenseSet<TilingInterface> &toTileOps,
    llvm::MapVector<Operation *, RecomputeCost> *recomputeCosts
) {
    llvm::MapVector<Operation *, RecomputeCost> recompute;
    convDecisions_.recompute = &recompute;
    FailureOr<scf::SCFTileAndFuseResult> tiled = tileAndFuseToSize(
        rewriter, tiOp, iterDomainSizes, SmallVector<OpFoldResult>(tileSizes), fuseMode,
        &producerOps, toTileOps
    );
    convDecisions_.recompute = nullptr;
    if (failed(tiled) || tiled->loops.empty() || !tiled->loops.front()->use_empty())
        return std::nullopt;
    std::optional<double> bytes = measureNestReadBytes(tiled->loops.front());
    std::optional<double> tiles = tripsAround(
        tiled->loops.back()->getRegion(0).front().getTerminator(), tiled->loops.front()
    );
    NestCost cost;
    cost.tiles = std::max(1.0, tiles.value_or(1.0));
    cost.macs = opMacs(tiOp);
    for (Operation *producer : tiled->fusedProducers) {
        cost.macs += opMacs(producer);
        cost.fused.insert(producer);
    }
    recompute.remove_if([&](auto &entry) { return !cost.fused.contains(entry.first); });
    for (auto &entry : recompute)
        cost.recompute += entry.second.recomputeCycles;
    if (recomputeCosts)
        *recomputeCosts = std::move(recompute);
    rewriter.eraseOp(tiled->loops.front());
    if (!bytes)
        return std::nullopt;
    cost.reads = *bytes;
    return cost;
}

// The cost of the tile loop of `tiOp` when it fuses only `kept`, at the tile it then fits.
std::optional<NestCost> TileAndFusePass::measureWithout(
    IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
    ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
    const DenseSet<TilingInterface> &toTileOps, SetVector<Operation *> kept
) {
    TilingInfo tilingInfo = getTilingInfo(tiOp, this->sliceCount);
    applyMatmulTilingHeuristics(tilingInfo, tiOp, iterDomainConstSizes, kept);
    applyDepthwise1DChannelTiles(tilingInfo, tiOp, iterDomainConstSizes, kept);
    applySliceAlignedTiles(tilingInfo, tiOp, iterDomainConstSizes, this->sliceCount);
    tileBudgetPercent_ =
        getsMatmulTileBudget(tiOp) ? clMatmulTileBudgetPercent.getValue() : defaultBudgetPercent_;
    SmallVector<OpFoldResult> offsets, sizes;
    SmallVector<Operation *> heavyConvs;
    TileFit fit = fitAndFinishTile(
        tiOp, iterDomainOffsets, iterDomainSizes, iterDomainConstSizes, kept, tilingInfo,
        heavyConvs, offsets, sizes
    );
    if (fit != TileFit::FitsShrunk || llvm::equal(sizes, iterDomainSizes))
        return std::nullopt;
    return measureTiling(
        rewriter, tiOp, iterDomainSizes, sizes, TileAndFuseProducersFuseMode::MaxProducers, kept,
        toTileOps
    );
}

// The cost of `producer` tiled alone, fusing its pattern group and `chain` (the producers the
// consumer loop fused only through it).
std::optional<NestCost> TileAndFusePass::measureAlone(
    IRRewriter &rewriter, Operation *producer, const SetVector<Operation *> &chain,
    const DenseSet<TilingInterface> &toTileOps
) {
    auto tiOp = dyn_cast<TilingInterface>(producer);
    if (!tiOp)
        return std::nullopt;
    auto [domainOffsets, domainSizes, domainStrides] =
        getOffsetsSizesAndStrides(tiOp.getIterationDomain(rewriter));
    std::optional<SmallVector<int64_t>> constSizes = getConstantIntValues(domainSizes);
    if (!constSizes)
        return std::nullopt;
    // The consumer loop may have left out pattern members it read whole (e.g. the weight sum of
    // a zero-point correction), which this tile can cut: collect each group in a fresh set, as
    // updatePatternProducers stops at ops already in its set.
    SetVector<Operation *> groupOps;
    updatePatternProducers(tiOp, groupOps);
    for (Operation *op : chain) {
        SetVector<Operation *> members;
        if (auto chainOp = dyn_cast<TilingInterface>(op))
            updatePatternProducers(chainOp, members);
        groupOps.insert(op);
        groupOps.insert(members.begin(), members.end());
    }
    TilingInfo tilingInfo = getTilingInfo(tiOp, this->sliceCount);
    applyMatmulTilingHeuristics(tilingInfo, tiOp, *constSizes, groupOps);
    applyDepthwise1DChannelTiles(tilingInfo, tiOp, *constSizes, groupOps);
    applySliceAlignedTiles(tilingInfo, tiOp, *constSizes, this->sliceCount);
    tileBudgetPercent_ =
        getsMatmulTileBudget(tiOp) ? clMatmulTileBudgetPercent.getValue() : defaultBudgetPercent_;
    SmallVector<OpFoldResult> offsets, sizes;
    SmallVector<Operation *> heavyConvs;
    TileFit fit = fitAndFinishTile(
        tiOp, domainOffsets, domainSizes, *constSizes, groupOps, tilingInfo, heavyConvs, offsets,
        sizes
    );
    if (fit == TileFit::FitsUnchanged || llvm::equal(sizes, domainSizes)) {
        // Untiled, the group reads each of its inputs once.
        NestCost cost;
        groupOps.insert(producer);
        for (Operation *op : groupOps) {
            cost.macs += opMacs(op);
            cost.fused.insert(op);
            for (Value operand : op->getOperands()) {
                auto type = dyn_cast<RankedTensorType>(operand.getType());
                Operation *def = operand.getDefiningOp();
                if (type && type.hasStaticShape() && !(def && groupOps.contains(def)) &&
                    !operand.getDefiningOp<tensor::EmptyOp>())
                    cost.reads += typeBytes(type);
            }
        }
        return cost;
    }
    if (fit != TileFit::FitsShrunk)
        return std::nullopt;
    return measureTiling(
        rewriter, tiOp, domainSizes, sizes, TileAndFuseProducersFuseMode::MaxProducers, groupOps,
        toTileOps
    );
}

// Decides, for each int8 conv producer that the tile loop of `tiOp` fuses at `tileSizes`, whether
// to keep it fused: compares the loop as it is with the loop fitted without the producer plus the
// producer tiled alone (plus the write of its result). A loop costs the longer of its DMA and its
// compute, which overlap, plus the shorter of the two for one tile (the first tile's load and the
// last tile's store, or its compute, run alone). Its compute includes the recompute of the
// overlap of its producers' tiles: dropping a producer also drops the producers fused through it,
// and changes the tiles of the others. Producers cheaper apart go to convDecisions_.rejected.
void TileAndFusePass::decideConvProducersByProbe(
    IRRewriter &rewriter, TilingInterface tiOp, ArrayRef<OpFoldResult> iterDomainOffsets,
    ArrayRef<OpFoldResult> iterDomainSizes, ArrayRef<int64_t> iterDomainConstSizes,
    const DenseSet<TilingInterface> &toTileOps, SetVector<Operation *> &producerOps,
    ArrayRef<OpFoldResult> tileSizes
) {
    convDecisions_.rejected.clear();
    llvm::MapVector<Operation *, RecomputeCost> recompute;
    std::optional<NestCost> fused = measureTiling(
        rewriter, tiOp, iterDomainSizes, tileSizes, TileAndFuseProducersFuseMode::MaxProducers,
        producerOps, toTileOps, &recompute
    );
    double dmaRate = TorqHw::get().getDmaThroughputBytesPerCycle();
    double macRate = 256.0 * std::max<int64_t>(1, this->sliceCount);
    if (!fused || recompute.empty() || !(dmaRate > 0))
        return;
    auto loopCycles = [&](double reads, double writes, const NestCost &nest) {
        double dma = (reads + writes) / dmaRate;
        double compute = nest.macs / macRate + nest.recompute;
        return std::max(dma, compute) + std::min(dma, compute) / nest.tiles;
    };
    double consumerWrite = 0;
    for (Value result : tiOp->getResults()) {
        if (auto type = dyn_cast<RankedTensorType>(result.getType()); type && type.hasStaticShape())
            consumerWrite += typeBytes(type);
    }

    SingleSliceAttrs singleSlice(tiOp->getParentOfType<func::FuncOp>());
    int savedBudgetPercent = tileBudgetPercent_;
    SetVector<Operation *> required;
    updatePatternProducers(tiOp, required);
    double minReads = minReadBytes(tiOp.getOperation(), fused->fused);
    // The producers an option leaves out of its loops run on their own later
    double fusedCycles = loopCycles(fused->reads, consumerWrite, *fused) +
                         producersAloneCycles(producerOps, fused->fused, dmaRate, macRate);
    for (auto &[producer, analytic] : recompute) {
        // Recomputing costs more than the write and read back of the result: reject without
        // probing (the probe agreed on 30 of 31 such producers)
        if (analytic.recomputeCycles > analytic.xramCycles) {
            LLVM_DEBUG(llvm::dbgs() << "  probe: " << producer->getName() << " analytic reject\n");
            convDecisions_.rejected.insert(producer);
            continue;
        }
        // Apart can't cost less than reading each outside tensor once, plus writing and reading
        // back the producer's result and writing the consumer's, nor less than the compute of
        // both loops. So it saves at most fusedCycles - floorCycles: probe only when positive.
        double resultBytes = typeBytes(cast<RankedTensorType>(producer->getResult(0).getType()));
        double floorCycles =
            std::max((minReads + 2 * resultBytes + consumerWrite) / dmaRate, fused->macs / macRate);
        if (fusedCycles <= floorCycles) {
            LLVM_DEBUG(llvm::dbgs() << "  probe: " << producer->getName() << " keep (floor)\n");
            continue;
        }
        llvm::SmallPtrSet<Operation *, 8> dropped;
        dropped.insert(producer);
        SetVector<Operation *> kept =
            producersReachableWithout(tiOp.getOperation(), producerOps, dropped, required);
        SetVector<Operation *> chain;
        for (Operation *op : producerOps) {
            if (op != producer && !kept.contains(op))
                chain.insert(op);
        }
        std::optional<NestCost> without = measureWithout(
            rewriter, tiOp, iterDomainOffsets, iterDomainSizes, iterDomainConstSizes, toTileOps,
            kept
        );
        std::optional<NestCost> alone = measureAlone(rewriter, producer, chain, toTileOps);
        singleSlice.restore();
        tileBudgetPercent_ = savedBudgetPercent;
        if (!without || !alone) {
            LLVM_DEBUG(llvm::dbgs() << "  probe: " << producer->getName() << " unknown\n");
            continue;
        }
        llvm::SmallPtrSet<Operation *, 16> apartCovered(
            without->fused.begin(), without->fused.end()
        );
        apartCovered.insert(alone->fused.begin(), alone->fused.end());
        apartCovered.insert(producer);
        double apartCycles = loopCycles(without->reads, consumerWrite, *without) +
                             loopCycles(alone->reads, resultBytes, *alone) +
                             producersAloneCycles(producerOps, apartCovered, dmaRate, macRate);
        bool reject = apartCycles < fusedCycles;
        LLVM_DEBUG(
            llvm::dbgs() << "  probe: " << producer->getName() << " fused " << fusedCycles
                         << " cycles (" << fused->tiles << " tiles) vs apart " << apartCycles
                         << " cycles (" << without->tiles << " + " << alone->tiles
                         << " tiles): " << (reject ? "reject" : "keep") << "\n"
        );
        if (reject)
            convDecisions_.rejected.insert(producer);
    }
}

// Whether `value` is computed only from constants, without a reduction: a weight, or the part of
// one a tile of its consumer reads is a function of the consumer's tile alone. Appends the
// constants, and the offsets of the slices taken of them (the K split cuts one weight into
// several), to `key`. Both are taken without their unit dims: an export can see the same weight
// with unit dims folded away (a size-1 export reads it in a `linalg.matmul` where the others use
// a `linalg.batch_matmul` with a unit batch).
static bool
collectWeightKey(Value value, SmallVectorImpl<Attribute> &key, DenseSet<Value> &visited) {
    if (!visited.insert(value).second)
        return true;
    Operation *op = value.getDefiningOp();
    if (!op)
        return false;
    if (auto constant = dyn_cast<arith::ConstantOp>(op)) {
        // Its bytes, not the attribute, which carries the shape. A hash collision only makes two
        // weights share a tile choice: identical pieces are found by value when stored.
        auto dense = dyn_cast<DenseElementsAttr>(constant.getValue());
        if (!dense) {
            key.push_back(constant.getValue());
            return true;
        }
        Builder builder(op->getContext());
        key.push_back(TypeAttr::get(dense.getElementType()));
        key.push_back(builder.getI64IntegerAttr(dense.getNumElements()));
        key.push_back(builder.getI64IntegerAttr(llvm::hash_value(dense.getRawData())));
        return true;
    }
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(op); linalgOp && linalgOp.getNumReductionLoops())
        return false;
    if (auto slice = dyn_cast<tensor::ExtractSliceOp>(op)) {
        SmallVector<int64_t> offsets;
        for (auto [offset, size] :
             llvm::zip_equal(slice.getStaticOffsets(), slice.getSourceType().getShape())) {
            if (size != 1)
                offsets.push_back(offset);
        }
        key.push_back(Builder(op->getContext()).getDenseI64ArrayAttr(offsets));
    }
    // Data enters only through tensors: an op without tensor operands, other than an empty
    // tensor, reads something else (a binding).
    auto tensorOperands = llvm::make_filter_range(op->getOperands(), [](Value v) {
        return isa<TensorType>(v.getType());
    });
    if (tensorOperands.empty())
        return isa<tensor::EmptyOp>(op);
    return llvm::all_of(tensorOperands, [&](Value v) { return collectWeightKey(v, key, visited); });
}

// An operand that reads a weight, of the tiled op or of a producer fused into its tile.
struct WeightOperand {
    // The operand: its shape and the weight constants it is computed from, without unit dims, so
    // the ops that read the weight in different exports need not agree on its form.
    Attribute key;
    // Per non-unit dim of the operand: the iteration dim of the tiled op that tiles it, or -1 if
    // the tile reads the whole dim.
    SmallVector<int64_t> tiledOpDims;
    SmallVector<int64_t> shape;
};

// Collects the weight operands of `op`, whose iteration dims map to the dims of the tiled op as
// given by `tiledOpDimOf` (-1: not tiled), and of the producers that `isFused` accepts, through
// their indexing maps.
static void collectWeightOperands(
    linalg::LinalgOp op, ArrayRef<int64_t> tiledOpDimOf, function_ref<bool(Operation *)> isFused,
    SmallVectorImpl<WeightOperand> &weightOperands
) {
    Builder builder(op->getContext());
    for (OpOperand *operand : op.getDpsInputOperands()) {
        auto type = dyn_cast<RankedTensorType>(operand->get().getType());
        if (!type || !type.hasStaticShape())
            continue;
        SmallVector<int64_t> operandDims;
        for (AffineExpr expr : op.getMatchingIndexingMap(operand).getResults()) {
            auto dim = dyn_cast<AffineDimExpr>(expr);
            operandDims.push_back(dim ? tiledOpDimOf[dim.getPosition()] : -1);
        }

        SmallVector<int64_t> tiledOpDims, shape;
        for (auto [dim, size] : llvm::zip_equal(operandDims, type.getShape())) {
            if (size != 1) {
                tiledOpDims.push_back(dim);
                shape.push_back(size);
            }
        }
        SmallVector<Attribute> key{builder.getDenseI64ArrayAttr(shape)};
        DenseSet<Value> visited;
        if (collectWeightKey(operand->get(), key, visited)) {
            if (key.size() > 1)
                weightOperands.push_back({builder.getArrayAttr(key), tiledOpDims, shape});
            continue;
        }

        auto producer = operand->get().getDefiningOp<linalg::LinalgOp>();
        if (!producer || !isFused(producer) || producer->getNumResults() != 1)
            continue;
        AffineMap resultMap = producer.getIndexingMapMatchingResult(cast<OpResult>(operand->get()));
        if (!resultMap.isProjectedPermutation())
            continue;
        SmallVector<int64_t> producerDimOf(producer.getNumLoops(), -1);
        for (auto [expr, dim] : llvm::zip_equal(resultMap.getResults(), operandDims))
            producerDimOf[cast<AffineDimExpr>(expr).getPosition()] = dim;
        collectWeightOperands(producer, producerDimOf, isFused, weightOperands);
    }
}

static SmallVector<WeightOperand>
getWeightOperands(Operation *tiledOp, function_ref<bool(Operation *)> isFused) {
    SmallVector<WeightOperand> weightOperands;
    if (auto linalgOp = dyn_cast<linalg::LinalgOp>(tiledOp))
        collectWeightOperands(
            linalgOp, llvm::to_vector(llvm::seq<int64_t>(linalgOp.getNumLoops())), isFused,
            weightOperands
        );
    return weightOperands;
}

bool TileAndFusePass::hasSharedWeightTile(TilingInterface tiOp) const {
    if (!sharedWeightTiles_ || sharedWeightTiles_->record)
        return false;
    // Its own operands only: a producer that reads the weight is checked on its own, so an op
    // that fits is not made the root of a tile loop it would not otherwise have. A weight shared
    // whole needs no loop either.
    return llvm::any_of(getWeightOperands(tiOp, [](Operation *) { return false; }), [&](auto &w) {
        auto it = sharedWeightTiles_->tiles.find(w.key);
        return it != sharedWeightTiles_->tiles.end() && it->second != w.shape;
    });
}

SmallVector<OpFoldResult> TileAndFusePass::getSharedWeightTile(
    TilingInterface tiOp, const SetVector<Operation *> &producerOps,
    ArrayRef<OpFoldResult> tileSizes, int &budget
) const {
    SmallVector<OpFoldResult> sizes(tileSizes);
    SmallVector<bool> set(sizes.size(), false);
    Builder builder(tiOp->getContext());
    auto isFused = [&](Operation *op) { return producerOps.contains(op); };
    for (const WeightOperand &weight : getWeightOperands(tiOp, isFused)) {
        auto it = sharedWeightTiles_->tiles.find(weight.key);
        if (it == sharedWeightTiles_->tiles.end())
            continue;
        // Only a tile this op can reproduce: an untiled dim must have been read whole, and a
        // dim already set by another weight must agree.
        bool reproducible = llvm::all_of(llvm::seq(weight.shape.size()), [&](size_t i) {
            int64_t dim = weight.tiledOpDims[i];
            if (dim < 0)
                return it->second[i] == weight.shape[i];
            return !set[dim] || getConstantIntValue(sizes[dim]) == it->second[i];
        });
        if (!reproducible) {
            tiOp->emitWarning("can't reproduce the tile another export chose for a weight, so "
                              "this export stores its own pieces of it");
            continue;
        }
        // A tile fitted against the whole LRAM (-1) fits only against the whole LRAM.
        int weightBudget = sharedWeightTiles_->budgets.lookup(weight.key);
        if (budget >= 0 && (weightBudget < 0 || weightBudget > budget))
            budget = weightBudget;
        for (auto [dim, size] : llvm::zip_equal(weight.tiledOpDims, it->second)) {
            if (dim < 0)
                continue;
            sizes[dim] = builder.getIndexAttr(size);
            set[dim] = true;
        }
    }
    return sizes;
}

void TileAndFusePass::shareWeightTiles(
    TilingInterface tiOp, const SetVector<Operation *> &fusedProducers,
    ArrayRef<OpFoldResult> tileSizes
) {
    auto isFused = [&](Operation *op) { return fusedProducers.contains(op); };
    for (const WeightOperand &weight : getWeightOperands(tiOp, isFused)) {
        SmallVector<int64_t> tile;
        for (auto [dim, size] : llvm::zip_equal(weight.tiledOpDims, weight.shape))
            tile.push_back(dim < 0 ? size : *getConstantIntValue(tileSizes[dim]));
        if (!sharedWeightTiles_->record) {
            auto it = sharedWeightTiles_->tiles.find(weight.key);
            if (it != sharedWeightTiles_->tiles.end() && it->second != tile) {
                tiOp->emitWarning("this export tiles a weight differently from another export, "
                                  "so it stores its own pieces of it");
                return;
            }
            continue;
        }
        sharedWeightTiles_->tiles.try_emplace(weight.key, std::move(tile));
        sharedWeightTiles_->budgets.try_emplace(weight.key, tileBudgetPercent_);
    }
}

void TileAndFusePass::tileAndFuse(
    TilingInterface tiOp, const DenseSet<TilingInterface> &toTileOps
) {
    LLVM_DEBUG({
        llvm::dbgs() << tiOp->getName() << " needs to be tiled\n";
        llvm::dbgs() << "  " << TorqHw::get().getLramSize() << " bytes of LRAM\n";

        if (Attribute groupId = tiOp->getAttr(TORQ_FUSE_GROUP_ID)) {
            llvm::dbgs() << "  " << TORQ_FUSE_GROUP_ID << ": " << getConstantIntValue(groupId)
                         << "\n";
            if (isMarkedFuseGroup(tiOp)) {
                if (Operation *principalOp = getFuseGroupPrincipalOpBackward(tiOp)) {
                    llvm::dbgs() << "  principal op: " << principalOp->getName() << "\n";
                    Attribute fuseGroup = principalOp->getAttr(TORQ_FUSE_GROUP_ID);
                    llvm::dbgs() << "  " << TORQ_FUSE_GROUP << ": "
                                 << getConstantIntValue(fuseGroup) << "\n";
                }
                else {
                    llvm::dbgs() << "  principal op: <not reachable backwards>\n";
                }
            }
        }
    });

    IRRewriter rewriter(&getContext());

    // The untiled domain sizes
    auto [iterDomainOffsets, iterDomainSizes, iterDomainStrides] =
        getOffsetsSizesAndStrides(tiOp.getIterationDomain(rewriter));

    std::optional<SmallVector<int64_t>> iterDomainConstSizes =
        getConstantIntValues(iterDomainSizes);
    if (!iterDomainConstSizes) {
        tiOp->emitWarning(
            "tile-and-fuse: iteration domain sizes are not constants, skipping this operation."
        );
        LLVM_DEBUG(assert(false));
        return;
    }

    // Will hold the new tile size
    SmallVector<OpFoldResult> tileOffsets(iterDomainOffsets), tileSizes(iterDomainSizes);

    TilingInfo tilingInfo = getTilingInfo(tiOp, this->sliceCount);

    llvm::SetVector<Operation *> producerOps;
    std::optional<llvm::SetVector<Operation *> *> restrictToProducerOps = std::nullopt;

    // The fuse mode used for the actual tiling below. Starts as the
    // command-line selection, but may fall back to OnlyPatterns if
    // MaxProducers cannot fit the candidate producers in memory.
    TileAndFuseProducersFuseMode fuseMode = clTorqTileAndFuseProducersFuseMode.getValue();

    // In MaxProducers mode, first find all the potential producers that fit in
    // the smallest tile. As we don't know which domains will actually be tiled
    // yet, we use the MaxSizeAllDoms option below, that ignores domain order
    // constraints.
    if (fuseMode == TileAndFuseProducersFuseMode::MaxProducers) {

        SmallVector<OpFoldResult> smallestTileSizes(iterDomainSizes);
        for (auto dim : tilingInfo.tilingOrder) {
            // Smallest valid tile per domain: 1 normally, but one byte's worth of
            // values for sub-byte (e.g. i4) dimensions, so we never form a
            // width-1 sub-byte slice that can't sit on a byte boundary.
            smallestTileSizes[dim] = rewriter.getIndexAttr(
                getSmallestTileSize(tilingInfo, dim, (*iterDomainConstSizes)[dim])
            );
        }

        FailureOr<scf::SCFTileAndFuseResult> tiledResults = tileAndFuseToSize(
            rewriter, tiOp, iterDomainSizes, smallestTileSizes,
            TileAndFuseProducersFuseMode::MaxSizeAllDoms, std::nullopt, toTileOps
        );
        if (failed(tiledResults)) {
            tiOp->emitWarning("tile-and-fuse: failed to tile operation, skipping it.");
            LLVM_DEBUG(assert(false));
            return;
        }

        producerOps = tiledResults->fusedProducers;
        restrictToProducerOps = &producerOps;

        // The probe nest survives only as dead code, but its slice ops keep phantom
        // uses on the producers' results; erase it so use counts consulted during
        // the real tiling see the real graph.
        if (!tiledResults->loops.empty() && tiledResults->loops.front()->use_empty())
            rewriter.eraseOp(tiledResults->loops.front());
    }

    // MaxSize and OnlyPatterns ignore the restriction for fusion, but loop
    // selection still needs the required producers.
    updatePatternProducers(tiOp, producerOps);
    restrictToProducerOps = &producerOps;

    // A conv is a candidate producer of its consumers' tiles before its own group
    // is tiled, so it can still carry kSingleSliceAttr from one of those
    // decisions. Clear it so the probes below see the conv sliced as LinalgSlicing
    // would; the decision further down sets it again where it applies.
    tiOp->removeAttr(kSingleSliceAttr);
    for (Operation *producer : producerOps)
        producer->removeAttr(kSingleSliceAttr);

    // The matmul heuristics need to know which producers the tile will fuse,
    // hence after the probe rather than in getTilingInfo.
    applyMatmulTilingHeuristics(tilingInfo, tiOp, *iterDomainConstSizes, producerOps);
    applyDepthwise1DChannelTiles(tilingInfo, tiOp, *iterDomainConstSizes, producerOps);
    applySliceAlignedTiles(tilingInfo, tiOp, *iterDomainConstSizes, this->sliceCount);

    // With the stream schedule, a tile loop in a function whose constants do not fit in
    // LRAM fits against a smaller budget: the rest of LRAM stays free, so the next weights
    // load while this tile computes. A matmul loop has its own budget: it has no sliding
    // window, so a smaller tile costs it no halo.
    bool matmulLoop = getsMatmulTileBudget(tiOp);
    tileBudgetPercent_ = matmulLoop ? clMatmulTileBudgetPercent.getValue() : defaultBudgetPercent_;
    llvm::scope_exit resetTileBudget([&] { tileBudgetPercent_ = defaultBudgetPercent_; });

    // Find a tile size that fits tiOp in memory, together with all the
    // candidate producers in MaxProducers mode (pattern-fuse-group members are
    // always included by extractOpsForMemoryCheck). With multiple slices enabled,
    // heavy convs are probed dual-sliced first; see fitSliceTile.
    SmallVector<Operation *> heavyConvs;
    std::optional<UncheckedDualTile> uncheckedDual;
    TileFit tileFit = fitSliceTile(
        tiOp, producerOps, tilingInfo, *iterDomainConstSizes, heavyConvs, tileOffsets, tileSizes,
        &uncheckedDual
    );
    // fitSliceTile may leave the full-position check of the dual-slice tile to finishTileFit, so
    // a NoFit or ProbeFail it gives shows only after finishTileFit.
    bool checkDeferred = uncheckedDual.has_value();

    // MaxProducers fallback: if the consumer tile plus all candidate producers
    // can't fit in LRAM even at the smallest tile size, give up on fusing
    // optional producers and retry with OnlyPatterns, which only fuses what
    // pattern-fuse-groups strictly require.
    //
    // NoFit comes here too, not only ProbeFail. It is the same case: even
    // the smallest tile does not fit. Fusing fewer producers may find a tile
    // that really fits, and OnlyPatterns needs less memory either way. So this
    // retry either finds a real fit or leaves the recovery more room.
    auto needsFallback = [&] {
        return (tileFit == TileFit::ProbeFail || tileFit == TileFit::NoFit) &&
               fuseMode == TileAndFuseProducersFuseMode::MaxProducers;
    };
    if (needsFallback()) {
        fuseMode = TileAndFuseProducersFuseMode::OnlyPatterns;
        resetTilingInfoAndProducerOps(tiOp, *iterDomainConstSizes, producerOps, tilingInfo);
        // fitTileToMemory expects the full iteration domain as the starting tile.
        tileOffsets.assign(iterDomainOffsets.begin(), iterDomainOffsets.end());
        tileSizes.assign(iterDomainSizes.begin(), iterDomainSizes.end());
        tileFit = fitSliceTile(
            tiOp, producerOps, tilingInfo, *iterDomainConstSizes, heavyConvs, tileOffsets,
            tileSizes, &uncheckedDual
        );
    }

    tileFit = finishTileFit(
        tiOp, iterDomainOffsets, iterDomainSizes, *iterDomainConstSizes, producerOps, tilingInfo,
        heavyConvs, tileFit, tileOffsets, tileSizes, std::move(uncheckedDual)
    );
    if (checkDeferred && needsFallback()) {
        fuseMode = TileAndFuseProducersFuseMode::OnlyPatterns;
        resetTilingInfoAndProducerOps(tiOp, *iterDomainConstSizes, producerOps, tilingInfo);
        tileFit = fitAndFinishTile(
            tiOp, iterDomainOffsets, iterDomainSizes, *iterDomainConstSizes, producerOps,
            tilingInfo, heavyConvs, tileOffsets, tileSizes
        );
    }
    llvm::scope_exit clearConvDecisions([&] { convDecisions_.rejected.clear(); });
    if (probeConvFusion() && fuseMode == TileAndFuseProducersFuseMode::MaxProducers &&
        tileFit == TileFit::FitsShrunk)
        decideConvProducersByProbe(
            rewriter, tiOp, iterDomainOffsets, iterDomainSizes, *iterDomainConstSizes, toTileOps,
            producerOps, tileSizes
        );
    // The refit keeps a tile if this export's loop reads no more bytes with it. With shared weight
    // tiles that is the wrong test: the other exports take its weight dims too, and a narrower
    // weight tile can make a smaller size reload its whole input for every weight tile.
    if (!clDisableRefitUnfusedProducers && !sharedWeightTiles_ &&
        fuseMode == TileAndFuseProducersFuseMode::MaxProducers)
        refitWithoutUnfusedProducers(
            rewriter, tiOp, iterDomainOffsets, iterDomainSizes, *iterDomainConstSizes, toTileOps,
            producerOps, tilingInfo, heavyConvs, tileFit, tileOffsets, tileSizes
        );

    // Share the weight tiles with the other exports of the executable: the first export records
    // the tile of each weight it reads (below, once tiled), or its whole shape when it leaves the
    // op untiled (only the op's own operands then, not those of other members of its pattern fuse
    // group). The others take that tile if it fits, also when they would not tile the op at all.
    // The first export, the largest size, can have fitted a matmul against the whole LRAM where a
    // smaller size keeps the streaming budget: an export checks the tile against its own budget
    // first, and takes the budget the tile was fitted with only if it does not fit in its own. An
    // export that keeps its own tile stores its own pieces of the weight, nothing worse, but warns,
    // here or after the tiling (see shareWeightTiles).
    bool checkSharedTiles = sharedWeightTiles_;
    if (sharedWeightTiles_ && !sharedWeightTiles_->record) {
        int ownBudget = tileBudgetPercent_;
        int sharedBudget = tileBudgetPercent_;
        SmallVector<OpFoldResult> sharedSizes =
            getSharedWeightTile(tiOp, producerOps, tileSizes, sharedBudget);
        if (sharedSizes != tileSizes) {
            OwningOpRef<ModuleOp> probe =
                extractOpsForMemoryCheck("shared_weight_tile", tiOp, tilingInfo, producerOps);
            bool tiled =
                succeeded(tileModuleForMemoryCheck(*probe, tilingInfo, sharedSizes.size()));
            auto fitsWithBudget = [&](int budget) {
                tileBudgetPercent_ = budget;
                FailureOr<bool> fits = failure();
                if (tiled)
                    fits = checkTileFitsInMemory(*probe, tilingInfo, tileOffsets, sharedSizes);
                return succeeded(fits) && *fits;
            };
            bool fits = fitsWithBudget(ownBudget) ||
                        (sharedBudget != ownBudget && fitsWithBudget(sharedBudget));
            LLVM_DEBUG(llvm::dbgs() << "  shared weight tile fits: " << fits << "\n");
            if (fits) {
                tileSizes = std::move(sharedSizes);
                tileFit = TileFit::FitsShrunk;
            }
            else {
                tileBudgetPercent_ = ownBudget;
                checkSharedTiles = false;
                tiOp->emitWarning("the tile another export chose for a weight does not fit, so "
                                  "this export stores its own pieces of it");
            }
        }
    }

    // The decision holds only for convs that end up in this tile loop: tiOp, its
    // pattern group, and the producers the tiling fuses. A candidate producer left
    // out must not keep kSingleSliceAttr, or it would stay on one slice when its own
    // group is tiled, or never tiled, later.
    llvm::SmallPtrSet<Operation *, 8> fusedProducers;
    llvm::scope_exit keepSingleSliceOnlyInLoop([&] {
        for (Operation *conv : heavyConvs) {
            // Tiling only replaces the uses of the originals. runOnOperation
            // erases them after this function returns, so every conv is alive.
            if (fusedProducers.contains(conv) || conv == tiOp.getOperation() ||
                checkShareFuseGroup(tiOp, conv))
                continue;
            conv->removeAttr(kSingleSliceAttr);
        }
    });

    switch (tileFit) {
    case TileFit::ProbeFail:
        tiOp->emitWarning("tile-and-fuse: failed to tile an operation, skipping it");
        LLVM_DEBUG(assert(false));
        return;

    // A matmul that needsTiling checked against the smaller matmul budget can fit untiled
    // when finishTileFit refits it against the whole LRAM. FIXME: other ops should not get
    // here (an untiled op that does not fit cannot fit as a single tile either), but they do
    // because Conv2dConvert calls foldBackwardPadding when convertToInterleaved fails, after
    // marking has already returned. Fix that, then keep this case for the matmul refit only.
    // $ pytest
    // tests/test_keras_app.py::test_keras_app_tflite_torq[layer_inceptionv3_conv2d_13-sim-xxx-v4]
    // --torq-chips=xxx-v4
    case TileFit::FitsUnchanged:
        // Record the whole weights, so the other exports keep them whole too.
        if (checkSharedTiles)
            shareWeightTiles(tiOp, {}, iterDomainSizes);
        return;

    case TileFit::NoFit:
        // Tile to the minimum and let the real pipeline decide (see TileFit).
        // Leaving the op untiled would be worse: an untiled op is never smaller
        // than the minimum tile. If the real pipeline also fails, the user gets
        // the real allocation error, which says more than a failure here.
        tiOp->emitRemark("tile-and-fuse: no tile fits the memory probe; using the minimum tile "
                         "and leaving the decision to the real pipeline");
        break;

    case TileFit::FitsShrunk:
        break;
    }

    // The fit can settle on the whole iteration domain, when the needs-tiling
    // check counts more live memory than the tile probe does. Tiling to the full
    // domain makes nothing smaller and only splits the pattern fuse group, so
    // keep the op untiled, and record its whole weights, as FitsUnchanged does.
    if (llvm::equal(tileSizes, iterDomainSizes)) {
        if (checkSharedTiles)
            shareWeightTiles(tiOp, {}, iterDomainSizes);
        return;
    }

    LLVM_DEBUG({
        llvm::dbgs() << "  iteration sizes: ";
        llvm::interleave(*getConstantIntValues(iterDomainSizes), llvm::dbgs(), "X");
        llvm::dbgs() << "\n";

        llvm::dbgs() << "  iteration types: ";
        llvm::interleave(tiOp.getLoopIteratorTypes(), llvm::dbgs(), ", ");
        llvm::dbgs() << "\n";
    });

    // Do the actual tiling (might need to do it again later)!

    FailureOr<scf::SCFTileAndFuseResult> tiledResults = tileAndFuseToSize(
        rewriter, tiOp, iterDomainSizes, tileSizes, fuseMode, restrictToProducerOps, toTileOps
    );
    if (failed(tiledResults)) {
        tiOp->emitWarning("tile-and-fuse: failed to tile operation, skipping it.");
        LLVM_DEBUG(assert(false));
        return;
    }

    fusedProducers.insert(tiledResults->fusedProducers.begin(), tiledResults->fusedProducers.end());
    if (checkSharedTiles)
        shareWeightTiles(tiOp, tiledResults->fusedProducers, tileSizes);

    // FoldConvert sizes the ops of this loop against the budget the probe sized it with.
    if (reducedBudgets_) {
        int64_t budgetPercent = tileBudgetPercent_ >= 0 ? tileBudgetPercent_ : 100;
        for (LoopLikeOpInterface loop : tiledResults->loops) {
            loop->setAttr(
                kPrefetchTileBudgetAttr,
                IntegerAttr::get(IntegerType::get(loop->getContext(), 64), budgetPercent)
            );
        }
    }

    LLVM_DEBUG({
        llvm::dbgs() << "  fused " << tiledResults->fusedProducers.size() << " producers\n";
        for (Operation *producerOp : tiledResults->fusedProducers) {
            llvm::dbgs() << "  | " << producerOp->getName() << "\n";
        }
    });

    // Replace the untiled tiOp with the tiled results.
    applyTiledResults(rewriter, tiOp, *tiledResults);

    // Erase the untiled op, so its producers will have use_empty (and not tiled
    // again) if this is their only user.
    assert(tiOp->use_empty() && "tiled operation still has users");
}

// Match the reduction body shape every ONNX-imported reduction has: a single two-operand combine
// op (addf, maximumf, ...) reading the block arguments, plus the yield. Returns the combine op, or
// null for anything more exotic. This contract is what lets rewriteKeepdimsFuseGroupReduction
// rebuild the body at a wider accumulator type instead of retyping arbitrary cloned ops.
static Operation *matchSingleCombineReduction(linalg::GenericOp op) {
    if (op.getInputs().size() != 1 || op.getOutputs().size() != 1)
        return nullptr;
    if (!llvm::is_contained(op.getIteratorTypesArray(), utils::IteratorType::reduction))
        return nullptr;

    Block &body = op.getRegion().front();
    Operation *combine = &body.front();
    auto yield = cast<linalg::YieldOp>(body.getTerminator());
    if (body.getOperations().size() != 2 || combine->getNumOperands() != 2 ||
        combine->getNumResults() != 1 || yield.getOperand(0) != combine->getResult(0) ||
        !llvm::all_of(combine->getOperands(), llvm::IsaPred<BlockArgument>))
        return nullptr;
    return combine;
}

// Elementwise extf/truncf cast built as a linalg.generic so it tiles with the fuse group; the
// direction is inferred from the element widths.
static linalg::GenericOp
createTileableCast(IRRewriter &rewriter, Location loc, Value src, RankedTensorType dstType) {
    Type srcElem = cast<RankedTensorType>(src.getType()).getElementType();
    Type dstElem = dstType.getElementType();
    bool extend = dstElem.getIntOrFloatBitWidth() > srcElem.getIntOrFloatBitWidth();
    AffineMap idMap = rewriter.getMultiDimIdentityMap(dstType.getRank());
    SmallVector<utils::IteratorType> parIters(dstType.getRank(), utils::IteratorType::parallel);
    Value empty = tensor::EmptyOp::create(rewriter, loc, dstType.getShape(), dstElem);
    return linalg::GenericOp::create(
        rewriter, loc, TypeRange{dstType}, ValueRange{src}, ValueRange{empty},
        ArrayRef<AffineMap>{idMap, idMap}, parIters,
        [&](OpBuilder &b, Location l, ValueRange args) {
            Value v = extend ? arith::ExtFOp::create(b, l, dstElem, args[0], nullptr).getResult()
                             : arith::TruncFOp::create(b, l, dstElem, args[0]).getResult();
            linalg::YieldOp::create(b, l, v);
        }
    );
}

// Recreate op's reduction with the reduced (non-keepdims) output map, rebuilding the combine op at
// the accumulator type and widening the incoming element when the accumulator is wider.
static linalg::GenericOp createReducedReduction(
    IRRewriter &rewriter, Location loc, linalg::GenericOp op, Operation *combine, Value init,
    RankedTensorType accType, AffineMap reducedOutMap
) {
    Type accTy = accType.getElementType();
    Block &body = op.getRegion().front();
    AffineMap inMap = op.getIndexingMapsArray().front();
    auto buildBody = [&](OpBuilder &b, Location l, ValueRange args) {
        Value in = args[0].getType() == accTy
                       ? args[0]
                       : arith::ExtFOp::create(b, l, accTy, args[0], nullptr).getResult();
        IRMapping map;
        map.map(body.getArgument(0), in);
        map.map(body.getArgument(1), args[1]);
        SmallVector<Value> operands;
        for (Value v : combine->getOperands())
            operands.push_back(map.lookup(v));
        OperationState st(
            combine->getLoc(), combine->getName().getStringRef(), operands, {accTy},
            combine->getAttrs()
        );
        linalg::YieldOp::create(b, l, b.create(st)->getResult(0));
    };
    return linalg::GenericOp::create(
        rewriter, loc, TypeRange{accType}, op.getInputs(), ValueRange{init},
        ArrayRef<AffineMap>{inMap, reducedOutMap}, op.getIteratorTypesArray(), buildBody
    );
}

} // namespace

// A keepdims reduction (e.g. an SE-block global-average-pool) has constant result positions in its
// output map, e.g. (d0,d1,d2,d3) -> (d0,d1,0,0). That is not a projected permutation, so upstream's
// linalg TilingInterface refuses to tile it, and tile-and-fuse then aborts at fuseControlMax*. The
// interface is registered by upstream IREE before the plugin loads and cannot be overridden, so
// rewrite the op into a non-keepdims reduction (a projected permutation) plus a tensor.expand_shape
// back to the keepdims shape. Scoped to fuse-group members: a standalone keepdims reduction is
// never tiled, so leave its accumulation order untouched.
linalg::GenericOp rewriteKeepdimsFuseGroupReduction(
    IRRewriter &rewriter, linalg::GenericOp op, SmallVectorImpl<Operation *> &replacementOps
) {
    if (!isMarkedFuseGroup(op))
        return nullptr;
    Operation *combine = matchSingleCombineReduction(op);
    if (!combine)
        return nullptr;

    auto outType = dyn_cast<RankedTensorType>(op.getOutputs()[0].getType());
    if (!outType)
        return nullptr;
    AffineMap outMap = op.getIndexingMapsArray().back();
    SmallVector<int64_t> keptPos;
    SmallVector<AffineExpr> keptExprs;
    if (failed(splitKeepdimsOutputMap(outMap, outType, keptPos, keptExprs)))
        return nullptr;

    Location loc = op.getLoc();
    rewriter.setInsertionPoint(op);

    SmallVector<int64_t> reducedShape;
    for (int64_t p : keptPos)
        reducedShape.push_back(outType.getDimSize(p));
    Type elemTy = outType.getElementType();
    auto reducedType = RankedTensorType::get(reducedShape, elemTy);
    AffineMap reducedOutMap =
        AffineMap::get(outMap.getNumDims(), 0, keptExprs, rewriter.getContext());
    SmallVector<ReassociationIndices> reassoc = keepdimsReassociation(keptPos, outType.getRank());

    // Tiling changes the order and grouping of the sum. bf16 cannot accumulate thousands of values
    // (summing 6400 values at magnitude ~6400 has an ulp of ~32 -> ~70% error), so accumulate
    // narrow floats in f32 and truncate back; f32/f64/int already accumulate at full width.
    Type accTy = isa<FloatType>(elemTy) && elemTy.getIntOrFloatBitWidth() < 32
                     ? rewriter.getF32Type()
                     : elemTy;
    auto accType = RankedTensorType::get(reducedShape, accTy);

    SmallVector<Operation *> newOps;
    // Widening the init (rather than seeding zero) preserves its value: 0 for a sum, -inf for a
    // max.
    Value init =
        tensor::CollapseShapeOp::create(rewriter, loc, reducedType, op.getOutputs()[0], reassoc);
    newOps.push_back(init.getDefiningOp());
    if (accTy != elemTy) {
        auto initW = createTileableCast(rewriter, loc, init, accType);
        newOps.push_back(initW);
        init = initW.getResult(0);
    }

    linalg::GenericOp reduceOp =
        createReducedReduction(rewriter, loc, op, combine, init, accType, reducedOutMap);
    newOps.push_back(reduceOp);
    Value reduceResult = reduceOp.getResult(0);

    if (accTy != elemTy) {
        auto truncOp = createTileableCast(rewriter, loc, reduceResult, reducedType);
        newOps.push_back(truncOp);
        reduceResult = truncOp.getResult(0);
    }

    auto expanded = tensor::ExpandShapeOp::create(rewriter, loc, outType, reduceResult, reassoc);
    newOps.push_back(expanded);

    // Every new op keeps the group markers so the group still tiles as one unit
    // (isFuseGroupOutput walks def-use chains looking for members).
    if (Attribute fg = op->getAttr(TORQ_FUSE_GROUP))
        for (Operation *nop : newOps)
            nop->setAttr(TORQ_FUSE_GROUP, fg);
    if (Attribute fgId = op->getAttr(TORQ_FUSE_GROUP_ID))
        reduceOp->setAttr(TORQ_FUSE_GROUP_ID, fgId);

    rewriter.replaceOp(op, expanded.getResult());
    replacementOps.append(newOps.begin(), newOps.end());
    return reduceOp;
}

linalg::GenericOp rewriteKeepdimsFuseGroupReduction(IRRewriter &rewriter, linalg::GenericOp op) {
    SmallVector<Operation *> replacementOps;
    return rewriteKeepdimsFuseGroupReduction(rewriter, op, replacementOps);
}

// Only groups that don't fit (their output op landed in orderTi) are about to be tiled, so only
// those need their keepdims reductions rewritten; groups that fit keep their accumulation
// order.
static void rewriteKeepdimsReductionsOfTiledGroups(
    ArrayRef<TilingInterface> orderTi, FunctionOpInterface funcOp,
    DenseSet<Operation *> &deferredGroupMembers
) {
    IRRewriter rewriter(funcOp.getContext());
    for (TilingInterface tiOp : orderTi) {
        Operation *outputOp = tiOp.getOperation();
        if (!isMarkedFuseGroup(outputOp))
            continue;
        // Re-walk per group: a previous rewrite may have replaced members.
        SmallVector<linalg::GenericOp> members;
        funcOp.walk([&](linalg::GenericOp genericOp) {
            if (genericOp.getOperation() != outputOp && checkShareFuseGroup(genericOp, outputOp))
                members.push_back(genericOp);
        });
        for (linalg::GenericOp genericOp : members) {
            Operation *originalOp = genericOp.getOperation();
            bool wasDeferred = deferredGroupMembers.contains(originalOp);
            SmallVector<Operation *> replacements;
            linalg::GenericOp reducedOp =
                rewriteKeepdimsFuseGroupReduction(rewriter, genericOp, replacements);
            if (!reducedOp || !wasDeferred)
                continue;

            deferredGroupMembers.erase(originalOp);
            // Only keep top-level replacement candidates. This rewrite runs before tiling, but
            // the parent check also prevents future callers from saving ops created in tile loops.
            for (Operation *replacement : replacements)
                if (replacement->getParentOp() == funcOp.getOperation() &&
                    isa<TilingInterface>(replacement))
                    deferredGroupMembers.insert(replacement);
        }
    }
}

namespace {

bool TileAndFusePass::getsMatmulTileBudget(TilingInterface tiOp) const {
    auto linalgRoot = dyn_cast<linalg::LinalgOp>(tiOp.getOperation());
    return reducedBudgets_ && linalgRoot && linalg::isaContractionOpInterface(linalgRoot);
}

bool TileAndFusePass::needsTiling(TilingInterface tiOp) {
    // Check a matmul against the budget that its tile loop gets: a matmul that fits the whole
    // LRAM but not this budget needs a tile too.
    llvm::SaveAndRestore<int> matmulBudget(
        tileBudgetPercent_,
        getsMatmulTileBudget(tiOp) ? clMatmulTileBudgetPercent.getValue() : tileBudgetPercent_
    );
    OwningOpRef<ModuleOp> moduleOp = extractOpsForMemoryCheck("check_needs_tiling", tiOp);
    llvm::FailureOr<bool> opFitsInMemory = checkModuleFitsInMemory(*moduleOp, true);
    if (failed(opFitsInMemory)) {
        tiOp->emitWarning(
            "tile-and-fuse: initial memory overflow check failed, skipping this operation."
        );
        LLVM_DEBUG(assert(false));
        return false;
    }
    return !*opFitsInMemory || pointwiseChainNeedsSpatialTile(tiOp);
}

void TileAndFusePass::runOnOperation() {
    LLVM_DEBUG(llvm::dbgs() << "Tile and Fuse - START\n");

    FunctionOpInterface funcOp = getOperation();
    moduleProbeCache_.clear();
    llvm::scope_exit clearProbeCache([&] { moduleProbeCache_.clear(); });

    // The smaller budgets leave LRAM free to load the next weights while a tile computes.
    // That pays only when the weights do not all fit in LRAM; otherwise they load once and
    // stay. FoldConvert sizes against the same budgets (see kPrefetchTileBudgetAttr).
    reducedBudgets_ = false;
    defaultBudgetPercent_ = -1;
    if (prefetchInputsEnabled()) {
        int64_t constantBytes = 0;
        funcOp.walk([&](arith::ConstantOp op) {
            if (auto type = dyn_cast<RankedTensorType>(op.getType()); type && type.hasStaticShape())
                constantBytes +=
                    type.getNumElements() * llvm::divideCeil(type.getElementTypeBitWidth(), 8);
        });
        reducedBudgets_ = constantBytes > static_cast<int64_t>(TorqHw::get().getLramSize());
    }
    // A budget of 100 or more is the whole LRAM (-1): it needs no probe pipelines of its
    // own and no attribute on the function.
    if (reducedBudgets_ && clPrefetchTileBudgetPercent < 100) {
        defaultBudgetPercent_ = clPrefetchTileBudgetPercent;
        funcOp->setAttr(
            kPrefetchTileBudgetAttr,
            IntegerAttr::get(IntegerType::get(funcOp.getContext(), 64), defaultBudgetPercent_)
        );
    }
    tileBudgetPercent_ = defaultBudgetPercent_;
    llvm::scope_exit resetDefaultBudget([&] { tileBudgetPercent_ = -1; });

    // Reduction split phase: K-chunk LRAM-oversized matmuls before the parallel
    // fit. The split is unrolled (no scf.for), so the fit-check below stays
    // loop-free. Matmuls that cannot be K-split are marked for Host execution.
    if (auto func = dyn_cast<func::FuncOp>(funcOp.getOperation()))
        splitOversizedMatmulsAlongK(func);

    // Walk on all the TilingInterface ops in the function, in reverse order of
    // appearance. This guarantees that when we tile an op, we have already
    // considered all its users.
    // NB: Since tileAndFuse mutates the IR, we can't call it directly from the
    // walk. We first construct a queue, and than iterate over it.
    SmallVector<TilingInterface> orderTi;
    DenseSet<Operation *> deferredGroupMembers;
    funcOp.walk<WalkOrder::PostOrder, ReverseIterator>([&](TilingInterface tiOp) {
        // The reduction pass has already selected these tiles. The fit probe extracts loop-free
        // IR, so probing them again would also lose values captured from outside the loop.
        for (Operation *parent = tiOp->getParentOp(); parent; parent = parent->getParentOp())
            if (parent->hasAttr(TORQ_REDUCTION_TILING_LOOP))
                return;

        // Ops assigned to a non-NPU executor (e.g. Host) don't run on the NPU,
        // so LRAM fit is meaningless for them: skip both the fit check and
        // tiling. Unassigned ops (no attr) default to the NPU path.
        if (getTargetExecutor(tiOp) == torq_hl::Executor::Host)
            return;

        // For pattern-fuse-groups, we only tile from the bottom most op, to make
        // sure the whole group is tiled together.
        if (isMarkedFuseGroup(tiOp) && !isFuseGroupOutput(tiOp)) {
            // Group tiling may leave the original producer live for a side user.
            // Remember only original top-level members, never newly created tiles.
            if (tiOp->getParentOp() == funcOp.getOperation() &&
                !isa<tensor::ConcatOp>(tiOp.getOperation()))
                deferredGroupMembers.insert(tiOp.getOperation());
            return;
        }

        // tensor.concat cannot be sliced by T&F (getIterationDomainTileFromResultTile
        // fails). Leave it full-size; KeepConcatInLram pins it only when it fits.
        if (isa<tensor::ConcatOp>(tiOp.getOperation()))
            return;

        // Check if tiOp already fits in memory. An op whose weights another export tiled is
        // tiled the same way even if it fits.
        if (hasSharedWeightTile(tiOp) || needsTiling(tiOp))
            orderTi.push_back(tiOp);
    });

    LLVM_DEBUG({
        llvm::dbgs() << "Order of TI ops to be tiled:\n";
        for (TilingInterface tiOp : orderTi)
            llvm::dbgs() << "  " << tiOp.getOperation()->getName() << "\n";
    });
    untiledTiledOps_.reserve(orderTi.size());

    // Each residual member is checked at most once, after group cleanup exposes
    // it. Further rounds only handle original members exposed by that round.
    while (!orderTi.empty()) {
        DenseSet<TilingInterface> toTileOps(orderTi.begin(), orderTi.end());
        rewriteKeepdimsReductionsOfTiledGroups(orderTi, funcOp, deferredGroupMembers);
        // Top-level producers of the ops erased in this round: only their chains can have
        // become dead here.
        SetVector<Operation *> releasedProducers;
        auto releaseProducers = [&](Operation *erased) {
            erased->walk([&](Operation *nested) {
                for (Value operand : nested->getOperands()) {
                    Operation *producer = operand.getDefiningOp();
                    if (producer && producer->getParentOp() == funcOp.getOperation())
                        releasedProducers.insert(producer);
                }
            });
        };

        for (auto [count, tiOp] : llvm::enumerate(orderTi)) {
            LLVM_DEBUG({
                if (orderTi.size() > 50)
                    llvm::dbgs() << "Processing TI op: " << count << "/" << orderTi.size() << "\n";
            });

            if (!tiOp->use_empty())
                tileAndFuse(tiOp, toTileOps);

            if (tiOp->use_empty()) {
                if (auto fuseGroup = isFuseGroupOutput(tiOp)) {
                    removeFuseGroupMarkingBackwards(tiOp, *fuseGroup);
                }

                releasedProducers.remove(tiOp.getOperation());
                releaseProducers(tiOp);
                tiOp->erase();
            }
        }

        orderTi.clear();
        if (deferredGroupMembers.empty())
            break;
        // Erase the chains left dead by this round before probing residual producers. A dead
        // reshape still counts as a use of its producer: probing that producer first would
        // compile an otherwise unused full-size dequantization on CSS. Ops that were dead
        // before the pass ran are left alone.
        while (!releasedProducers.empty()) {
            Operation *op = releasedProducers.pop_back_val();
            if (!isOpTriviallyDead(op))
                continue;
            if (auto fuseGroup = isFuseGroupOutput(op))
                removeFuseGroupMarkingBackwards(op, *fuseGroup);
            deferredGroupMembers.erase(op);
            releaseProducers(op);
            op->erase();
        }
        funcOp.walk<WalkOrder::PostOrder, ReverseIterator>([&](TilingInterface tiOp) {
            if (tiOp->getParentOp() != funcOp.getOperation() ||
                !deferredGroupMembers.contains(tiOp.getOperation()) ||
                (isMarkedFuseGroup(tiOp) && !isFuseGroupOutput(tiOp)))
                return;
            deferredGroupMembers.erase(tiOp.getOperation());
            // Queue dead originals too: erasing them releases their producers
            // and removes any remaining group markings in the normal cleanup.
            if (tiOp->use_empty() || hasSharedWeightTile(tiOp) || needsTiling(tiOp))
                orderTi.push_back(tiOp);
        });
    }

    LLVM_DEBUG(llvm::dbgs() << "Tile and Fuse - DONE\n");
}

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createTileAndFusePass(int64_t sliceCount, SharedWeightTiles *sharedWeightTiles) {
    return std::make_unique<TileAndFusePass>(TileAndFuseOptions{sliceCount}, sharedWeightTiles);
}

} // namespace mlir::syna::torq

// A quick explanation for the optimizations in TileAndFusePass::searchTileSizeForDim
//
// Explaining why `maxFactor = div_ceil(iterDomainSize, div_ceil(iterDomainSize, midFactor))` is
// safe.
//
// We need to show:
// 1. That the new maxFactor results in the same tile size as midFactor, which
//    we already checked and found to fit in memory.
//    That is, we need to show `div_ceil(iterDomainSize, maxFactor) == div_ceil(iterDomainSize,
//    midFactor)`, where maxFactor is the double div_ceil.
//
// 2. And, `maxFactor <= midFactor`, so the binary search will converge (and
//    because in most cases the inequality is actually strict, we get a faster
//    convergence, but we don't show this here).
//
// From here on everything is in math semantics. In particular "/" means
// division over real numbers (i.e. no rounding), and "=" means equality (not assignment).
//
// Lemma: for every natural numbers a,b,c,d, if ceil(a / b) = c and ceil(a / c) = d then d <= b
// Proof: a / b <= ceil(a / b) = c  ==>  a <= c*b
//        d = ceil(a / c) <= ceil(c*b / c) = b  ==>  d <= b
//
// To prove 1 and 2 above, we first rewrite things like this:
//   midSize = ceil(iterDomainSize / midFactor)
//   maxFactor = ceil(iterDomainSize / midSize)
//   maxSize = ceil(iterDomainSize / maxFactor)
//
// The proof of 2 is immediate from the lemma, where a=iterDomainSize, b=midFactor, c=midSize, and
// d=maxFactor.
//
// To prove 1 we need to show midSize == maxSize, which we will do by showing midSize <= maxSize,
// and midSize >= maxSize. The latter is just another application of the lemma where
// a=iterDomainSize, b=midSize, c=maxFactor, and d=maxSize. And the former:
//   maxFactor <= midFactor  ==>  ceil(iterDomainSize / maxFactor) >= ceil(iterDomainSize /
//   midFactor)  ==>  maxSize >= midSize

// Explaining why `minFactor = div_ceil(iterDomainSize, div_ceil(iterDomainSize, midFactor) - 1) -1`
// is safe.
//
// From here on everything is in math semantics.
//
// We rewrite things like this:
//   midSize = ceil(iterDomainSize / midFactor)
//   midSize' = ceil(iterDomainSize / midFactor) - 1
//   minFactor = ceil(iterDomainSize / midSize') - 1
//   minSize = ceil(iterDomainSize / minFactor)
//   Note that: minSize - 1 = ceil(iterDomainSize / minFactor) - 1
//
// We need to show:
// 1. midSize = minSize
// 2. midFactor <= minFactor
//
// Lemma: for every natural numbers a,b,c,d, if ceil(a / b) - 1 = c, and ceil(a / c) - 1 = d, then d
// >= b Proof: a / b + 1 - 1 > ceil(a / b) - 1 = c  ==>  a > b*c
//        d = ceil(a / c) - 1 > ceil(b*c / c) - 1 = b - 1  ==> d >= b
//
// The proof of 2 is immediate from the lemma.
//
// To prove 1 we need to show midSize == minSize, which we will do by showing minSize >= midSize,
// and minSize <= midSize. An application of the lemma gives us:
//   minSize - 1 >= midSize'  ==>  minSize - 1 >= midSize - 1  ==>  minSize >= midSize.
// And:
//   minFactor >= midFactor  ==>  ceil(iterDomainSize / minFactor) <= ceil(iterDomainSize /
//   midFactor)  ==>  minSize <= midSize
