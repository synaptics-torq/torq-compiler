// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// EliminateRedundantLramLoadsPass
// -------------------------------
// After OutlineSlicePrograms each slice kernel (torq_hl.start_program) is a
// self-contained invocation whose operands are DMA-loaded into fresh LRAM
// buffers. Consecutive kernels in one region therefore re-issue a torq_hl.load
// for the SAME read-only source (a torq_hl.const, or an input subview) into a
// new buffer every time, even though a prior load already holds that value in
// LRAM. Each redundant load is an XRAM->LRAM DMA transaction.
//
// This pass performs a conservative, block-local redundant-load elimination:
// within a block, if a source memref is loaded more than once and neither the
// source's base buffer nor the reused destination buffer is written by any
// NON-load op in that block, the later loads are dropped and their consumers
// reuse the first load's LRAM buffer.
//
// Writes are detected via DestinationStyleOpInterface (DPS inits), the explicit
// torq_hl.store/host_copy outputs, MemoryEffects writes, and — for
// torq_hl.start_program — by mapping each arg to the target program's block
// argument and checking whether that argument is written inside the program
// body. Writes nested in a region-holding op (an scf.forall storing into a
// subview of an outer buffer) count as writes of that op. Anything not
// understood is treated conservatively as a write, so the transform never
// reuses a buffer whose contents may have changed.
//
// LRAM-size guard. Reusing a buffer keeps it resident from its first load
// to its last reuse instead of streaming it on demand. For a large read-only
// operand the repeated load is really the address allocator reloading from the
// original source into an otherwise-empty LRAM, so
// removing it can push the peak concurrent LRAM usage past lramSize
// and make address assignment fail. To stay safe the pass models per-block peak
// LRAM usage (buffer size over its live interval) and accepts a reuse only when
// it does not push the peak above the block's own baseline (bounded below by the
// usable LRAM size (lramSize), derived from the hardware LRAM size). See filterByLramSize.
//
// Across slice loops. Each tile of a sliced op is its own scf.forall, and the
// loads in its body are per slice: a matmul sliced along N loads one column block
// of its weight on each slice, and the next tile loads the same blocks again. The
// block-local run cannot see this: the loads are in different forall bodies. With
// RedundantLramLoadsMode::BlockAndTagSliceLoops, the run before UnrollForallLoops
// tags each load of a forall body whose source depends on the induction variable
// with the forall's id. The AcrossSliceLoops run after the unroll then reuses a
// tagged load only for a tagged load of another forall that reads the same data
// (the same view of the same buffer, compared structurally since each unrolled
// body has its own view ops). The loads of the slices of one forall are never
// merged, and untagged loads are left to the first run. It removes the tags. It
// keeps loads across slice loops only when they save at least
// kMinSliceLoopReuseSavedPercent of the function's DMA-in bytes. To leave it the LRAM
// it needs, the LRAM-size guard of the first run counts the loads it will keep as in use
// (findSliceLoopReserves): e.g. a matmul sliced along M then keeps the row halves that
// the slices reload for every column tile, rather than a weight tile from one row tile
// to the next. When these loads save less than kMinSliceLoopReuseSavedPercent, the second
// run keeps none of them, so the first run reserves nothing.

#include "PassesDetail.h"

#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/EncodingUtils.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/MemoryUtils.h"
#include "torq/Utils/TorqHw.h"

#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/Matchers.h"
#include "mlir/Interfaces/DestinationStyleOpInterface.h"
#include "mlir/Interfaces/FunctionInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"
#include "mlir/Interfaces/ViewLikeInterface.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/Support/Debug.h"

#include <algorithm>

#define DEBUG_TYPE "torq-eliminate-redundant-lram-loads"

using namespace mlir::iree_compiler;

namespace mlir::syna::torq {

namespace {

// Map a value used inside a program body back to the index of the program's
// block argument it originates from (following views). std::nullopt if it is
// not derived from a block argument of `body`.
static std::optional<unsigned> blockArgIndexOf(Value v, Block &body) {
    v = getViewBase(v);
    if (auto ba = dyn_cast<BlockArgument>(v))
        if (ba.getOwner() == &body)
            return ba.getArgNumber();
    return std::nullopt;
}

// Append the memref values a single op writes, taken from its declared memory
// effects. An op that is not understood conservatively contributes all of its
// memref operands, so a write is never missed.
static void collectWrittenValues(Operation *op, SmallVectorImpl<Value> &out) {
    if (auto eff = dyn_cast<MemoryEffectOpInterface>(op)) {
        SmallVector<MemoryEffects::EffectInstance> effects;
        eff.getEffects(effects);
        for (auto &e : effects)
            if (isa<MemoryEffects::Write>(e.getEffect()) && e.getValue())
                out.push_back(e.getValue());
        return;
    }
    for (Value o : op->getOperands())
        if (isa<MemRefType>(o.getType()))
            out.push_back(o);
}

// Indices of a program's block arguments that the program body may write.
static llvm::DenseSet<unsigned> getWrittenProgramArgs(torq_hl::ProgramOp prog) {
    llvm::DenseSet<unsigned> written;
    if (prog.getBody().empty())
        return written;
    Block &body = prog.getBody().front();

    SmallVector<Value> vals;
    body.walk([&](Operation *op) {
        vals.clear();
        collectWrittenValues(op, vals);
        for (Value v : vals)
            if (auto idx = blockArgIndexOf(v, body))
                written.insert(*idx);
    });
    return written;
}

// Append the memref values written by a single op, excluding a torq_hl.load's
// own destination (that establishes residency, it does not clobber an existing
// resident buffer). A torq_hl.start_program writes the args that map to its
// program's written block arguments.
static void appendWrites(
    Operation *op, llvm::DenseMap<Operation *, llvm::DenseSet<unsigned>> &progCache,
    SmallVectorImpl<Value> &out
) {
    if (isa<torq_hl::LoadOp>(op))
        return;
    if (auto sp = dyn_cast<torq_hl::StartProgramOp>(op)) {
        auto inv = sp.getInvocation().getDefiningOp<torq_hl::CreateInvocationOp>();
        torq_hl::ProgramOp prog =
            inv ? inv.getProgram().getDefiningOp<torq_hl::ProgramOp>() : nullptr;
        OperandRange args = sp.getArgs();
        if (!prog) { // cannot analyse: conservatively treat every arg as written
            for (Value a : args)
                out.push_back(a);
            return;
        }
        auto it = progCache.find(prog);
        if (it == progCache.end())
            it = progCache.insert({prog, getWrittenProgramArgs(prog)}).first;
        const llvm::DenseSet<unsigned> &wargs = it->second;
        for (unsigned i = 0; i < args.size(); ++i)
            if (wargs.contains(i))
                out.push_back(args[i]);
        return;
    }
    collectWrittenValues(op, out);
    // A region-holding op (scf.forall, scf.for) also writes whatever its body
    // writes, e.g. a store into a subview of a buffer defined in this block.
    for (Region &region : op->getRegions())
        for (Block &body : region)
            for (Operation &nested : body)
                appendWrites(&nested, progCache, out);
}

// Two torq_hl.load ops read identical data only if they read the SAME source
// value (same subview identity, hence same offset/strides) with the same load
// attributes. Keying residency by the source's *base* buffer would wrongly merge
// distinct subviews of one binding (different offsets = different data).
static bool sameLoadShape(torq_hl::LoadOp a, torq_hl::LoadOp b) {
    return a.getElementSizeBytes() == b.getElementSizeBytes() &&
           a.getInputStridesBytes() == b.getInputStridesBytes() && a.getShape() == b.getShape() &&
           a.getUnsafe() == b.getUnsafe();
}

// The id of the scf.forall a load was in before UnrollForallLoops (see the file comment).
static constexpr llvm::StringLiteral kSliceLoopAttr = "torq.slice_loop_id";

static std::optional<int64_t> getSliceLoopId(torq_hl::LoadOp load) {
    if (auto id = load->getAttrOfType<IntegerAttr>(kSliceLoopAttr))
        return id.getInt();
    return std::nullopt;
}

// True when `v` is computed from `iv` by ops of `body` (view and index arithmetic).
static bool dependsOn(Value v, Value iv, Block *body, int depth = 0) {
    if (v == iv)
        return true;
    Operation *def = v.getDefiningOp();
    if (!def || def->getBlock() != body || depth > 16)
        return false;
    return llvm::any_of(def->getOperands(), [&](Value operand) {
        return dependsOn(operand, iv, body, depth + 1);
    });
}

// Tag the loads of each scf.forall body whose source depends on the induction variable.
static void tagSliceLoopLoads(FunctionOpInterface funcOp) {
    int64_t nextId = 0;
    funcOp->walk([&](scf::ForallOp forallOp) {
        if (forallOp.getRank() != 1)
            return;
        Block *body = forallOp.getBody();
        Value iv = forallOp.getInductionVar(0);
        IntegerAttr id = IntegerAttr::get(IntegerType::get(funcOp->getContext(), 64), nextId++);
        for (auto load : body->getOps<torq_hl::LoadOp>())
            if (dependsOn(load.getInput(), iv, body))
                load->setAttr(kSliceLoopAttr, id);
    });
}

// True when `a` and `b` are the same value, or are computed by equivalent pure ops (views,
// index arithmetic, constants) from the same values.
// With `ivs`, the first induction variable in `a` stands for the second one in `b`.
static bool sameSource(Value a, Value b, std::pair<Value, Value> ivs = {}, int depth = 0) {
    if (a == b || (ivs.first && a == ivs.first && b == ivs.second))
        return true;
    Operation *defA = a.getDefiningOp();
    Operation *defB = b.getDefiningOp();
    if (!defA || !defB || depth > 16 ||
        cast<OpResult>(a).getResultNumber() != cast<OpResult>(b).getResultNumber())
        return false;
    Attribute constA, constB;
    if (matchPattern(a, m_Constant(&constA)) && matchPattern(b, m_Constant(&constB)))
        return constA == constB;
    if (!isPure(defA))
        return false;
    return OperationEquivalence::isEquivalentTo(
        defA, defB, [&](Value x, Value y) { return success(sameSource(x, y, ivs, depth + 1)); },
        /*markEquivalent=*/nullptr, OperationEquivalence::IgnoreLocations
    );
}

// The loads of the body of `loop` that depend on its induction variable (see tagSliceLoopLoads).
static SmallVector<torq_hl::LoadOp> perSliceLoads(scf::ForallOp loop) {
    Block *body = loop.getBody();
    Value iv = loop.getInductionVar(0);
    return llvm::filter_to_vector(body->getOps<torq_hl::LoadOp>(), [&](torq_hl::LoadOp load) {
        return dependsOn(load.getInput(), iv, body);
    });
}

// The bytes a load moves.
static int64_t loadBytes(torq_hl::LoadOp load) {
    int64_t bytes = load.getElementSizeBytes();
    for (int64_t size : load.getShape())
        bytes *= size;
    return bytes;
}

// The DMA-in bytes of `funcOp`. The loads of slice program code are left out: they still have
// their reserved size here, which torq-size-slice-code-sections later shrinks to the compiled
// code's.
static int64_t dmaInBytes(FunctionOpInterface funcOp) {
    int64_t total = 0;
    funcOp->walk([&](torq_hl::LoadOp load) {
        if (!getViewBase(load.getInput()).getDefiningOp<torq_hl::CreateInvocationOp>())
            total += loadBytes(load);
    });
    return total;
}

// LRAM that the AcrossSliceLoops run will need: `bytes` kept from slice loop `from` to `to`,
// which then doesn't load `savedBytes`.
struct SliceLoopReserve {
    Operation *from;
    Operation *to;
    int64_t bytes = 0;
    int64_t savedBytes = 0;
};

// The per-slice loads of `loop` that read, on each slice, the same data as one of `earlier`:
// after the unroll, the AcrossSliceLoops run can keep them from `earlier` on.
static SliceLoopReserve repeatedLoads(scf::ForallOp loop, scf::ForallOp earlier) {
    SliceLoopReserve reserve{earlier, loop};
    if (loop.getStaticLowerBound() != earlier.getStaticLowerBound() ||
        loop.getStaticUpperBound() != earlier.getStaticUpperBound() ||
        loop.getStaticStep() != earlier.getStaticStep())
        return reserve;
    std::pair<Value, Value> ivs{loop.getInductionVar(0), earlier.getInductionVar(0)};
    SmallVector<torq_hl::LoadOp> earlierLoads = perSliceLoads(earlier);
    int64_t tripCount =
        (loop.getStaticUpperBound()[0] - loop.getStaticLowerBound()[0]) / loop.getStaticStep()[0];
    for (torq_hl::LoadOp load : perSliceLoads(loop)) {
        if (llvm::any_of(earlierLoads, [&](torq_hl::LoadOp other) {
                return load.getOutput().getType() == other.getOutput().getType() &&
                       sameLoadShape(load, other) &&
                       sameSource(load.getInput(), other.getInput(), ivs);
            })) {
            reserve.bytes +=
                tripCount * getEncodedTotalSizeBytes(cast<MemRefType>(load.getOutput().getType()));
            reserve.savedBytes += tripCount * loadBytes(load);
        }
    }
    return reserve;
}

// The LRAM to reserve in `block` for the loads the AcrossSliceLoops run will keep: for each slice
// loop, the per-slice loads that repeat those of one of the few slice loops before it, from that
// loop on.
static SmallVector<SliceLoopReserve> findSliceLoopReserves(Block &block) {
    constexpr size_t kMaxCompared = 4;
    SmallVector<scf::ForallOp> previous;
    SmallVector<SliceLoopReserve> reserves;
    for (auto forallOp : block.getOps<scf::ForallOp>()) {
        if (forallOp.getRank() != 1 || perSliceLoads(forallOp).empty())
            continue;
        for (scf::ForallOp earlier : llvm::reverse(ArrayRef(previous).take_back(kMaxCompared))) {
            SliceLoopReserve reserve = repeatedLoads(forallOp, earlier);
            if (reserve.bytes) {
                reserves.push_back(reserve);
                break;
            }
        }
        previous.push_back(forallOp);
    }
    return reserves;
}

// The reserves of each of `blocks` (findSliceLoopReserves), or none when the loads they keep save
// less than kMinSliceLoopReuseSavedPercent of the DMA-in bytes of `funcOp`: the AcrossSliceLoops
// run then keeps no load (sliceLoopReusesWorthIt), and the reserved LRAM would be lost.
static SmallVector<SmallVector<SliceLoopReserve>>
findSliceLoopReservesWorthIt(FunctionOpInterface funcOp, ArrayRef<Block *> blocks) {
    SmallVector<SmallVector<SliceLoopReserve>> reserves;
    int64_t saved = 0;
    for (Block *block : blocks) {
        reserves.push_back(findSliceLoopReserves(*block));
        for (const SliceLoopReserve &reserve : reserves.back())
            saved += reserve.savedBytes;
    }
    int64_t total = dmaInBytes(funcOp);
    LLVM_DEBUG(
        llvm::dbgs() << "EliminateRedundantLramLoads: slice loop reserves would save " << saved
                     << " of " << total << " DMA-in bytes\n"
    );
    if (saved * 100 < kMinSliceLoopReuseSavedPercent * total)
        for (SmallVector<SliceLoopReserve> &blockReserves : reserves)
            blockReserves.clear();
    return reserves;
}

// A candidate reuse: `load`'s destination `dst` can be replaced by the already
// resident buffer `keep` (both hold identical data). Recorded during the
// correctness scan and applied later, after the lramSize filter.
struct ReuseCandidate {
    torq_hl::LoadOp load;
    Value keep;
    Value dst;
};

// The LRAM-size guard of one block (see filterByLramSize).
struct LramGuard {
    int64_t lramSize;                    // the usable LRAM; non-positive: no guard
    ArrayRef<SliceLoopReserve> reserves; // LRAM the AcrossSliceLoops run will need
    bool prefetchRoom = false;           // every kept buffer leaves room for the largest one
    // Set when a kept buffer leaves less than that room (prefetchRoom off).
    bool roomDiffers = false;
};

// The bytes an LRAM buffer occupies over its live interval [begin, end] in
// block-op order. Used to estimate peak concurrent LRAM usage.
struct LramInterval {
    int begin;
    int end;
    int64_t size;
};

// Last op index (in `idx`) that uses `v` or any view derived from it.
static int computeLastUseIndex(Value v, const llvm::DenseMap<Operation *, int> &idx) {
    int last = -1;
    SmallVector<Value> worklist{v};
    llvm::DenseSet<Value> seen;
    while (!worklist.empty()) {
        Value cur = worklist.pop_back_val();
        for (Operation *user : cur.getUsers()) {
            if (auto it = idx.find(user); it != idx.end())
                last = std::max(last, it->second);
            if (isa<ViewLikeOpInterface>(user))
                for (Value res : user->getResults())
                    if (seen.insert(res).second)
                        worklist.push_back(res);
        }
    }
    return last;
}

// Range-add / global-max over block op indices [0, n). Models per-index LRAM
// occupancy, where an interval [begin, end] contributes its size to every index
// it covers. The root max equals the peak a frees-first event sweep over
// [begin, +size) / [end+1, -size) computes: a buffer ending at i-1 and one
// beginning at i never coexist at the same index, so back-to-back buffers are
// not double-counted, and no sort tie-break is needed.
struct LramOccupancyTree {
    int n = 0;
    SmallVector<int64_t> maxVal; // 4n; node max including its own lazy add
    SmallVector<int64_t> lazy;   // 4n; uniform add not yet pushed to children

    void init(int n_) {
        n = n_;
        maxVal.assign(4 * n, 0);
        lazy.assign(4 * n, 0);
    }

    // Add delta to every index in [lo, hi] (inclusive). No-op if lo > hi.
    void rangeAdd(int lo, int hi, int64_t delta) {
        if (lo <= hi)
            rangeAdd(1, 0, n - 1, lo, hi, delta);
    }

    int64_t peak() const { return maxVal[1]; }

  private:
    void rangeAdd(int node, int b, int e, int lo, int hi, int64_t delta) {
        if (hi < b || e < lo)
            return;
        if (lo <= b && e <= hi) {
            maxVal[node] += delta;
            lazy[node] += delta;
            return;
        }
        int m = (b + e) / 2;
        rangeAdd(2 * node, b, m, lo, hi, delta);
        rangeAdd(2 * node + 1, m + 1, e, lo, hi, delta);
        maxVal[node] = lazy[node] + std::max(maxVal[2 * node], maxVal[2 * node + 1]);
    }
};

// From the data-flow-valid `candidates`, drop any reuse that would raise the
// block's peak LRAM usage above the ceiling max(`lramSize`, baseline peak).
// A reuse extends the resident buffer's live interval to the reuse point. Using
// the baseline peak as a floor keeps reuses the block already tolerates: a block
// whose baseline exceeds lramSize still compiles because the allocator streams
// the excess, and the extended buffer is not pinned across the spanned region so
// it stays swappable there. Large buffers whose reuse spans other large operands
// raise the peak and are left to stream (reloaded), matching the address
// allocator's own reload from the source.
// A buffer kept over the LRAM reserved for the AcrossSliceLoops run, or any kept buffer with
// `guard.prefetchRoom`, must leave room for the largest buffer of the block: the next tile's
// operand can then still be loaded while the slices compute.
static SmallVector<ReuseCandidate>
filterByLramSize(Block &block, ArrayRef<ReuseCandidate> candidates, LramGuard &guard) {
    const int64_t lramSize = guard.lramSize;
    // Index every op and collect the LRAM buffers allocated in the block.
    llvm::DenseMap<Operation *, int> idx;
    SmallVector<memref::AllocOp> lramAllocs;
    int n = 0;
    for (Operation &op : block) {
        idx[&op] = n++;
        if (auto alloc = dyn_cast<memref::AllocOp>(&op))
            if (getEncodingMemorySpace(alloc.getType()) == torq_hl::MemorySpace::Lram)
                lramAllocs.push_back(alloc);
    }

    // Baseline live interval of each LRAM buffer, mirrored in the occupancy
    // tree so each candidate's peak test is O(log n) instead of an
    // O(intervals log intervals) event re-sort.
    llvm::DenseMap<Value, LramInterval> intervals;
    LramOccupancyTree occ;
    occ.init(n);
    for (memref::AllocOp alloc : lramAllocs) {
        int begin = idx[alloc];
        int end = std::max(begin, computeLastUseIndex(alloc.getResult(), idx));
        int64_t size = getEncodedTotalSizeBytes(alloc.getType());
        intervals[alloc.getResult()] = {begin, end, size};
        occ.rangeAdd(begin, end, size);
    }
    // The buffers a slice loop body allocates are not tracked here: a reserve ends before the
    // loop that keeps it, where it would count twice in a chain of reserves.
    SmallVector<std::pair<int, int>> reserved;
    for (const SliceLoopReserve &reserve : guard.reserves) {
        reserved.push_back({idx[reserve.from], idx[reserve.to] - 1});
        occ.rangeAdd(reserved.back().first, reserved.back().second, reserve.bytes);
    }

    int64_t ceiling = std::max<int64_t>(lramSize, occ.peak());
    int64_t largest = 0;
    for (auto &entry : intervals)
        largest = std::max(largest, entry.second.size);
    auto ceilingFor = [&](int begin, int end) {
        bool leaveRoom = guard.prefetchRoom || llvm::any_of(reserved, [&](std::pair<int, int> r) {
                             return r.first <= end && begin <= r.second;
                         });
        return leaveRoom ? std::min(ceiling, lramSize - largest) : ceiling;
    };

    SmallVector<ReuseCandidate> kept;
    for (const ReuseCandidate &c : candidates) {
        auto keepIt = intervals.find(c.keep);
        auto dstIt = intervals.find(c.dst);
        if (keepIt == intervals.end() || dstIt == intervals.end()) {
            kept.push_back(c); // not LRAM-tracked: lramSize irrelevant
            continue;
        }
        LramInterval &keepInterval = keepIt->second;
        LramInterval dstInterval = dstIt->second;
        // A dst interval contained in keep's interval disappears without
        // extending keep, so the fold can only lower the peak: accept it
        // unconditionally. This is the duplicate-operand case (two loads of the
        // same source feeding one start_program), where refusing the merge
        // leaves an op that needs both copies resident at once.
        if (dstInterval.begin >= keepInterval.begin && dstInterval.end <= keepInterval.end) {
            intervals.erase(c.dst);
            occ.rangeAdd(dstInterval.begin, dstInterval.end, -dstInterval.size);
            kept.push_back(c);
            continue;
        }

        // Tentatively fold dst into keep (keep stays resident until dst's last
        // use, dst's buffer disappears); accept only if the peak stays <= ceiling.
        int oldEnd = keepInterval.end;
        keepInterval.end = std::max(oldEnd, dstInterval.end);
        intervals.erase(c.dst);
        occ.rangeAdd(oldEnd + 1, keepInterval.end, keepInterval.size);
        occ.rangeAdd(dstInterval.begin, dstInterval.end, -dstInterval.size);

        if (occ.peak() <= ceilingFor(oldEnd + 1, keepInterval.end)) {
            guard.roomDiffers |= occ.peak() > lramSize - largest;
            kept.push_back(c);
        }
        else {
            LLVM_DEBUG({
                llvm::dbgs() << "filterByLramSize: REJECT reuse of " << c.keep << " keepInterval=["
                             << keepInterval.begin << "," << oldEnd << "] dstInterval=["
                             << dstInterval.begin << "," << dstInterval.end
                             << "] peak=" << occ.peak() << " ceiling=" << ceiling << "\n";
            });
            // Revert: this buffer keeps streaming.
            occ.rangeAdd(dstInterval.begin, dstInterval.end, dstInterval.size);
            occ.rangeAdd(oldEnd + 1, keepInterval.end, -keepInterval.size);
            keepInterval.end = oldEnd;
            intervals[c.dst] = dstInterval;
        }
    }
    return kept;
}

// Apply accepted reuses: drop each redundant load, point its consumers at the
// resident buffer, and delete the now-dead destination alloc. Returns the count.
static unsigned applyReuses(ArrayRef<ReuseCandidate> candidates) {
    for (const ReuseCandidate &c : candidates) {
        torq_hl::LoadOp load = c.load;
        Value dst = c.dst;
        Operation *allocOp = dst.getDefiningOp();
        load.erase();
        dst.replaceAllUsesWith(c.keep);
        if (allocOp && isa<memref::AllocOp>(allocOp) && allocOp->use_empty())
            allocOp->erase();
    }
    return candidates.size();
}

// The load of `residents` (same source base) that `load`, tagged, can reuse: one of another
// slice loop with the same data and layout. Only the latest residents are compared, as an
// older one is rarely kept by filterByLramSize and the list can be long on big models.
static torq_hl::LoadOp
findSliceLoopResident(torq_hl::LoadOp load, ArrayRef<torq_hl::LoadOp> residents) {
    std::optional<int64_t> loopId = getSliceLoopId(load);
    if (!loopId)
        return nullptr;
    constexpr size_t kMaxCompared = 64;
    for (torq_hl::LoadOp resident : llvm::reverse(residents.take_back(kMaxCompared))) {
        if (getSliceLoopId(resident) != loopId &&
            resident.getOutput().getType() == load.getOutput().getType() &&
            sameLoadShape(load, resident) && sameSource(load.getInput(), resident.getInput()))
            return resident;
    }
    return nullptr;
}

// Order-aware, block-local redundant-load elimination.
//
// `resident` maps a source VALUE (exact subview/const identity) to the load that
// already brought it into LRAM. A later load of the SAME source value with the
// same load attributes is a reuse candidate whose consumers can share the
// resident buffer, PROVIDED:
//   1. The resident buffer's base is never written anywhere in the block
//      (whole-block check), so the value stays valid for every future reader
//      regardless of op ordering. Safe even for an in-place binding written by a
//      trailing store: the store targets the XRAM source, not the LRAM buffer.
//   2. The source's underlying buffer has not been written since residency was
//      established (forward-scan invalidation), so a reload after an in-place
//      write starts fresh instead of reusing a stale buffer.
//
// Data-flow-valid candidates are then filtered against lramSize
// (filterByLramSize) so a reuse never makes address assignment run out of
// LRAM; the caller applies the survivors (applyReuses). A non-positive `lramSize`
// disables the lramSize filter (reuse whenever data flow allows it).
//
// With `acrossSliceLoops`, only tagged loads are considered, and a load reuses an
// earlier load of another slice loop that reads the same data (see the file comment).
// The lramSize filter counts `guard.reserves` as in use (see findSliceLoopReserves).
static SmallVector<ReuseCandidate> collectReuses(
    Block &block, llvm::DenseMap<Operation *, llvm::DenseSet<unsigned>> &progCache,
    bool acrossSliceLoops, LramGuard &guard
) {
    // Whole-block set of written base buffers (used for resident-buffer safety).
    llvm::DenseSet<Value> writtenBases;
    {
        SmallVector<Value> w;
        for (Operation &op : block) {
            w.clear();
            appendWrites(&op, progCache, w);
            for (Value v : w)
                writtenBases.insert(getViewBase(v));
        }
    }

    // Phase 1: collect reuse candidates (correctness only, no IR mutation yet).
    llvm::DenseMap<Value, torq_hl::LoadOp> resident; // source value -> its load
    // Residents indexed by their source's view base so a write to a base drops
    // its residents directly. A per-write scan of every resident (re-walking
    // each one's view chain) is quadratic and hangs on heavily-tiled blocks.
    llvm::DenseMap<Value, SmallVector<Value>> residentsByBase;
    // acrossSliceLoops: the tagged loads that can be reused, by the view base of their source.
    llvm::DenseMap<Value, SmallVector<torq_hl::LoadOp>> loopResidents;
    SmallVector<ReuseCandidate> candidates;
    SmallVector<Value> writes;

    for (Operation &op : block) {
        // Invalidate residency for any source whose underlying buffer is written
        // here (the source data, or an aliasing view of it, has changed).
        writes.clear();
        appendWrites(&op, progCache, writes);
        for (Value v : writes) {
            loopResidents.erase(getViewBase(v));
            auto baseIt = residentsByBase.find(getViewBase(v));
            if (baseIt == residentsByBase.end())
                continue;
            for (Value k : baseIt->second)
                resident.erase(k);
            residentsByBase.erase(baseIt);
        }

        auto ld = dyn_cast<torq_hl::LoadOp>(&op);
        if (!ld)
            continue;

        Value src = ld.getInput();
        Value dst = ld.getOutput();

        if (acrossSliceLoops) {
            // Both the kept load and the one it replaces must fill a whole buffer that nothing
            // writes: the reuse erases the load and points the readers of its buffer to the kept
            // one.
            if (!getSliceLoopId(ld) || !dst.getDefiningOp<memref::AllocOp>() ||
                writtenBases.contains(getViewBase(dst)))
                continue;
            if (auto keep = findSliceLoopResident(ld, loopResidents[getViewBase(src)]))
                candidates.push_back({ld, keep.getOutput(), dst});
            else
                loopResidents[getViewBase(src)].push_back(ld);
            continue;
        }

        auto it = resident.find(src);
        if (it != resident.end() && it->second.getOutput().getType() == dst.getType() &&
            sameLoadShape(ld, it->second)) {
            candidates.push_back({ld, it->second.getOutput(), dst});
        }
        else if (!writtenBases.contains(getViewBase(dst))) {
            // Only anchor on a buffer that is never written.
            resident[src] = ld;
            residentsByBase[getViewBase(src)].push_back(src);
        }
    }

    // Phase 2: drop reuses that would exceed lramSize.
    if (guard.lramSize > 0 && !candidates.empty())
        candidates = filterByLramSize(block, candidates, guard);
    return candidates;
}

// Whether the loads kept across slice loops save enough of the DMA-in bytes of `funcOp`
// (dmaInBytes). Below, the saving is not worth comparing (see TORQLowerExecutableTarget) and the
// loads are left alone.
static bool
sliceLoopReusesWorthIt(FunctionOpInterface funcOp, ArrayRef<SmallVector<ReuseCandidate>> reuses) {
    int64_t saved = 0;
    for (const SmallVector<ReuseCandidate> &blockReuses : reuses)
        for (const ReuseCandidate &c : blockReuses)
            saved += loadBytes(c.load);
    int64_t total = dmaInBytes(funcOp);
    LLVM_DEBUG(
        llvm::dbgs() << "EliminateRedundantLramLoads: loads kept across slice loops save " << saved
                     << " of " << total << " DMA-in bytes\n"
    );
    return saved * 100 >= kMinSliceLoopReuseSavedPercent * total;
}

class EliminateRedundantLramLoadsPass
    : public impl::EliminateRedundantLramLoadsBase<EliminateRedundantLramLoadsPass> {
  public:
    EliminateRedundantLramLoadsPass(RedundantLramLoadsMode mode, bool prefetchRoom) {
        this->mode = mode;
        this->prefetchRoom = prefetchRoom;
    }
    EliminateRedundantLramLoadsPass(const EliminateRedundantLramLoadsPass &other) {
        this->mode = other.mode.getValue();
        this->prefetchRoom = other.prefetchRoom.getValue();
    }

    void runOnOperation() override {
        // lramSize (usable LRAM) = total LRAM minus the reserved NSS program pool,
        // matching the address allocator (AssignLramAddresses / VirtualMemory).
        int64_t lramSize =
            static_cast<int64_t>(TorqHw::get().getLramSize()) - HwInfo::nss_max_program_size * 2;

        FunctionOpInterface funcOp = getOperation();

        SmallVector<Block *> blocks;
        funcOp->walk([&](Block *b) { blocks.push_back(b); });

        llvm::DenseMap<Operation *, llvm::DenseSet<unsigned>> progCache;
        bool acrossSliceLoops = mode == RedundantLramLoadsMode::AcrossSliceLoops;
        unsigned total = 0;
        bool roomDiffers = false;
        SmallVector<SmallVector<ReuseCandidate>> sliceLoopReuses;
        SmallVector<SmallVector<SliceLoopReserve>> reserves(blocks.size());
        if (mode == RedundantLramLoadsMode::BlockAndTagSliceLoops)
            reserves = findSliceLoopReservesWorthIt(funcOp, blocks);
        for (auto [b, blockReserves] : llvm::zip_equal(blocks, reserves)) {
            LramGuard guard{lramSize, blockReserves, prefetchRoom};
            SmallVector<ReuseCandidate> reuses =
                collectReuses(*b, progCache, acrossSliceLoops, guard);
            roomDiffers |= guard.roomDiffers;
            if (acrossSliceLoops)
                sliceLoopReuses.push_back(std::move(reuses));
            else
                total += applyReuses(reuses);
        }
        if (acrossSliceLoops && sliceLoopReusesWorthIt(funcOp, sliceLoopReuses))
            for (const SmallVector<ReuseCandidate> &reuses : sliceLoopReuses)
                total += applyReuses(reuses);

        if (mode == RedundantLramLoadsMode::BlockAndTagSliceLoops)
            tagSliceLoopLoads(funcOp);
        if (roomDiffers && mode == RedundantLramLoadsMode::BlockAndTagSliceLoops)
            funcOp->setAttr(kPrefetchRoomDiffersAttr, UnitAttr::get(funcOp->getContext()));
        if (acrossSliceLoops) {
            funcOp->walk([](torq_hl::LoadOp load) { load->removeAttr(kSliceLoopAttr); });
            if (total)
                funcOp->setAttr(kSliceLoopLoadsReusedAttr, UnitAttr::get(funcOp->getContext()));
        }

        LLVM_DEBUG(llvm::dbgs() << "EliminateRedundantLramLoads: removed " << total << " loads\n");
    }
};

} // namespace

std::unique_ptr<InterfacePass<FunctionOpInterface>>
createEliminateRedundantLramLoadsPass(RedundantLramLoadsMode mode, bool prefetchRoom) {
    return std::make_unique<EliminateRedundantLramLoadsPass>(mode, prefetchRoom);
}

} // namespace mlir::syna::torq
