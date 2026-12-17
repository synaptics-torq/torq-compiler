// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

// Software pipelining for the NSS control stream: overlap DMA with slice compute and
// run independent programs on the slices of the target at once.
//
// The stream is in order: start_program is asynchronous (the slice computes while the
// stream goes on), wait_program blocks, and loads and stores block on the one DMA
// engine. The block becomes a dependency graph (StreamGraph): SSA, start_program ->
// wait_program, and every pair of LRAM or XRAM accesses to overlapping bytes with one
// write (a program holds its buffers until its wait). listSchedule then reissues it
// in order on a simulated clock: a free slice takes the oldest ready program, the DMA
// engine takes the ready load or store that is needed first (a load by the first
// program that uses it) if it would start before a running program ends, and
// otherwise the stream waits for the program that ends first. LRAM
// is tracked with the allocator's address-space policy; loads for programs further
// ahead may only fill part of it and must leave room for the largest program before
// their consumer.
//
// A schedule the real allocator places without swaps is kept. If none does (the
// input order itself is over LRAM), every schedule is priced after allocation, swaps
// included, and the fastest is kept if it beats the input order. The input order is
// priced as it is, with the PrefetchConstantLoads moves, and with staggered slice waits:
// each slice program waited for only when its slice is needed again
// (staggerSliceWaits), so the slices of consecutive tiles overlap. A schedule that needs
// swaps is built again with the safe-prefetch test: a load goes early only if the rest
// of the input order, played on a copy of the LRAM addresses, still places as well.
//
// See doc/dev-manual/prefetch_list_scheduler.md.

#include "PassesDetail.h"

#include "torq/Codegen/LramAddressSpace.h"
#include "torq/Codegen/PrefetchPassUtils.h"
#include "torq/Dialect/TorqHL/TorqHLOps.h"
#include "torq/Utils/HwInfo.h"
#include "torq/Utils/TorqHw.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Interfaces/FunctionInterfaces.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/DenseSet.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/SetVector.h"
#include "llvm/ADT/SmallVector.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/Debug.h"

#include <limits>
#include <optional>
#include <set>

#define DEBUG_TYPE "torq-prefetch-inputs"

namespace mlir::syna::torq {

static llvm::cl::opt<int> clListCapPercent(
    "torq-list-cap-percent",
    llvm::cl::desc("percent of usable LRAM the list scheduler may keep live; an input order that "
                   "already fills LRAM cannot be beaten under a smaller cap"),
    llvm::cl::init(100)
);

static llvm::cl::opt<int> clListPrefetchPercent(
    "torq-list-prefetch-percent",
    llvm::cl::desc("percent of the list scheduler's cap that loads for programs beyond the next "
                   "few may use"),
    llvm::cl::init(40)
);

static llvm::cl::opt<bool> clListSafePrefetch(
    "torq-list-safe-prefetch",
    llvm::cl::desc("when a schedule needs swaps, schedule again and load a buffer early only if "
                   "the rest of the input order still gets as many LRAM addresses"),
    llvm::cl::init(true)
);

static llvm::cl::opt<bool> clStaggerSliceWaits(
    "torq-stagger-slice-waits",
    llvm::cl::desc("also price the input order with each slice program waited for only when its "
                   "slice is needed again (staggerSliceWaits), so that a slice loads and starts "
                   "its next program while the other slices still run"),
    llvm::cl::init(true)
);

static llvm::cl::opt<int> clListUrgentStarts(
    "torq-list-urgent-starts",
    llvm::cl::desc("loads for this many upcoming programs may use the full cap"), llvm::cl::init(4)
);

namespace {

torq_hl::CreateInvocationOp invocationOf(torq_hl::StartProgramOp startOp) {
    return startOp.getInvocation().getDefiningOp<torq_hl::CreateInvocationOp>();
}

enum class NodeKind : uint8_t { Pure, Load, Store, Start, Wait, Barrier };

struct ListScheduleParams {
    int64_t cap;          // live LRAM bytes the schedule may hold
    int64_t prefetchCap;  // live bytes a load for a far program may push it to
    int64_t urgentStarts; // how many upcoming programs count as near
    unsigned sliceCount;  // slices of the target that can run a program
    bool safePrefetch;    // an early load must keep the rest of the input order placeable
};

/// The block as a dependency graph. Pure ops (allocs, views, invocations, program
/// bodies, constants) are not scheduled; each is emitted just before the first
/// action that needs it, which is also where the allocator will see its buffer born.
class StreamGraph {
  public:
    StreamGraph(
        ArrayRef<Operation *> order, const llvm::DenseMap<Operation *, int64_t> &startCompute
    );

    size_t size() const { return ops_.size(); }

    SmallVector<Operation *> ops_;
    SmallVector<NodeKind> kind_;
    SmallVector<int64_t> dur_;
    SmallVector<SmallVector<unsigned>> actionPreds_; // through pure ops
    SmallVector<SmallVector<unsigned>> actionSuccs_;
    SmallVector<SmallVector<unsigned>> pureClosure_; // pure ops an action needs, sorted
    SmallVector<int> waitOf_, startOf_;
    SmallVector<int64_t> allocBytes_; // LRAM allocs with action users
    SmallVector<unsigned> allocUserCount_;
    SmallVector<SmallVector<unsigned>> userAllocs_; // action -> allocs it last-uses for
    SmallVector<SmallVector<Value>> startBuffers_;  // start -> bases of args and code
    SmallVector<Value> loadDst_;                    // load -> base of its destination
    SmallVector<int> firstConsumer_;                // load -> next start using its buffer
    Operation *terminator_ = nullptr;

  private:
    llvm::DenseMap<Operation *, unsigned> index_;
};

StreamGraph::StreamGraph(
    ArrayRef<Operation *> order, const llvm::DenseMap<Operation *, int64_t> &startCompute
) {
    for (Operation *op : order) {
        if (op->hasTrait<OpTrait::IsTerminator>()) {
            terminator_ = op;
            continue;
        }
        index_[op] = ops_.size();
        ops_.push_back(op);
    }
    size_t n = ops_.size();
    kind_.assign(n, NodeKind::Barrier);
    dur_.assign(n, 0);
    waitOf_.assign(n, -1);
    startOf_.assign(n, -1);
    allocBytes_.assign(n, 0);
    allocUserCount_.assign(n, 0);
    userAllocs_.resize(n);
    startBuffers_.resize(n);
    loadDst_.resize(n);

    llvm::DenseSet<Value> codeBuffers;
    for (Operation *op : ops_) {
        if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(op)) {
            for (Value code : startOp.getCodeSections()) {
                codeBuffers.insert(resolveMemRefBase(code));
            }
        }
    }
    auto isSlice = [](Value invocation) {
        auto type = dyn_cast<torq_hl::InvocationType>(invocation.getType());
        return type && type.getExecutor() == torq_hl::Executor::Slice;
    };
    llvm::DenseMap<Value, unsigned> startOfInvocation;
    for (unsigned i = 0; i < n; ++i) {
        Operation *op = ops_[i];
        if (isa<memref::AllocOp, arith::ConstantOp>(op) || isPureProducer(op)) {
            kind_[i] = NodeKind::Pure;
        }
        else if (auto loadOp = dyn_cast<torq_hl::LoadOp>(op)) {
            kind_[i] = NodeKind::Load;
            dur_[i] = dmaCyclesForLoad(loadOp);
            loadDst_[i] = resolveMemRefBase(loadOp.getOutput());
            // A code slot is sized for the largest program; the compiled code that
            // really moves is a few hundred bytes.
            if (codeBuffers.contains(loadDst_[i])) {
                dur_[i] = std::min<int64_t>(dur_[i], 90);
            }
        }
        else if (auto storeOp = dyn_cast<torq_hl::StoreOp>(op)) {
            kind_[i] = NodeKind::Store;
            if (auto attr = storeOp->getAttrOfType<IntegerAttr>("torq-async-duration-cycles")) {
                dur_[i] = attr.getInt();
            }
        }
        else if (auto startOp = dyn_cast<torq_hl::StartProgramOp>(op)) {
            if (isSlice(startOp.getInvocation()) &&
                startOp.getInvocation().getDefiningOp<torq_hl::CreateInvocationOp>()) {
                kind_[i] = NodeKind::Start;
                dur_[i] = startCompute.lookup(op);
                startOfInvocation[startOp.getInvocation()] = i;
                for (Value arg : startOp.getArgs()) {
                    if (isa<MemRefType>(arg.getType())) {
                        startBuffers_[i].push_back(resolveMemRefBase(arg));
                    }
                }
                for (Value code : startOp.getCodeSections()) {
                    startBuffers_[i].push_back(resolveMemRefBase(code));
                }
            }
        }
        else if (auto waitOp = dyn_cast<torq_hl::WaitProgramOp>(op)) {
            auto it = startOfInvocation.find(waitOp.getInvocation());
            if (isSlice(waitOp.getInvocation()) && it != startOfInvocation.end() &&
                waitOf_[it->second] < 0) {
                kind_[i] = NodeKind::Wait;
                waitOf_[it->second] = i;
                startOf_[i] = it->second;
            }
        }
    }
    // A start without a wait is not a program we can reason about.
    for (unsigned i = 0; i < n; ++i) {
        if (kind_[i] == NodeKind::Start && waitOf_[i] < 0) {
            kind_[i] = NodeKind::Barrier;
        }
    }

    SmallVector<llvm::SmallSetVector<unsigned, 4>> preds(n);
    // SSA
    for (unsigned i = 0; i < n; ++i) {
        ops_[i]->walk([&](Operation *nested) {
            for (Value operand : nested->getOperands()) {
                Operation *def = operand.getDefiningOp();
                if (!def) {
                    continue;
                }
                auto it = index_.find(def);
                if (it != index_.end() && it->second < i) {
                    preds[i].insert(it->second);
                }
            }
        });
    }
    for (unsigned i = 0; i < n; ++i) {
        if (kind_[i] == NodeKind::Wait) {
            preds[i].insert(startOf_[i]);
        }
    }
    // Barriers keep their place among the actions.
    int lastBarrier = -1;
    SmallVector<unsigned> sinceBarrier;
    for (unsigned i = 0; i < n; ++i) {
        if (kind_[i] == NodeKind::Pure) {
            continue;
        }
        if (kind_[i] == NodeKind::Barrier) {
            for (unsigned a : sinceBarrier) {
                preds[i].insert(a);
            }
            if (lastBarrier >= 0) {
                preds[i].insert(lastBarrier);
            }
            lastBarrier = i;
            sinceBarrier.clear();
            continue;
        }
        if (lastBarrier >= 0) {
            preds[i].insert(lastBarrier);
        }
        sinceBarrier.push_back(i);
    }
    // Memory: two accesses of overlapping ranges of one buffer, one of them a
    // write, keep their order; a program holds its buffers until its wait.
    struct Acc {
        unsigned op;
        int64_t lo, hi;
        bool write;
    };
    llvm::MapVector<Value, SmallVector<Acc>> byBase;
    auto addAcc = [&](unsigned i, Value view, bool write) {
        Extent e = extentOf(view);
        byBase[e.base].push_back({i, e.lo, e.hi, write});
    };
    for (unsigned i = 0; i < n; ++i) {
        Operation *op = ops_[i];
        if (kind_[i] == NodeKind::Load) {
            auto loadOp = cast<torq_hl::LoadOp>(op);
            addAcc(i, loadOp.getInput(), false);
            addAcc(i, loadOp.getOutput(), true);
        }
        else if (kind_[i] == NodeKind::Store) {
            auto storeOp = cast<torq_hl::StoreOp>(op);
            addAcc(i, storeOp.getInput(), false);
            addAcc(i, storeOp.getOutput(), true);
        }
        else if (kind_[i] == NodeKind::Start) {
            auto startOp = cast<torq_hl::StartProgramOp>(op);
            for (const Access &a : programAccesses(startOp)) {
                byBase[a.extent.base].push_back({i, a.extent.lo, a.extent.hi, a.write});
            }
        }
    }
    for (auto &entry : byBase) {
        SmallVector<Acc> &accs = entry.second;
        for (size_t b = 0; b < accs.size(); ++b) {
            for (size_t a = 0; a < b; ++a) {
                const Acc &x = accs[a], &y = accs[b];
                if (x.op == y.op || !(x.write || y.write) || x.lo > y.hi || y.lo > x.hi) {
                    continue;
                }
                unsigned src = x.op;
                if (kind_[src] == NodeKind::Start && static_cast<unsigned>(waitOf_[src]) < y.op) {
                    src = waitOf_[src];
                }
                if (src < y.op) {
                    preds[y.op].insert(src);
                }
            }
        }
    }

    // Backward, so a load sees the nearest start after it: a buffer that is loaded again
    // gets the program of that load, not the first program of the buffer.
    firstConsumer_.assign(n, -1);
    {
        llvm::DenseMap<Value, unsigned> nextStartOfBuffer;
        for (unsigned i = n; i-- > 0;) {
            if (kind_[i] == NodeKind::Start) {
                for (Value b : startBuffers_[i]) {
                    nextStartOfBuffer[b] = i;
                }
            }
            else if (kind_[i] == NodeKind::Load) {
                auto it = nextStartOfBuffer.find(loadDst_[i]);
                if (it != nextStartOfBuffer.end()) {
                    firstConsumer_[i] = it->second;
                }
            }
        }
    }

    // Action-level view.
    actionPreds_.resize(n);
    actionSuccs_.resize(n);
    pureClosure_.resize(n);
    SmallVector<SmallVector<unsigned>> pureActionPreds(n), purePureClosure(n);
    for (unsigned i = 0; i < n; ++i) {
        llvm::SmallSetVector<unsigned, 8> ap, pc;
        for (unsigned p : preds[i]) {
            if (kind_[p] == NodeKind::Pure) {
                ap.insert(pureActionPreds[p].begin(), pureActionPreds[p].end());
                pc.insert(purePureClosure[p].begin(), purePureClosure[p].end());
                pc.insert(p);
            }
            else {
                ap.insert(p);
            }
        }
        SmallVector<unsigned> apv(ap.begin(), ap.end()), pcv(pc.begin(), pc.end());
        llvm::sort(pcv);
        if (kind_[i] == NodeKind::Pure) {
            pureActionPreds[i] = std::move(apv);
            purePureClosure[i] = std::move(pcv);
        }
        else {
            actionPreds_[i] = std::move(apv);
            pureClosure_[i] = std::move(pcv);
        }
    }
    for (unsigned i = 0; i < n; ++i) {
        for (unsigned p : actionPreds_[i]) {
            actionSuccs_[p].push_back(i);
        }
    }

    // LRAM lifetimes: born at the alloc, dead after the last action that uses the
    // buffer (a program uses its buffers until its wait).
    llvm::DenseMap<Value, unsigned> allocOfBase;
    for (unsigned i = 0; i < n; ++i) {
        if (auto allocOp = dyn_cast<memref::AllocOp>(ops_[i])) {
            if (isLramAlloc(allocOp) && lramAllocBytes(allocOp) > 0) {
                allocOfBase[allocOp.getResult()] = i;
            }
        }
    }
    SmallVector<llvm::SmallSetVector<unsigned, 4>> users(n);
    auto use = [&](unsigned user, Value view) {
        auto it = allocOfBase.find(resolveMemRefBase(view));
        if (it != allocOfBase.end()) {
            users[it->second].insert(user);
        }
    };
    for (unsigned i = 0; i < n; ++i) {
        Operation *op = ops_[i];
        if (kind_[i] == NodeKind::Load) {
            use(i, cast<torq_hl::LoadOp>(op).getOutput());
        }
        else if (kind_[i] == NodeKind::Store) {
            use(i, cast<torq_hl::StoreOp>(op).getInput());
        }
        else if (kind_[i] == NodeKind::Start) {
            auto startOp = cast<torq_hl::StartProgramOp>(op);
            for (Value v : startOp.getArgs()) {
                if (isa<MemRefType>(v.getType())) {
                    use(waitOf_[i], v);
                }
            }
            for (Value v : startOp.getCodeSections()) {
                use(waitOf_[i], v);
            }
        }
        else if (kind_[i] == NodeKind::Barrier) {
            for (Value v : op->getOperands()) {
                if (isa<MemRefType>(v.getType())) {
                    use(i, v);
                }
            }
        }
    }
    for (auto [base, a] : allocOfBase) {
        if (users[a].empty()) {
            continue;
        }
        allocBytes_[a] = lramAllocBytes(cast<memref::AllocOp>(ops_[a]));
        allocUserCount_[a] = users[a].size();
        for (unsigned u : users[a]) {
            userAllocs_[u].push_back(a);
        }
    }
}

/// The bytes the allocator reserves for alloc `a`: its size rounded up to 8. Must match
/// LramBuffer::alignedSize in AssignAddressesPass.cpp.
int64_t alignedAllocBytes(const StreamGraph &g, unsigned a) {
    return static_cast<int64_t>(align_ceil((uint32_t)g.allocBytes_[a], 8u));
}

/// Makespan of `order` under the scheduler's own timing model (loads and stores
/// block the stream, a program runs from its start until its wait), with the
/// executor ids the IR has now. Used to price the input order.
int64_t simulateOrder(const StreamGraph &g, ArrayRef<Operation *> order) {
    llvm::DenseMap<Operation *, unsigned> idx;
    for (unsigned i = 0; i < g.size(); ++i) {
        idx[g.ops_[i]] = i;
    }
    int64_t t = 0, dmaFree = 0;
    llvm::DenseMap<Operation *, int64_t> endOfStart;
    for (Operation *op : order) {
        auto it = idx.find(op);
        if (it == idx.end()) {
            continue;
        }
        unsigned i = it->second;
        switch (g.kind_[i]) {
        case NodeKind::Load:
        case NodeKind::Store:
            t = std::max(t, dmaFree) + g.dur_[i];
            dmaFree = t;
            break;
        case NodeKind::Start:
            endOfStart[op] = t + g.dur_[i];
            t += 1;
            break;
        case NodeKind::Wait:
            t = std::max(t, endOfStart.lookup(g.ops_[g.startOf_[i]]));
            break;
        default:
            break;
        }
    }
    return std::max(t, dmaFree);
}

/// The order in which the DMA engine prefers ready transfers: a load by the next program
/// that uses it, so the next program's weights load before weights used later;
/// a store (or a load with no consumer) by its own position. Both are positions in
/// the input order.
unsigned dmaPriority(const StreamGraph &g, unsigned i) {
    if (g.kind_[i] == NodeKind::Load && g.firstConsumer_[i] >= 0) {
        return static_cast<unsigned>(g.firstConsumer_[i]);
    }
    return i;
}

/// The LRAM state of a schedule under construction that a test run of the rest of the input
/// order starts from.
struct EmittedState {
    const StreamGraph &g;
    const LramAddressSpace &space;                     // the addresses of the live buffers
    const llvm::DenseMap<unsigned, int64_t> &offsetOf; // alloc -> its address in `space`
    ArrayRef<bool> appended;                           // node -> emitted
    ArrayRef<unsigned> remainingUsers;                 // alloc -> users not emitted
    unsigned firstPending;                             // the lowest action not emitted
};

/// The programs a test run plays at most, so that its cost does not grow with the function.
constexpr unsigned kTestRunPrograms = 256;

/// A test run: plays nodes of the rest of the input order on a copy of the address space and
/// counts the bytes that get no address there.
class RestOfInputOrder {
  public:
    explicit RestOfInputOrder(const EmittedState &state) : state_(state), copy_(state.space) {}

    /// Places the buffers that node `j` creates and frees those it uses last.
    void play(unsigned j) {
        const StreamGraph &g = state_.g;
        for (unsigned p : g.pureClosure_[j]) {
            if (state_.appended[p] || copyOffset_.count(p)) {
                continue;
            }
            int64_t offset = g.allocBytes_[p] > 0 ? copy_.allocate(alignedAllocBytes(g, p)) : 0;
            copyOffset_[p] = offset;
            if (offset < 0) {
                unplaced_ += g.allocBytes_[p];
            }
            else if (g.allocBytes_[p] > 0) {
                ++held_;
            }
        }
        for (unsigned a : g.userAllocs_[j]) {
            if (state_.remainingUsers[a] != ++usesPlayed_[a]) {
                continue;
            }
            auto emitted = state_.offsetOf.find(a);
            auto played = copyOffset_.find(a);
            if (emitted != state_.offsetOf.end()) {
                copy_.release(emitted->second, alignedAllocBytes(g, a));
            }
            else if (played != copyOffset_.end() && played->second >= 0 && g.allocBytes_[a] > 0) {
                copy_.release(played->second, alignedAllocBytes(g, a));
                --held_;
            }
        }
    }

    /// Buffers this run placed and has not freed.
    int64_t held() const { return held_; }
    /// Bytes this run could not place.
    int64_t unplaced() const { return unplaced_; }

  private:
    const EmittedState &state_;
    LramAddressSpace copy_;
    llvm::DenseMap<unsigned, int64_t> copyOffset_; // -1: no address in the copy
    llvm::DenseMap<unsigned, unsigned> usesPlayed_;
    int64_t held_ = 0;
    int64_t unplaced_ = 0;
};

/// Plays `first` (unless UINT_MAX), then the nodes not emitted in input order: up to `stop`,
/// then on until no buffer placed by this run is live, but not past `limit` or kTestRunPrograms
/// programs. Returns the bytes that get no address; `last` is the last node played.
int64_t unplacedBytesOfRest(
    const EmittedState &state, unsigned first, unsigned stop, unsigned limit, unsigned &last
) {
    const StreamGraph &g = state.g;
    RestOfInputOrder run(state);
    if (first != UINT_MAX) {
        run.play(first);
    }
    last = state.firstPending;
    unsigned programs = 0;
    for (unsigned j = state.firstPending;
         j < g.size() && j <= limit && (j <= stop || run.held() > 0); ++j) {
        if (state.appended[j] || j == first || g.kind_[j] == NodeKind::Pure) {
            continue;
        }
        if (g.kind_[j] == NodeKind::Start && ++programs > kTestRunPrograms) {
            break;
        }
        run.play(j);
        last = j;
    }
    return run.unplaced();
}

/// True if load `i` now, before the program that reads its buffer, leaves no more bytes without
/// an address in the rest of the input order than not loading it now. When the rest gets every
/// address without the load, the load must keep it so: a way to finish without swaps is kept.
bool loadKeepsRestPlaceable(const EmittedState &state, unsigned i) {
    unsigned last = 0, baseLast = 0;
    int64_t withLoad = unplacedBytesOfRest(
        state, i, static_cast<unsigned>(state.g.firstConsumer_[i]),
        static_cast<unsigned>(state.g.size()), last
    );
    // withLoad == 0 passes anyway (the run without the load is >= 0); it only skips that run.
    return withLoad == 0 || withLoad <= unplacedBytesOfRest(state, UINT_MAX, last, last, baseLast);
}

/// Schedule the graph. Returns the new order of the block (terminator last) and
/// the slice of every program start.
SmallVector<Operation *> listSchedule(
    const StreamGraph &g, const ListScheduleParams &params,
    llvm::DenseMap<Operation *, unsigned> &sliceOfStart, int64_t &predictedMakespan,
    int64_t &peakLive
) {
    size_t n = g.size();
    SmallVector<bool> appended(n, false);
    SmallVector<unsigned> missing(n, 0);
    SmallVector<unsigned> remainingUsers(g.allocUserCount_.begin(), g.allocUserCount_.end());
    // Ready actions by kind, oldest first, so a step never walks the whole ready set
    // (thousands of weight loads are ready from the start on a large function).
    std::set<unsigned> readyStarts, readyWaits, readyBarriers, unstartedStarts;
    // Ready loads and stores, the one needed first first (dmaPriority, then position), so
    // the DMA candidates of a step are the transfers needed soonest.
    std::set<std::pair<unsigned, unsigned>> readyDmas;
    auto isDma = [&](unsigned i) {
        return g.kind_[i] == NodeKind::Load || g.kind_[i] == NodeKind::Store;
    };
    auto readySetOf = [&](unsigned i) -> std::set<unsigned> & {
        switch (g.kind_[i]) {
        case NodeKind::Start:
            return readyStarts;
        case NodeKind::Wait:
            return readyWaits;
        default:
            return readyBarriers;
        }
    };
    auto markReady = [&](unsigned i) {
        if (isDma(i)) {
            readyDmas.insert({dmaPriority(g, i), i});
        }
        else {
            readySetOf(i).insert(i);
        }
    };
    auto markDone = [&](unsigned i) {
        if (isDma(i)) {
            readyDmas.erase({dmaPriority(g, i), i});
        }
        else {
            readySetOf(i).erase(i);
        }
    };
    size_t actions = 0;
    for (unsigned i = 0; i < n; ++i) {
        if (g.kind_[i] == NodeKind::Pure) {
            continue;
        }
        ++actions;
        missing[i] = g.actionPreds_[i].size();
        if (missing[i] == 0) {
            markReady(i);
        }
        if (g.kind_[i] == NodeKind::Start) {
            unstartedStarts.insert(i);
        }
    }
    SmallVector<Operation *> out;
    out.reserve(n + 1);
    int64_t live = 0;
    peakLive = 0;
    int64_t t = 0, dmaFree = 0;
    const unsigned sliceCount = params.sliceCount;
    SmallVector<int64_t> sliceEnd(sliceCount, 0);
    SmallVector<int> sliceProg(sliceCount, -1);
    llvm::DenseMap<unsigned, unsigned> progSlice;
    bool noFreeSlice = false; // the schedule would start a program on a busy slice

    // Addresses, with the planner's policy, so a schedule that only fits in bytes
    // but not in contiguous ranges is not admitted.
    LramAddressSpace space(params.cap);
    llvm::DenseMap<unsigned, int64_t> offsetOf;
    // For the safe-prefetch test: the lowest action not emitted. A pure op can wait long for
    // its first user (a constant or binding at the top of the function); a test run plays it
    // with that action, so the run starts after it.
    unsigned firstPending = 0;
    auto birthBytes = [&](unsigned i) {
        int64_t bytes = 0;
        for (unsigned p : g.pureClosure_[i]) {
            if (!appended[p]) {
                bytes += g.allocBytes_[p];
            }
        }
        return bytes;
    };
    // True if every buffer `i` would create gets an address now, and the bytes
    // leave `reserve` free under `limit`.
    auto fits = [&](unsigned i, int64_t limit, int64_t reserve) {
        if (live + birthBytes(i) + reserve > limit) {
            return false;
        }
        SmallVector<std::pair<int64_t, int64_t>> trial;
        bool ok = true;
        for (unsigned p : g.pureClosure_[i]) {
            if (appended[p] || g.allocBytes_[p] == 0) {
                continue;
            }
            int64_t size = alignedAllocBytes(g, p);
            int64_t offset = space.allocate(size);
            if (offset < 0) {
                ok = false;
                break;
            }
            trial.push_back({offset, size});
        }
        for (auto [offset, size] : trial) {
            space.release(offset, size);
        }
        return ok;
    };
    auto append = [&](unsigned i) {
        for (unsigned p : g.pureClosure_[i]) {
            if (!appended[p]) {
                appended[p] = true;
                out.push_back(g.ops_[p]);
                live += g.allocBytes_[p];
                if (g.allocBytes_[p] > 0) {
                    int64_t offset = space.allocate(alignedAllocBytes(g, p));
                    if (offset >= 0) {
                        offsetOf[p] = offset;
                    }
                }
            }
        }
        peakLive = std::max(peakLive, live);
        appended[i] = true;
        out.push_back(g.ops_[i]);
        markDone(i);
        unstartedStarts.erase(i);
        for (unsigned s : g.actionSuccs_[i]) {
            if (--missing[s] == 0) {
                markReady(s);
            }
        }
        for (unsigned a : g.userAllocs_[i]) {
            if (--remainingUsers[a] == 0 && appended[a]) {
                live -= g.allocBytes_[a];
                auto it = offsetOf.find(a);
                if (it != offsetOf.end()) {
                    space.release(it->second, alignedAllocBytes(g, a));
                    offsetOf.erase(it);
                }
            }
        }
    };

    // Candidates a step looks at: the oldest ready programs, and the ready transfers
    // needed first. A slice takes the first program that fits; the DMA engine takes the
    // first transfer that fits.
    constexpr int kMaxCandidates = 32;
    size_t done = 0;
    while (done < actions) {
        // Barriers go as soon as they can.
        if (!readyBarriers.empty()) {
            append(*readyBarriers.begin());
            ++done;
            continue;
        }

        int freeSlice = -1;
        bool anyRunning = false;
        int64_t earliestEnd = std::numeric_limits<int64_t>::max();
        int earliestSlice = -1;
        for (unsigned s = 0; s < sliceCount; ++s) {
            if (sliceProg[s] < 0) {
                if (freeSlice < 0) {
                    freeSlice = s;
                }
            }
            else {
                anyRunning = true;
                if (sliceEnd[s] < earliestEnd) {
                    earliestEnd = sliceEnd[s];
                    earliestSlice = s;
                }
            }
        }

        // (1) A free slice takes the oldest ready program that fits.
        if (freeSlice >= 0) {
            unsigned start = UINT_MAX, forced = UINT_MAX;
            int examined = 0;
            for (unsigned i : readyStarts) {
                if (++examined > kMaxCandidates) {
                    break;
                }
                if (forced == UINT_MAX) {
                    forced = i;
                }
                if (fits(i, params.cap, 0)) {
                    start = i;
                    break;
                }
            }
            // Over the cap, a program waits for a running one to end, unless no wait
            // and no transfer can go first.
            if (start == UINT_MAX && (!anyRunning || (readyWaits.empty() && readyDmas.empty()))) {
                start = forced;
            }
            if (start != UINT_MAX) {
                append(start);
                ++done;
                sliceEnd[freeSlice] = t + g.dur_[start];
                sliceProg[freeSlice] = start;
                progSlice[start] = freeSlice;
                sliceOfStart[g.ops_[start]] = freeSlice;
                t += 1;
                continue;
            }
        }

        // (2) The DMA engine takes the ready transfer that fits and is needed first
        // (dmaPriority), if it would start before any running program ends. With the
        // safe-prefetch test, a load must also keep the rest of the input order placeable
        // (loadKeepsRestPlaceable). If none fits, the one needed first is the forced pick.
        llvm::DenseSet<Value> urgent;
        {
            int64_t k = 0;
            for (unsigned s : unstartedStarts) {
                if (k++ >= params.urgentStarts) {
                    break;
                }
                urgent.insert(g.startBuffers_[s].begin(), g.startBuffers_[s].end());
            }
        }
        // Largest footprint among the next upcoming programs, as a running max, so
        // each load's reserve is one lookup.
        SmallVector<std::pair<unsigned, int64_t>> upcomingMax; // (start, max so far)
        {
            int64_t runningMax = 0;
            for (unsigned s : unstartedStarts) {
                if (upcomingMax.size() >= 64) {
                    break;
                }
                runningMax = std::max(runningMax, birthBytes(s));
                upcomingMax.push_back({s, runningMax});
            }
        }
        unsigned dma = UINT_MAX;
        unsigned forcedDma = readyDmas.empty() ? UINT_MAX : readyDmas.begin()->second;
        int examinedDmas = 0;
        for (auto [priority, i] : readyDmas) {
            if (++examinedDmas > kMaxCandidates) {
                break;
            }
            int64_t limit = params.cap;
            int64_t reserve = 0;
            if (g.kind_[i] == NodeKind::Load) {
                if (!urgent.contains(g.loadDst_[i])) {
                    limit = params.prefetchCap;
                }
                // Leave room for the largest program that starts before this
                // load's consumer; the buffer stays live across all of them.
                int consumer = g.firstConsumer_[i];
                auto it = llvm::partition_point(upcomingMax, [&](const auto &e) {
                    return consumer < 0 || e.first < static_cast<unsigned>(consumer);
                });
                if (it == upcomingMax.end() && upcomingMax.size() >= 64 &&
                    (consumer < 0 || upcomingMax.back().first < static_cast<unsigned>(consumer))) {
                    reserve = params.cap; // too far ahead to reason about
                }
                else if (it != upcomingMax.begin()) {
                    reserve = std::prev(it)->second;
                }
            }
            if (g.kind_[i] == NodeKind::Store || fits(i, limit, reserve)) {
                if (params.safePrefetch && g.kind_[i] == NodeKind::Load &&
                    g.firstConsumer_[i] >= 0) {
                    while (firstPending < n &&
                           (appended[firstPending] || g.kind_[firstPending] == NodeKind::Pure)) {
                        ++firstPending;
                    }
                    EmittedState state{g, space, offsetOf, appended, remainingUsers, firstPending};
                    if (!loadKeepsRestPlaceable(state, i)) {
                        continue;
                    }
                }
                dma = i;
                break;
            }
        }
        bool issueDma = dma != UINT_MAX && (!anyRunning || std::max(t, dmaFree) <= earliestEnd);
        unsigned waitPick = UINT_MAX;
        if (!issueDma && anyRunning) {
            int w = g.waitOf_[sliceProg[earliestSlice]];
            if (readyWaits.count(w)) {
                waitPick = w;
            }
            else if (!readyWaits.empty()) {
                waitPick = *readyWaits.begin();
            }
        }
        if (!issueDma && waitPick == UINT_MAX) {
            if (dma == UINT_MAX) {
                dma = forcedDma;
            }
            issueDma = dma != UINT_MAX;
        }
        if (issueDma) {
            append(dma);
            ++done;
            t = std::max(t, dmaFree);
            dmaFree = t + g.dur_[dma];
            t = dmaFree;
            continue;
        }
        if (waitPick != UINT_MAX) {
            unsigned s = progSlice.lookup(g.startOf_[waitPick]);
            append(waitPick);
            ++done;
            t = std::max(t, sliceEnd[s]);
            sliceProg[s] = -1;
            continue;
        }
        // Nothing fits the policy: take the oldest ready action. No transfer is ready
        // here, because the forced pick takes one.
        unsigned oldest = UINT_MAX;
        for (std::set<unsigned> *set : {&readyStarts, &readyWaits}) {
            if (!set->empty()) {
                oldest = std::min(oldest, *set->begin());
            }
        }
        if (oldest == UINT_MAX) {
            break; // cannot happen on a DAG
        }
        // A program here has no free slice: step 1 starts it when one is free. It would run on
        // a busy slice, so the schedule is dropped.
        if (g.kind_[oldest] == NodeKind::Start) {
            LLVM_DEBUG(
                llvm::dbgs() << "[prefetch] no free slice for a program; schedule dropped\n"
            );
            noFreeSlice = true;
            break;
        }
        append(oldest);
        ++done;
    }
    for (unsigned i = 0; i < n; ++i) {
        if (!appended[i]) {
            out.push_back(g.ops_[i]);
        }
    }
    if (g.terminator_) {
        out.push_back(g.terminator_);
    }
    predictedMakespan = noFreeSlice ? std::numeric_limits<int64_t>::max() : std::max(t, dmaFree);
    return out;
}

/// The cycles of `outcome` for a debug log.
std::string cyclesText(const AllocOutcome &outcome) {
    return outcome.ok ? std::to_string(outcome.simulatedMakespan) : std::string("FAILED");
}

/// True if `schedule` allocates and is faster than `baseline` (or `baseline` does not allocate).
bool beatsOutcome(const AllocOutcome &schedule, const AllocOutcome &baseline) {
    return schedule.ok && (!baseline.ok || schedule.simulatedMakespan < baseline.simulatedMakespan);
}

/// The cost of the input order after allocation, as it is, with the PrefetchConstantLoads moves
/// or with staggered slice waits (staggerSliceWaits), whichever is fastest: the cost a schedule
/// has to beat.
struct InputOrderBaseline {
    AllocOutcome best;
    SmallVector<Operation *> movedOrder; // empty when the input order is kept as it is

    /// Prices the input order of `funcOp` after allocation, as it is and with the moves.
    InputOrderBaseline(
        FunctionOpInterface funcOp, ArrayRef<Operation *> inputOrder, int64_t poolSize
    )
        : best(measureRealAllocation(funcOp, poolSize)) {
        LLVM_DEBUG(llvm::dbgs() << "[prefetch] input order: " << cyclesText(best) << " cyc\n");
        AllocOutcome moved;
        SmallVector<Operation *> order = constantLoadsOrder(funcOp, &moved, poolSize);
        if (order.empty() || llvm::equal(order, inputOrder)) {
            LLVM_DEBUG(llvm::dbgs() << "[prefetch] input order: no constant-load moves\n");
        }
        else {
            LLVM_DEBUG(
                llvm::dbgs() << "[prefetch] input order with constant-load moves: "
                             << cyclesText(moved) << " cyc\n"
            );
            keepIfFaster(moved, std::move(order));
        }
        if (clStaggerSliceWaits) {
            keepStaggeredWaitsIfFaster(funcOp, inputOrder, poolSize);
        }
    }

  private:
    void keepIfFaster(const AllocOutcome &outcome, SmallVector<Operation *> order) {
        if (beatsOutcome(outcome, best)) {
            best = outcome;
            movedOrder = std::move(order);
        }
    }

    /// Prices the input order with staggered slice waits; puts the input order back.
    void keepStaggeredWaitsIfFaster(
        FunctionOpInterface funcOp, ArrayRef<Operation *> inputOrder, int64_t poolSize
    ) {
        Block &block = funcOp.getFunctionBody().front();
        if (!staggerSliceWaits(block, poolSize - HwInfo::nss_max_program_size * 2)) {
            return;
        }
        SmallVector<Operation *> order =
            llvm::map_to_vector(block, [](Operation &op) { return &op; });
        AllocOutcome staggered = measureRealAllocation(funcOp, poolSize);
        applyOrderToBlock(inputOrder);
        LLVM_DEBUG(
            llvm::dbgs() << "[prefetch] input order with staggered slice waits: "
                         << cyclesText(staggered) << " cyc\n"
        );
        keepIfFaster(staggered, std::move(order));
    }
};

/// A list schedule whose prediction beats the input order.
struct ScheduleCandidate {
    int64_t capPercent = 0;
    SmallVector<Operation *> order;
    llvm::DenseMap<Operation *, unsigned> sliceOfStart;
    int64_t predicted = 0;
    int64_t peak = 0;
    bool needsSwaps = false; // after allocation, set when it is priced
};

bool sameSchedule(const ScheduleCandidate &a, const ScheduleCandidate &b) {
    return a.order == b.order && a.sliceOfStart == b.sliceOfStart;
}

/// Runs listSchedule for `capPercent` of the `usable` LRAM and returns the schedule when it
/// has all `numOps` ops of the block and a prediction below `inputBar`. A cap of no bytes
/// (e.g. 85% of --torq-list-cap-percent=1, rounded down) holds no buffer: nothing is built.
std::optional<ScheduleCandidate> buildScheduleCandidate(
    const StreamGraph &graph, size_t numOps, int64_t usable, int64_t capPercent, int64_t inputBar,
    bool safe
) {
    ListScheduleParams params;
    params.cap = usable * capPercent / 100;
    if (params.cap <= 0) {
        LLVM_DEBUG(llvm::dbgs() << "[prefetch] cap " << capPercent << "%: no LRAM; skipped\n");
        return std::nullopt;
    }
    params.prefetchCap = params.cap * clListPrefetchPercent / 100;
    params.urgentStarts = clListUrgentStarts;
    params.safePrefetch = safe;
    params.sliceCount = TorqHw::get().getSliceCount();
    ScheduleCandidate candidate;
    candidate.capPercent = capPercent;
    candidate.order =
        listSchedule(graph, params, candidate.sliceOfStart, candidate.predicted, candidate.peak);
    if (candidate.order.size() != numOps || candidate.predicted >= inputBar) {
        LLVM_DEBUG(
            llvm::dbgs() << "[prefetch] cap " << capPercent << "%" << (safe ? " safe" : "")
                         << ": predicted " << candidate.predicted << " cyc, input " << inputBar
                         << " cyc; skipped\n"
        );
        return std::nullopt;
    }
    return candidate;
}

/// Builds and prices the schedule of each cap (100%, 85% and 70% of --torq-list-cap-percent of
/// the `usable` LRAM) in turn; a smaller cap leaves the allocator more room. When a schedule
/// needs swaps, the cap is scheduled again with the safe-prefetch test (--torq-list-safe-prefetch),
/// which loads a buffer early only if the rest of the input order stays placeable. Returns the
/// first schedule that places without swaps and beats `input` after allocation (a placed schedule
/// that does not beat it is dropped), or the fastest schedule with swaps priced before it when
/// that one is faster. If none places, returns the fastest schedule with swaps that beats
/// `input`, else nothing. `price` prices a schedule after allocation and leaves
/// the input order in the block.
std::optional<ScheduleCandidate> chooseSchedule(
    const StreamGraph &graph, size_t numOps, int64_t usable, int64_t inputBar,
    const InputOrderBaseline &input, function_ref<AllocOutcome(const ScheduleCandidate &)> price
) {
    const int64_t capPercents[] = {
        clListCapPercent, clListCapPercent * 85 / 100, clListCapPercent * 70 / 100
    };
    SmallVector<ScheduleCandidate> tried;
    std::optional<ScheduleCandidate> bestSwapped;
    int64_t bestSwappedMakespan = 0;

    for (int64_t capPercent : capPercents) {
        // The schedule of the cap, then the same cap with the safe-prefetch test when that
        // schedule needs swaps.
        bool needsSwaps = false;
        for (bool safe : {false, true}) {
            if (safe && (!clListSafePrefetch || !needsSwaps)) {
                break;
            }
            std::optional<ScheduleCandidate> candidate =
                buildScheduleCandidate(graph, numOps, usable, capPercent, inputBar, safe);
            if (!candidate) {
                continue;
            }
            auto prev = llvm::find_if(tried, [&](const ScheduleCandidate &earlier) {
                return sameSchedule(earlier, *candidate);
            });
            if (prev != tried.end()) {
                LLVM_DEBUG(
                    llvm::dbgs() << "[prefetch] cap " << capPercent << "%" << (safe ? " safe" : "")
                                 << ": duplicate schedule; skipped\n"
                );
                // The safe-prefetch schedule of this cap can still differ: its test uses this cap.
                needsSwaps = prev->needsSwaps;
                continue;
            }
            AllocOutcome outcome = price(*candidate);
            LLVM_DEBUG(
                llvm::dbgs() << "[prefetch] cap " << candidate->capPercent << "%"
                             << (safe ? " safe" : "") << ": predicted " << candidate->predicted
                             << " cyc, peak " << candidate->peak << " B, "
                             << (outcome.noSwaps ? "placed" : "needs swaps")
                             << ", after allocation: " << cyclesText(outcome) << " cyc, input "
                             << cyclesText(input.best) << " cyc\n"
            );
            needsSwaps = !outcome.noSwaps;
            candidate->needsSwaps = needsSwaps;
            if (outcome.noSwaps) {
                if (beatsOutcome(outcome, input.best)) {
                    // A schedule with swaps priced before can still be faster after allocation.
                    if (bestSwapped && bestSwappedMakespan < outcome.simulatedMakespan) {
                        return bestSwapped;
                    }
                    return candidate;
                }
            }
            else if (beatsOutcome(outcome, input.best) &&
                     (!bestSwapped || outcome.simulatedMakespan < bestSwappedMakespan)) {
                bestSwapped = *candidate;
                bestSwappedMakespan = outcome.simulatedMakespan;
            }
            tried.push_back(std::move(*candidate));
        }
    }
    return bestSwapped;
}

} // namespace

class PrefetchInputsPass : public impl::PrefetchInputsBase<PrefetchInputsPass> {
  public:
    using impl::PrefetchInputsBase<PrefetchInputsPass>::PrefetchInputsBase;

    PrefetchInputsPass(const PrefetchInputsPass &pass) { this->lramSize = pass.lramSize; }

    void runOnOperation() override;
};

void PrefetchInputsPass::runOnOperation() {
    FunctionOpInterface funcOp = getOperation();
    Block &block = funcOp.getFunctionBody().front();

    // TOTAL LRAM size, not the usable budget: the allocator reserves the NSS program
    // slots itself. Falls back to full LRAM for a standalone pass run.
    int64_t poolSize =
        this->lramSize > 0 ? this->lramSize : static_cast<int64_t>(TorqHw::get().getLramSize());

    SmallVector<Operation *> originalOrder;
    for (Operation &op : block) {
        originalOrder.push_back(&op);
    }

    SmallVector<Program> programs = collectPrograms(originalOrder);
    LLVM_DEBUG(
        llvm::dbgs() << "[prefetch] " << funcOp.getName() << ": " << programs.size()
                     << " programs\n"
    );
    // A function this pass does not schedule gets the PrefetchConstantLoads moves.
    if (programs.size() < 2) {
        applyOrderToBlock(constantLoadsOrder(funcOp)); // nothing to overlap
        return;
    }

    // Compute cycles come from the slice_profiling annotations already in the IR.
    llvm::DenseMap<Operation *, int64_t> programCycles;
    if (!computeProgramCycles(funcOp, programCycles)) {
        LLVM_DEBUG(llvm::dbgs() << "[prefetch] no cost model; skipping block\n");
        applyOrderToBlock(constantLoadsOrder(funcOp));
        return;
    }
    llvm::DenseMap<Operation *, int64_t> startCompute;
    for (const Program &program : programs) {
        int64_t cycles = 0;
        if (torq_hl::ProgramOp programOp = getProgramOp(torq_hl::StartProgramOp(program.startOp))) {
            cycles = programCycles.lookup(programOp.getOperation());
        }
        torq_hl::StartProgramOp startOp = program.startOp;
        startCompute[startOp.getOperation()] = cycles;
    }

    // Executor ids as they came in, so a rejected schedule can put them back.
    llvm::DenseMap<Operation *, uint64_t> inputIds;
    for (const Program &program : programs) {
        if (auto inv = invocationOf(program.startOp)) {
            if (inv.getExecutorId()) {
                inputIds[inv.getOperation()] = inv.getExecutorId()->getZExtValue();
            }
        }
    }
    auto restoreInputIds = [&]() {
        for (auto [op, id] : inputIds) {
            cast<torq_hl::CreateInvocationOp>(op).setExecutorId(APInt(64, id));
        }
    };
    auto applyIds = [&](const llvm::DenseMap<Operation *, unsigned> &sliceOfStart) {
        for (auto [startOp, slice] : sliceOfStart) {
            if (auto inv = invocationOf(cast<torq_hl::StartProgramOp>(startOp))) {
                inv.setExecutorId(APInt(64, slice));
            }
        }
    };

    StreamGraph graph(originalOrder, startCompute);
    const int64_t inputPredicted = simulateOrder(graph, originalOrder);

    // The input order's cost after allocation, with the constant-load moves when they are
    // faster, before a schedule replaces it.
    const InputOrderBaseline input(funcOp, originalOrder, poolSize);

    // What the prediction of a schedule has to beat before the pass prices the schedule
    // after allocation: the higher of the prediction of the input order and its cost after
    // allocation. The prediction cannot see the swaps the allocator adds, so a schedule is
    // assumed to be no faster after allocation than predicted.
    const int64_t inputBar =
        input.best.ok ? std::max(inputPredicted, input.best.simulatedMakespan) : inputPredicted;
    const int64_t usable = poolSize - HwInfo::nss_max_program_size * 2;

    auto applySchedule = [&](const ScheduleCandidate &candidate) {
        applyIds(candidate.sliceOfStart);
        applyOrderToBlock(candidate.order);
    };
    auto restoreInputOrder = [&]() {
        applyOrderToBlock(originalOrder);
        restoreInputIds();
    };

    // Prices a schedule after allocation on a clone and puts the input order back.
    auto priceSchedule = [&](const ScheduleCandidate &candidate) {
        applySchedule(candidate);
        AllocOutcome outcome = measureRealAllocation(funcOp, poolSize);
        restoreInputOrder();
        return outcome;
    };
    std::optional<ScheduleCandidate> chosen =
        chooseSchedule(graph, originalOrder.size(), usable, inputBar, input, priceSchedule);
    if (chosen) {
        applySchedule(*chosen);
        return;
    }
    // No schedule wins: keep the input order, with the constant-load moves if they are faster.
    applyOrderToBlock(input.movedOrder); // empty when the input order stays as it is
}

std::unique_ptr<InterfacePass<FunctionOpInterface>> createPrefetchInputsPass(int64_t lramSize) {
    return std::make_unique<PrefetchInputsPass>(PrefetchInputsOptions{lramSize});
}

} // namespace mlir::syna::torq
