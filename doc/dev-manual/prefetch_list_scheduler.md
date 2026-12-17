# The prefetch list scheduler

How `PrefetchInputsPass` reorders a function's NSS stream so that DMA transfers
overlap slice compute. Everything here follows
`compiler/torq/Codegen/PrefetchInputsPass.cpp`: `StreamGraph`, `simulateOrder`,
`listSchedule` and `PrefetchInputsPass::runOnOperation`.

- [1. The problem](#1-the-problem)
- [2. The hardware model](#2-the-hardware-model)
- [3. Where the pass runs and what it sees](#3-where-the-pass-runs-and-what-it-sees)
- [4. Step 1: the dependency graph (`StreamGraph`)](#4-step-1-the-dependency-graph-streamgraph)
- [5. Step 2: the scheduling loop (`listSchedule`)](#5-step-2-the-scheduling-loop-listschedule)
- [6. Worked example 1: overlap and both slices](#6-worked-example-1-overlap-and-both-slices)
- [7. Worked example 2: the LRAM limits](#7-worked-example-2-the-lram-limits)
- [8. Step 3: choosing a schedule (`runOnOperation`)](#8-step-3-choosing-a-schedule-runonoperation)
- [9. The tile budgets](#9-the-tile-budgets)
- [10. Limits and known gaps](#10-limits-and-known-gaps)
- [11. Flags](#11-flags)

---

## 1. The problem

After lowering, a function is one long in-order **NSS control stream**:

```
load  w1          ; DMA XRAM -> LRAM, blocks the stream
start P1          ; slice runs P1, the stream goes on
wait  P1          ; blocks until P1 is done
load  w2
start P2
wait  P2
...
store out         ; DMA LRAM -> XRAM, blocks the stream
```

Written like this, the DMA engine and the slices take turns: while `P1` computes,
nothing is loading `w2`, and while `w2` loads, both slices are idle. The list
scheduler rewrites the **order** of these operations (and which slice runs each
program) so that loads, stores and compute overlap, without changing what is
computed and without exceeding LRAM.

## 2. The hardware model

```
              NSS stream (in order, one op at a time)
                 |            |             |
                 v            v             v
          +-------------+  +---------+  +---------+
          |  DMA engine |  | slice 0 |  | slice 1 |
          | (loads AND  |  +---------+  +---------+
          |  stores)    |
          +-------------+
                 \            |             /
                  +------- LRAM (512 KB) --+
```

| op | what it does to the stream | time model in the scheduler |
|---|---|---|
| `torq_hl.load` | blocks until the transfer is done | `t = max(t, dmaFree) + dur; dmaFree = t` |
| `torq_hl.store` | blocks until the transfer is done | same as a load: **one** DMA engine for both |
| `start_program` | asynchronous, the stream goes on | slice busy until `t + compute`; `t += 1` |
| `wait_program` | blocks until that program ends | `t = max(t, sliceEnd)` |

The durations come from the IR. Load cycles come from `dmaCyclesForLoad`. Store
cycles come from the `torq-async-duration-cycles` attribute, and compute cycles from
the `slice_profiling` annotations that `AnnotateDmaAndSliceCyclesPass` adds just
before this pass.

The **makespan** is `max(t, dmaFree)` after the last op. `simulateOrder` computes it
for any order with exactly these rules, and that is how the input order is priced.

## 3. Where the pass runs and what it sees

The pass runs with `--torq-prefetch-algorithm=stream-schedule` and with the default,
`auto`, which is `stream-schedule` on every chip. Use
`--torq-prefetch-algorithm=constant-loads` for the earlier default
(`torq-prefetch-constant-loads`). With `stream-schedule`, `torq-prefetch-constant-loads`
does not run in the pipeline. When this pass keeps the input order and the constant-load
moves make that order faster (section 8), the pass applies the moves itself. It runs
`torq-prefetch-constant-loads` on a clone and gives the order of the clone to the function.
The pass also applies the moves to a function that it does not schedule (fewer than two
programs, or no cycle annotations).

```
TileAndFuse -> ... -> bufferization -> slice programs outlined
  -> ConvertSliceProgramToTorqHw
  -> AnnotateDmaAndSliceCycles        (durations)
  -> PrefetchInputs   <== here (--torq-prefetch-algorithm=stream-schedule)
  -> AddDeallocation
  -> AssignLramAddresses
```

It runs **before** LRAM addresses are assigned. The buffers are still
`memref.alloc`s, so the scheduler is free to reorder. It has to predict whether the
allocator can place the new order, and it checks that by running the real allocator
on a clone (section 8).

## 4. Step 1: the dependency graph (`StreamGraph`)

Every op in the block becomes a node of one of six kinds:

| kind | ops | scheduled? |
|---|---|---|
| `Pure` | `memref.alloc`, constants, views, invocations, program bodies | no: emitted just before the first action that needs it |
| `Load` | `torq_hl.load` | yes, on the DMA engine |
| `Store` | `torq_hl.store` | yes, on the DMA engine |
| `Start` | `start_program` of a slice invocation | yes, on a slice |
| `Wait` | its matching `wait_program` | yes |
| `Barrier` | anything else (host/CSS calls, a start without a wait, ...) | yes, keeps its place |

Edges (`A -> B` means A must come first):

1. **SSA**: B uses a value A defines, including values used inside B's regions.
2. **Program**: `start P -> wait P`.
3. **Barriers**: everything since the previous barrier goes before a barrier, and a
   barrier goes before everything after it.
4. **Memory**: two accesses to overlapping byte ranges of the same buffer, at least
   one of them a write, keep their input order. This covers read-after-write,
   write-after-read and write-after-write, in LRAM and in XRAM. A program holds its
   buffers until its **wait**, so an edge out of a program starts at its wait.

```
   load w1 ---> start P1 ---> wait P1 ---+
                                          |  (P3 reads P1's output o1)
   load w3 -------------------------------+--> start P3 ---> wait P3 ---> store out
   load w2 ---> start P2 ---> wait P2
```

The graph also records, for the LRAM model:

- `allocBytes_`: the size of every LRAM buffer. It is **born** when its alloc is
  emitted, which happens just before its first user.
- `userAllocs_` / `allocUserCount_`: who uses each buffer. It **dies** after its last
  user, and for a program that is the program's **wait**.
- `startBuffers_`: the buffers each program touches. They are used to mark a load as
  "urgent" (section 5).
- `firstConsumer_`: the next program after a load that reads the load's buffer. It is
  used for the "reserve" (section 5).

## 5. Step 2: the scheduling loop (`listSchedule`)

A classic **list scheduler**: keep a set of *ready* actions (all predecessors
already emitted), and at each step pick one ready action and emit it. The policy
plays out the hardware of section 2 on a simulated clock.

### State

| | |
|---|---|
| `t` | current position of the in-order stream, in cycles |
| `dmaFree` | when the DMA engine is free |
| `sliceProg[s]`, `sliceEnd[s]` | program running on slice `s` (or none), and when it ends |
| `live` | LRAM bytes currently alive |
| `space` | an `LramAddressSpace` of `cap` bytes: real offsets, two-ended first fit |
| ready sets | `readyStarts`, `readyWaits`, `readyBarriers`, each oldest first; `readyDmas` (loads and stores), the one needed first first (rule 3) |

`LramAddressSpace` mirrors the real allocator's policy. Buffers under 8 KB go
bottom-up and larger ones top-down, so small buffers do not fragment the space the
large ones need. A buffer "fits" only if **every** buffer the action creates gets a
real contiguous range, not just if the byte total is under `cap`.

### One step: the decision order

```mermaid
flowchart TD
    A[step] --> B{barrier ready?}
    B -- yes --> B1[emit barrier]
    B -- no --> C{a slice free?}
    C -- yes --> C1{oldest ready start\nwhose buffers fit?}
    C1 -- found --> C2[start it on the first free slice\nsliceEnd = t + compute; t += 1]
    C1 -- none, and no slice running\nor no ready wait and no\nready load/store --> C3[force the oldest ready start\non the first free slice]
    C1 -- none, and a wait or a\nload/store can go first --> D
    C -- no --> D{ready load/store that fits,\nneeded first? in the safe-prefetch\nschedule a load must also pass\nthe safe-prefetch test}
    D -- found, and it can start\nbefore the first running\nprogram ends --> D1[emit it\nt = max t,dmaFree + dur]
    D -- otherwise --> E{a program running?}
    E -- yes --> E1[emit the wait of the slice\nthat ends first\nt = max t, sliceEnd; slice free]
    E -- no --> F[emit the ready load/store needed first,\nor the oldest ready wait;\na ready start here has no free slice:\ndrop the schedule]
```

In words:

1. **Barrier** ready: emit it at once.
2. **A slice is free**: take the oldest ready `start` (looking at no more than 32)
   whose new buffers all get an address under `cap`. Put it on the **first free
   slice** of the target (SL2610 has two slices, SR200 has one). If none fits, start
   the oldest one anyway when nothing else can go first: no slice is busy, or no wait
   and no transfer is ready. Thus the schedule cannot deadlock, and the program gets a
   free slice.
3. **The DMA engine**: of the 32 ready loads and stores that are **needed first**,
   take the first one that fits. A load is needed when the next program that uses
   its buffer starts (a buffer can have more than one load). A store is needed at its own position in the input order. Thus
   the weights of the next program load before the weights of a later program, also
   when the input order has them the other way, and also when more than 32 loads are
   ready. A transfer fits by these rules:
   - a **store** always fits, because it frees memory;
   - a **load** for one of the next `urgentStarts` (4) programs may use all of `cap`;
   - any other load (a *prefetch* for a program further ahead) may only fill LRAM up
     to `prefetchCap` (40% of `cap`);
   - every load also leaves a **reserve**: room for the largest program that starts
     before the load's consumer. The loaded buffer stays alive across those
     programs, so they must still fit next to it;
   - in the safe-prefetch schedule (section 8), a load must also pass the
     safe-prefetch test: the rest of the input order must still get as many LRAM
     addresses with the load as without it.

   Emit the transfer only if it can start **before the first running program ends**
   (`max(t, dmaFree) <= earliestEnd`). Otherwise the stream would sit in a
   transfer while a slice goes idle.
4. **Otherwise wait**: emit the `wait` of the slice that ends first. Its buffers are
   released, and the slice is free.
5. **Nothing applies**: emit the ready load or store that is needed first or, when
   no transfer is ready, the oldest ready action, so it always makes progress. On SR200, large weight loads
   often go out here, because they do not fit under `prefetchCap`. If that action is
   a `start`, no slice is free (rule 2 takes it when one is), and the start would run
   on a busy slice. The schedule is then dropped (its prediction is the largest value),
   and the pass keeps the input order.

Emitting an action also emits, just before it, every pure op it needs that is not
out yet: its allocs, views and invocation. That is where its buffers are **born**
(`append`). Emitting the last user of a buffer releases it from `space`.

The result is the new op order, the slice of every program (`sliceOfStart`, which
becomes the invocation's `executor_id`), the predicted makespan and the peak live
bytes.

## 6. Worked example 1: overlap and both slices

Three programs, plenty of LRAM:

| | needs | compute |
|---|---|---|
| `P1` | weights `w1` (load `L1`, 30 cycles) | 100 |
| `P2` | weights `w2` (load `L2`, 30 cycles), independent of P1 | 100 |
| `P3` | weights `w3` (load `L3`, 30 cycles) and P1's output | 100 |
| `S3` | store of P3's output, 20 cycles | |

**Input order, priced by `simulateOrder`:**

```
L1 start P1 wait P1 L2 start P2 wait P2 L3 start P3 wait P3 S3

t:   0    30        130 160        260  290        390   410
DMA  [L1]           [L2]           [L3]                [S3]
s0       [----P1----]  [----P2----]   [----P3----]
s1       (idle the whole time)
makespan 410
```

**`listSchedule`, step by step.** At the start `L1`, `L2` and `L3` are ready, and no
start is ready.

| step | t before | slices | rule | emits | t after |
|---|---|---|---|---|---|
| 1 | 0 | s0 free, s1 free | 2: no ready start. 3: L1 is urgent and fits, no program running | `L1` | 30 |
| 2 | 30 | both free | 2: P1 ready, fits | `start P1` -> **s0** (ends 130) | 31 |
| 3 | 31 | s1 free | 2: P2 not ready. 3: L2 starts at 31 <= 130 | `L2` | 61 |
| 4 | 61 | s1 free | 2: P2 ready | `start P2` -> **s1** (ends 161) | 62 |
| 5 | 62 | none free | 3: L3 starts at 62 <= 130 | `L3` | 92 |
| 6 | 92 | none free | 3: nothing ready (S3 needs P3). 4: s0 ends first | `wait P1` | 130 |
| 7 | 130 | s0 free | 2: P3 ready (L3 done, P1 done) | `start P3` -> **s0** (ends 230) | 131 |
| 8 | 131 | none free | 4: s1 ends first (161) | `wait P2` | 161 |
| 9 | 161 | s1 free | 2: nothing ready. 4: s0 running | `wait P3` | 230 |
| 10 | 230 | both free | 3: S3 ready, nothing running | `S3` | 250 |

```
new order: L1 start P1 L2 start P2 L3 wait P1 start P3 wait P2 wait P3 S3

t:   0    30 61 92     130            230   250
DMA  [L1][L2][L3]                      [S3]
s0       [-----P1-----][-----P3-----]
s1           [-----P2-----]
makespan 250   (-39%)
```

Two things happened. **L2 and L3 load while P1 computes** (rule 3), and **P2 runs on
slice 1 next to P1** (rule 2, first free slice). The memory edge `wait P1 -> start P3`
still holds, so P3 reads P1's finished output.

### The same example, picture by picture

Each step figure
has five parts:

- **The graph (left):** grey nodes are already emitted, numbered by the step that
  emitted them. Thick outlines are ready, dashed nodes are still waiting on a
  predecessor, and the orange box is the node picked in this step.
- **A. Ready queues:** every ready node sits in the FIFO queue of the resource that
  runs it: starts go to a slice, loads and stores to the DMA engine, and waits block
  the stream. The start and wait queues are oldest first, by input order. The DMA
  queue is in the order of need (rule 3). Under the queues: which node
  leaves (the one emitted), and which nodes join because the emitted node was their
  last missing predecessor.
- **B. Decision:** the five rules of section 5, checked top to bottom. The first rule
  that applies picks the node from the head of its queue. Every rule above it is
  marked *skip* with the reason, and every rule below is *not reached*.
- **Simulated hardware:** the DMA engine and both slices, up to the current clock
  (orange line).
- **The new order** built so far.

**Where does it start?** At the **top** of the graph. The scheduler walks forward in
time, not backwards from the result. At `t = 0` the only ready nodes are the
*sources*, the nodes with no predecessors: here the three loads. A node becomes ready
the moment its last predecessor is emitted. Among ready nodes, the rules of section 5
decide. Among starts and among waits, the oldest one in the input order goes first;
among loads and stores, the one needed first (rule 3).

**Step 0: the IR becomes a graph.** Each NSS op is a node. Its kind decides which
resource runs it (DMA engine or slice). Edges are the orderings that must be kept.

![IR to DAG](../images/list-scheduler/00-ir-to-dag.svg)

**Step 1:** no program is ready yet, so the DMA engine takes the ready load needed
first: L1, for P1.

![step 1](../images/list-scheduler/01-step.svg)

**Step 2:** P1's input is in, so P1 starts on the first free slice, slice 0. `start`
does not block, and the stream moves on at `t + 1`.

![step 2](../images/list-scheduler/02-step.svg)

**Step 3:** P2 is not ready, but L2 can start before P1 ends. This is the overlap:
w2 loads while P1 computes.

![step 3](../images/list-scheduler/03-step.svg)

**Step 4:** P2 is ready and slice 1 is free, so both slices now compute.

![step 4](../images/list-scheduler/04-step.svg)

**Step 5:** no slice is free, and L3 still starts before the first program ends: w3
is prefetched for P3.

![step 5](../images/list-scheduler/05-step.svg)

**Step 6:** nothing useful is left for the DMA engine, so the stream waits for the
slice that finishes first (P1). That frees slice 0 and P1's buffers.

![step 6](../images/list-scheduler/06-step.svg)

**Step 7:** P3 is ready only now: its weights are loaded and P1's output is final.
It goes on slice 0.

![step 7](../images/list-scheduler/07-step.svg)

**Steps 8 to 10:** wait for P2, then P3, then store P3's output.

![step 8](../images/list-scheduler/08-step.svg)
![step 9](../images/list-scheduler/09-step.svg)
![step 10](../images/list-scheduler/10-step.svg)

**Result:**

![input vs list schedule](../images/list-scheduler/11-compare.svg)

## 7. Worked example 2: the LRAM limits

The same rules decide **how far ahead** a load may go. Take `cap = 100 KB`, so
`prefetchCap = 40 KB`. Use `urgentStarts = 1` to keep it short (the real default is 4).
Five programs follow each other. Each needs one 30 KB weight buffer and writes one
30 KB output, and P1 is running with 30 KB live.

| load | for | urgent? | limit | live + load + reserve | decision |
|---|---|---|---|---|---|
| L2 | P2 (next) | yes | 100 KB | 30 + 30 + 0 = 60 | emit |
| L3 | P3 | no | 40 KB | 60 + 30 + 30 = 120 > 40 | **wait** |

The reserve for L3 is P2's 30 KB output. P2 starts before L3's consumer P3, and that
buffer is born when P2 starts. P2's weights do not count: L2 already brought them
in.

L3 is held back. It is a prefetch for a program two steps away, and LRAM is already
over the prefetch cap. Once `wait P1` frees P1's weights and P2 starts, P3 becomes
the next program, so L3 is urgent and may use the full `cap`.

Without these limits the scheduler would greedily load weights for programs far
ahead and fill LRAM. The near programs would then not fit, and the allocator would
have to insert swaps (spill and reload DMA), which costs more than the overlap gains.
These limits count bytes only. When the free bytes are enough but no free range is in
one piece, the allocator still has to swap; the safe-prefetch schedule (section 8)
holds back the early loads that cause this.

## 8. Step 3: choosing a schedule (`runOnOperation`, `chooseSchedule`)

`listSchedule` only *predicts*. The pass then asks the **real allocator** (on a
clone) what the order costs:

```mermaid
flowchart TD
    G[build StreamGraph\nprice the input order: inputPredicted,\nand after allocation as it is,\nwith the constant-load moves\nand with staggered slice waits] --> L
    subgraph L [chooseSchedule: one run over the caps]
      direction TB
      a1[for cap in 100%, 85%, 70% of usable LRAM:\nthe plain schedule, then the safe-prefetch\nschedule if the plain one needs swaps] --> a2[listSchedule]
      a2 --> a3{predicted < input bar?\nmax of the prediction and\nthe real cost of the input order}
      a3 -- no --> a1
      a3 -- yes --> a4{same schedule as\nan earlier one?}
      a4 -- yes: take its\nneeds-swaps answer --> a1
      a4 -- no --> a5[real allocator on a clone:\nmeasureRealAllocation\nmakespan, swaps or no swaps]
      a5 --> a6{faster than the input order\nafter allocation, at its best?}
      a6 -- no --> a1
      a6 -- yes, with swaps --> b1[keep the fastest: bestSwapped]
      b1 --> a1
    end
    a6 -- yes, no swaps --> F{bestSwapped kept\nand faster?}
    F -- yes --> K2[commit bestSwapped]
    F -- no --> DONE[commit order + slice ids]
    L -- no cap placed and won --> LO{bestSwapped?}
    LO -- yes --> K[commit bestSwapped]
    LO -- no --> IN[keep the input order at its best:\nas it is, with the constant-load moves\nor with staggered slice waits]
```

- The pass takes the first schedule that the allocator places without a single swap and
  that is faster than the input order after allocation. A smaller `cap` leaves the
  allocator slack the model cannot see: alignment, fragmentation, NSS program slots. On
  most functions the first cap places, and the pass stops there. If a schedule with swaps
  that the pass priced before is faster after allocation, the pass takes that one instead;
  it is already priced, so this costs nothing.
- `measureRealAllocation` runs the allocation tail of the real pipeline on a clone. It
  gives the makespan after allocation, and it tells if the allocator added swaps: a swap
  adds DMA loads or stores, so it compares the count of top-level loads and stores before
  and after the allocation.
- A placed schedule must also be faster than the input order with the constant-load
  moves. The prediction of the input order has no constant-load moves, so it is too easy
  to beat: xception block13_sepconv2 on SL2610 takes 1982.8 us with that bar alone, and
  1686.0 us (the time of `constant-loads`) with this check. A placed schedule that does
  not beat it is dropped.
- A schedule that needs swaps does not stop the run. The pass keeps the fastest one that
  beats the input order, and applies it when no cap places without swaps and wins, or when
  it is faster than the placed schedule that stops the run.
  This occurs mostly when the **input order itself** needs more LRAM than exists, so the
  allocator swaps whatever the order. A schedule with a few swaps can also beat an input
  order that places without swaps, when its overlap gains more than the swaps cost.
- When two caps give the same schedule (same order and same slices), the pass prices it
  only once. The safe-prefetch schedule of the second cap is still built when the earlier
  schedule needed swaps, because its test uses the LRAM of this cap.
- A schedule must beat the input order. Before the pass prices a schedule after
  allocation, its prediction must be lower than the higher of two prices of the input
  order: the prediction, and the real cost after allocation (with the constant-load moves
  when they are faster). The prediction cannot see swaps, so the real cost is the higher
  one when the input order needs swaps. The pass assumes that a schedule is not faster
  after allocation than its prediction, so a schedule that does not pass the bar could not
  win.
- If no schedule beats the input order after allocation, the input order is kept, so the
  pass never makes a block slower by its own measure.
- The pass prices the input order with the moves of `torq-prefetch-constant-loads` before
  it builds any schedule. The faster of the two prices is what a schedule must beat, and it
  is what the input order gets if no schedule wins. Pricing it first lowers the bar when the
  moves are faster, so fewer schedules go to the allocator (one fewer on the moonshine
  encoder on SL2610). The moves can
  add swaps: a 1x1 conv (14x14x96 to 576, SR200) takes 111609 cycles as it is and 172582
  cycles with the moves. When the moves are faster, the input order gets them
  (inceptionresnetv2 conv2d_173 on SR200: 3238991 cycles, 3721596 without).
- The pass also prices the input order with **staggered slice waits**
  (`staggerSliceWaits`, `--torq-stagger-slice-waits`, on by default). An op sliced over
  the slices is a slice loop per tile, and the unrolled loop waits for all its slices
  before the next tile loads anything. The staggered order moves the wait of each slice
  program, with its stores, after the loads and the start of the next program on a free
  slice: `load0 start0 load1 start1 wait0 store0 | load0' start0' wait1 store1 load1'
  start1'`, so the load of the next tile overlaps the compute of the slice still running.
  A wait moves only past views, allocations, program setup, loads and slice starts that
  do not access what its program or stores write (nor write what they read), and only
  while the LRAM buffers in use (allocation to last use) still fit. The real allocator has
  the last word: the staggered order is kept only if it places and is faster. A byte count
  cannot see fragmentation (a resnet18 conv of `test_torch_zoo_turbine` does not place
  staggered, with 24 KB more free than the 105 KB it allocates), and the list schedules
  rarely find this order: on the RT-DETR layer `MatMul_883` (`[8,400,400]x[8,400,32]` bf16,
  SL2610), every list schedule is slower than the input order (765 us), and the staggered
  order takes 641 us.

### The safe-prefetch test

When the schedule of a cap needs swaps, `chooseSchedule` builds the same cap again with
the safe-prefetch test (`--torq-list-safe-prefetch`) and prices that schedule too.

Why the swaps occur: the scheduler and the allocator place buffers with the same
policy, but the scheduler sees only the present step. It loads a weight early into the
free range it sees now. Some steps later, a program needs a large buffer: the free bytes
are enough, but no free range is in one piece. Nothing else can go first, so the
scheduler starts the program anyway (rule 2, the forced start), and the allocator must
compact LRAM: it copies buffers out to XRAM and back.

The test: before step (2) takes a load, `loadKeepsRestPlaceable` plays the rest of the
input order on a copy of `space`, from the first action not emitted:

1. Put the load in the copy.
2. Play the actions not emitted in input order, each load at its place in the input
   order, up to the program that reads the load's buffer. Then play on until no buffer
   placed by the run is live, at most 256 programs.
3. Count the bytes that get no address in the copy. Do the same without the load, over
   the same nodes.

The load goes now only if it leaves no more bytes without an address than without it.
When the input order fits, this means: no byte without an address over the next programs
(at most 256), so the input order can still finish without swaps at that point. Program
starts are not tested.

The test costs time on large functions, so the pass runs it only for a cap whose
schedule needs swaps. A function whose schedule places without swaps pays nothing.

Effect:

- When the input order fits LRAM, the schedule with the test keeps most of the overlap of
  the schedule without it and needs fewer swaps or none, so it is often kept where the
  schedule without the test was dropped.
- When the input order itself needs swaps, the test can only stop early loads from adding
  swaps. The schedule with the test then often still loses to the input order.
- A schedule can get slower: when the safe-prefetch schedule of a cap places without
  swaps, the search stops there, although a schedule with swaps of a smaller cap, not
  built yet, can be faster after allocation.

Every attempt runs the real allocator on a clone. A block pays 1 allocator run for the
input order as it is, 1 more for the input order with the constant-load moves when the
moves change the order, and 1 for each cap whose schedule passes the bar and is not a
duplicate, plus 1 for its safe-prefetch schedule when it needs swaps: at most 8 runs.
The pass throws the clones away, so it runs them without the MLIR verifier.

## 9. The tile budgets

The scheduler can load a weight early only when LRAM has free space for it. TileAndFuse
normally sizes every tile against the whole LRAM, so a tile that fills LRAM leaves no
space for the next load. With `stream-schedule`, TileAndFuse sizes some tiles against a
smaller part of LRAM, the **tile budget**. Only the tile-fit probe sees the smaller
budget. The real pipeline still allocates into the whole LRAM, so the free space is there
for the scheduler.

TileAndFuse first looks at the whole function:

| function | budgets |
|---|---|
| constants fit in LRAM | the whole LRAM for every loop, as without the flag. The weights load one time and stay, so there is nothing to stream. |
| constants > LRAM | every loop gets `--torq-prefetch-tile-budget-percent` (default 100), except the matmul loops, which get `--torq-prefetch-matmul-tile-budget-percent` (default 40). FoldConvert sizes against `--torq-prefetch-tile-budget-percent`, because the probe and the real pipeline must keep the same data in LRAM. |

- **A matmul loop** is a tile loop rooted at a contraction (a matmul). The
  smaller tile costs it no halo, and the next weight tile loads while the current tile
  computes. A 52 MB int4 LM head (one matmul) goes from 25.9 ms to 13.7 ms on the board.
- **A matmul that fits the whole LRAM gets a tile too.** TileAndFuse checks if a matmul needs
  a tile against the matmul budget, not against the whole LRAM. A weight between the two sizes
  (a 640x640 int4 weight is 205 KB) otherwise stays whole: the matmul starts only after all of
  the weight is loaded, and the weight leaves no space to load the next one early. If the
  matmul tile would split the rows, the matmul stays whole (next point).
- **The matmul tile must not split the rows.** The rows are the parallel dimensions the
  weight does not index. If the smaller budget splits them, each row tile loads the whole
  weight again (matmul 1x128x768x3072 bf16: 2 x 64 rows load a 4.7 MB weight two times,
  +91%). Then the loop fits against the whole LRAM.
- **The other loops get `--torq-prefetch-tile-budget-percent`.** It leaves LRAM free in
  every loop of the function, so the next layer's weights can load while any layer
  computes. gemma3 hybrid used 50 while the matmuls that fit LRAM were not tiled. Now that
  they get the matmul budget, 100 is faster (next point).
- **The loops that are not matmuls keep the whole LRAM by default.** A smaller budget also
  splits ops that are not matmuls, and their tiles can load the same data again. gemma3
  hybrid on SL2610 takes 50.5 ms with 50 and 49.3 ms with 100 (estimated): with 50, the
  elementwise ops on its 256x256 KV cache tensors are split in two. A convolution pays for
  a smaller tile with halo reloads and recompute. The tile can also split the reduction
  into a chain of programs that runs on one slice and loads the weights again: vgg16
  block4_conv1 on SL2610 takes 8348 us with 50 and 2289 us with 100. On SR200, 50 gives
  EfficientNet-B0 11.1 MB of NSS programs for 8 MB.

## 10. Limits and known gaps

- **No swaps in the model.** The scheduler assumes everything it schedules stays in
  LRAM. When the input order itself is over LRAM, no schedule places without swaps, and
  on some models the schedule is predicted slower than the input order and is dropped.
  This occurs on convolution models whose tiles fill LRAM (section 9). The safe-prefetch
  test (section 8) checks each early load against the input order, so it reduces the swaps
  that the scheduler's own early loads cause, but not those that the input order already
  has. It does not guarantee zero: program starts are not tested, and each test looks at
  most 256 programs ahead.
- **FIFO policy.** "Oldest ready first" is simple and keeps the order close to the
  input, but it is not critical-path aware. A long chain is not started earlier than
  its position says.
- **First free slice.** No load balancing: a program goes to whichever slice is free
  first. Splitting one op across both slices is LinalgSlicing's job, earlier in the
  pipeline.
- **32 candidates per step.** This bounds compile time on large functions, where
  thousands of weight loads are ready from the start. The DMA candidates are the 32
  transfers needed first, so the loads of the next program are always among them.
- **Predicted vs real.** The DMA and compute cycles are estimates (the same ones the
  compile-time profile uses), so a predicted gain is checked against the real
  allocator, never trusted on its own.

## 11. Flags

All flags apply only with `--torq-prefetch-algorithm=stream-schedule`, except the
algorithm flag itself.

| flag | default | meaning |
|---|---|---|
| `--torq-prefetch-algorithm` | `auto` | `stream-schedule` (this pass and the tile budgets of section 9), `constant-loads` (`torq-prefetch-constant-loads`), or `none`. `auto` is `stream-schedule` |
| `--torq-prefetch-tile-budget-percent` | 100 | percent of LRAM the tile-fit probe may use for a loop that is not a matmul, in a function whose constants do not fit in LRAM. FoldConvert uses it too (section 9) |
| `--torq-prefetch-matmul-tile-budget-percent` | 40 | percent of LRAM for a matmul tile loop in a function whose constants do not fit in LRAM (section 9) |
| `--torq-list-cap-percent` | 100 | first cap, in % of usable LRAM (then x0.85 and x0.70, rounded down; a cap of 0 bytes is skipped) |
| `--torq-list-prefetch-percent` | 40 | `prefetchCap`, in % of `cap`, for loads of far programs |
| `--torq-list-urgent-starts` | 4 | how many upcoming programs count as near |
| `--torq-list-safe-prefetch` | true | when a schedule needs swaps, build it again with the safe-prefetch test (section 8) |
