# ADR0012 - Share split weights across the exports of one executable by selecting their tiles together

## Status

Proposed | Accepted | **Implemented**

This revision replaces the anchor-and-grid approach of the first revision (see Alternatives) with tiles chosen together for all exports, as suggested in review. The decision is backed by the spikes, the toy results and the decoder model results under Evidence.

## Context

The exports of one executable, such as the specialized sizes of one dispatch (ADR0011), are translated together (ADR0010) and use the same weight constants. A weight is shared between exports only if its stored bytes and storage type are identical, and identical read-only sections are stored once.

Whole weights are identical across exports by construction. Split weights are not. With `--torq-enable-split-constants-optimization`, `SplitConstantsPass` turns every static strided view of an XRAM constant into its own dense constant, so each tile loads a contiguous block. Each export chooses its tiles independently from its own activation shapes and memory budget, so for a weight `[K, 2816]` the size-1 export may tile N by 224 and larger sizes by 160 or 96. The resulting pieces have different boundaries, hence different bytes, and every export stores its own copy of the weight.

TileAndFuse chooses each tile by compiling candidate tiles through the rest of the pipeline and checking that they fit in LRAM, so it needs static iteration domains.

## Decision

TileAndFuse chooses the tiles of all exports of an executable together, at the start of translation. Every export uses the same tile on the iteration dims that tile a weight; only the dims that vary with the specialized size are tiled per export. The exports then read identical slices of every weight, the existing splitter cuts identical pieces, and identical pieces are stored once (ADR0010). Nothing after tiling needs to know about weight sharing.

1. **Order.** The passes before TileAndFuse run on every export as today. TileAndFuse then runs on one export at a time, the export that loads the most data first: the largest specialized size, whose memory constrains the tiles most.
2. **Record.** The first export is tiled by the existing search. For every tiled op, it records the tile of each operand that reads a weight, of the op itself or of a producer fused into its tile. For an op it checks and leaves untiled, it records the whole shape of each weight the op itself reads, so the other exports keep those weights whole too. A weight operand is one computed from constants only, without a reduction (a constant, or a dequantized or re-laid-out constant). It is identified by its shape, the bytes of the constants it is computed from and the offsets of the slices taken on the way, all without unit dims: specialization clones one set of constants into every export, but a size can fold away unit dims that another size keeps, so the same weight may be read by different ops and with a different rank (a size-1 export may read it in a rank-2 `linalg.matmul` where the other sizes use a `linalg.batch_matmul` with a unit batch). Tiles are recorded and applied on the non-unit dims.
3. **Reuse.** The other exports run the existing search, then set the iteration dims that tile a recorded weight operand to the recorded tile. The operand's dims are mapped to the tiled op's iteration dims through the indexing maps of the op and of the fused producers between them, so the root of the tile loop may differ between exports (the largest size may fuse a matmul into the activation after it, a smaller size may tile the matmul alone). One memory probe checks the result, against the export's own LRAM budget and, if that rejects it, against the budget the first export fitted the tile with: the largest size may fit a matmul's weight tiles against the whole LRAM where a smaller size keeps a smaller streaming budget, and the tile then fits only with the whole LRAM. An op that would fit untiled is still tiled when it reads a recorded weight itself and the recorded tile is smaller than the weight, so a smaller size does not keep a weight whole that the largest size splits.

If an export cannot use the shared tile (the probe rejects it, or the shared tile needs a dim that this op reads whole), it keeps its own tile and stores its own pieces of that weight, with a warning. Two cases record nothing in the first export, so a smaller size that tiles their weights stores its own pieces without a warning: ops that pass the needs-tiling check, which never reach the tile search, and weights read by another member of the pattern fuse group of an op left untiled. Neither is known to occur, since the matmul budget that makes a smaller size tile more applies to contraction roots only. A failure costs memory, never correctness, because sharing compares bytes. An executable with one export is tiled as before.

Specialization comes before the pre-tiling passes and TileAndFuse: the pre-tiling passes assume static shapes and produce different IR when the dim is dynamic, and the memory probes need a static function per size (see Evidence).

### Why this approach

- The constraint is applied once, where tiles are chosen, instead of being recorded from one export and reapplied to stored constants after lowering. Weight transformations after tiling (conversion to Torq ops, kernel layout, dequantization splits, encoding) turn identical slices into identical bytes and need no change.
- It needs no new pipeline stage: the pre-tiling passes stay in translation, and no tile configuration is recorded on the IR and applied later. The coordination is local to TileAndFuse and its caller.
- The export tiled first plays the anchor's role only for the tile choice; nothing after tiling depends on which export it was.

## Evidence

Spikes on a feed-forward block (`[1, S, 1024] x [1024, 2816]`, ReLU, `x [2816, 1024]`), sizes S = 1, 16, 64 and 128, compiled once per size with an LLM flag set (split constants on, one slice). A piece counts as shared when its bytes are identical in the outputs of all sizes compared. Cycles are the compiler's profiling estimate (`--torq-enable-profiling`), not hardware measurements.

- **Each size's own tiles.** The first weight is cut into N tiles of 224, 160 and 96 columns for S = 1, 64 and 128, the second into 64, 32 and 32. S = 1 and 16 choose the same tiles and share all pieces. S = 64 and 128 share the second weight (5.77 MB), although S = 128 also tiles the rows and the two sizes tile different root ops. Nothing else is shared.
- **Same weight tiles for every size**, forced with a debug hook that gives each tiled op fixed sizes:

| Weights | Weight tiles used by every size | Distinct pieces for S = 1, 64, 128 | Cycles against own tiles, S = 1 / 64 / 128 |
| --- | --- | --- | --- |
| bf16 | each size's own | 28.84 MB | - |
| bf16 | those of S = 128 | 11.53 MB (one copy) | +0.08 % / +0.02 % / 0 |
| bf16 | those of S = 64 | 11.53 MB (one copy) | +0.05 % / 0 / +10.9 % |
| int8, per-channel dequantization | each size's own | 14.42 MB | - |
| int8, per-channel dequantization | those of S = 128 | 5.77 MB (one copy) | +2.8 % / +4.5 % / 0 |

- The int8 weights are also split along K, in pieces of 176 and 256 rows; those are shared too. The int8 cost is CSS time: the dequantization runs on CSS in this configuration, and more tiles add CSS work per tile.
- The forced S = 64 build gives bit-identical outputs to its own-tiles build on the simulator.
- **Pre-tiling passes on the dynamic function.** The first pass that sees the dynamic dim (`FoldUnitExtentWrapperPass`) asserts on a dynamic `tensor.empty`. With that patched, the function reaches TileAndFuse but differs from the static function: the first matmul stays a collapsed `linalg.matmul` and the ReLU is not in its fuse group.
- **Implementation**, one model with a dynamic sequence dim and `--torq-batch-sizes=1,64,128`, same flag set, image size:

| Model | Each export's own tiles | Shared weight tiles | One size |
| --- | --- | --- | --- |
| bf16 `[1, S, 512] x [512, 1408]`, ReLU, `x [1408, 512]` | 7.16 MB | 2.93 MB | 2.90 MB |
| bf16 `[S, 256] x [256, 1024]`, ReLU, `x [1024, 256]` | 1.60 MB | 1.07 MB | 1.06 MB |
| int8 with per-channel dequantization, `[1, S, 1024] x [1024, 2816]`, ReLU, `x [2816, 1024]` | 6.27 MB | 6.27 MB | 5.87 MB |

  The remaining difference to one size is each export's code. The int8 block already chooses the same weight tiles at every size and is unchanged. All outputs are correct at every size, on an SL2610 board as well.
- **Decoder models**, 9 to 13 sizes from 1 to 128 each, weight data stored against the largest single export: 1.01 for Gemma3-270M bf16 and LFM2.5-230M bf16, 1.16 to 1.19 for three INT4 models (Gemma3-270M, Qwen2.5-0.5B, Qwen3-0.6B), down from 1.16 to 4.24 with each export's own tiles. The INT4 residual is the size-1 export's scale tables: at size 1 the INT4 matmul uses a kernel that streams the int4 weights and reads a combined scale and zero-point table, where larger sizes dequantize and read the scales and zero points separately. These tables are different data, not differently cut pieces of one weight.
- **Decode cost on hardware.** The bf16 block `[1, S, 1024] x [1024, 2816]`, ReLU, `x [2816, 1024]` at S = 1 on an SL2610 board, 500 timed calls per image, interleaved over 10 rounds: 3.656 ms median with its own tiles (N tiles of 224 and 64, compiled for size 1 only) and 3.663 ms with the tiles shared with S = 64 and 128 (N tiles of 160 and 32), +0.2 %, within the spread between rounds (3.62 to 3.71 ms). The outputs are bit-identical.

## Scalability

The per-op logic is in TileAndFuse:

| Step | Requires | Otherwise |
| --- | --- | --- |
| Match weight operands across exports | The operand is computed from constants only, without a reduction, and is read by the tiled op or by a producer fused into its tile; the op and unit dims may differ between exports | The export keeps its own tile for that op |
| Map the operand's tile to iteration dims | Linalg ops, and fused producers whose result indexing map is a projected permutation | The export keeps its own tile for that op |
| Identical slices give identical bytes | No kernel choice that depends on the varying dim changes how a weight is stored | Pieces differ; only the image size shows it |

A census reporting, per executable, every weight stored more than once would make the gaps visible; it is not part of this decision.

## Open questions

- Selection policy: the tiles of the export that loads the most data, or a cost comparison of candidates (the S = 64 choice above costs 10.9 % at S = 128)? How much may a smaller export lose before it keeps its own tile?
- Should a census of duplicated weights be added, and fail the build above a threshold?
- The decode cost of smaller weight tiles measured +0.2 % on one bf16 block, within noise. CSS-bound weights (int8 with dequantization on CSS) were estimated at up to 4.5 % and are not measured; in the toy above they already chose identical tiles.

## Alternatives

- **Select and apply steps** (second revision of this ADR). TileAndFuse split into a select step in the configuration pipeline, with the pre-tiling passes moved there for every executable, recording each export's tile sizes on its ops, and an apply step in translation tiling with them. Same result, but it changes the configuration output of every model, moves a group of translation passes, and needs a recorded tile format and a way to tile ops that appear only during tiling. Coordinating inside TileAndFuse at the start of translation gives the same sharing without either.
- **Anchor and weight grid** (first revision, implemented for matmul weights). The smallest size, the anchor, is tiled first, the slices of its weights are recorded as a grid, the other exports shrink their tiles to divisors of the grid, and constants are cut on the grid after bufferization. Every step matched a specific IR form, and the grid was recorded in source coordinates at the linalg level but applied to stored constants after lowering, with layout transformations in between. Each new weight form (dequantized weights, unit-dim reshapes, transposes in the fused chain) needed new patterns.
- **Select before specialization**, with the pre-tiling passes on the dynamic function and the tiles recorded per size. Rejected: the pre-tiling passes would all need to handle the dynamic dim and still produce different IR, and the probes would need a static copy of the function per size, which is what specialization does.
- **Split each export independently and share only identical pieces.** This is the behaviour without coordination: 28.84 MB instead of 11.53 MB on the spike above.
- **Do not split shared weights.** Generic, but disabling constant splitting slowed single-token decode from 8.2 to 5.5 tokens/s on one model (ADR0011).
- **Pre-block weights at the source** (tile-major layout before codegen). Every kernel would have to accept blocked weights, which moves the complexity into the kernels and their load geometry.
- **Coordinate tiling after codegen.** A link step cannot change how exports are tiled (see ADR0008).

## Consequences

### Positive

- Split weights are stored once across exports without weight-specific matching after tiling, including weights that are dequantized, re-laid out or split along K after tiling.
- No new pipeline stage and no change for executables with one export.
- The tile decision for every export is made in one pass.

### Negative

- TileAndFuse runs on the exports one at a time rather than in the function pipeline, and the other exports pay one extra memory probe per shared tile.
- Exports other than the first may use smaller weight tiles than their own optimum (0.08 % for bf16 and up to 4.5 % for CSS-bound int8 dequantization in the spike).
- Matching weight operands and mapping their tiles is still per-op logic, although it relies on indexing maps instead of IR patterns.
- A kernel whose weight layout depends on the varying dim breaks sharing without an error.
