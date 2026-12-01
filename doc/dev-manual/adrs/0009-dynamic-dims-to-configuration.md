# ADR0009 - Carry dynamic dims through the frontend to codegen configuration

## Status

Proposed | **Accepted** | Implemented

## Context

Torq codegen compiles static dispatches only. Before codegen, the Torq input pipelines form one dispatch per public function with IREE's `MakeSingleDispatchForFunction` (unless `--torq-disable-dispatch-fusion` is given), so that the whole graph is fused and scheduled in one executable.

`MakeSingleDispatchForFunction` rejects any dispatch result with a dynamic dim ("unhandled dynamic dimensions for created dispatch region"), and crashes on a result that is not a shaped type. A model with a dynamic dim therefore fails before it reaches codegen. With dispatch fusion disabled it reaches codegen, but as one dispatch per group of ops (about 200 for a 230M-parameter decoder), which loses whole-graph fusion.

The rest of the Torq frontend (import, dtype conversion, preprocessing) already carries a dynamic dim to codegen on the models tried so far, except for ONNX shape subgraphs, which the torch input pipeline does not scalarize. Codegen can make a dynamic dispatch static in its configuration phase (ADR0011) or, eventually, compile it dynamically (ADR0007). Both need the dynamic dims to arrive at configuration in the same single dispatch that a static model gets.

## Decision

### Whole-graph dispatch formation

Torq forms the whole-graph dispatch with its own pass, `torq-make-single-dispatch`, a copy of the fork's `MakeSingleDispatchForFunction` with dynamic dim support added. Torq's pipelines no longer use the IREE pass. The pass supports dynamic result dims:

- Each dynamic dim of a dispatch result is expressed in values defined outside the dispatch (function arguments, their dims, and ops kept outside), using the generic MLIR result-dim resolution patterns, plus a pattern that takes the dim of an elementwise op on whole tensors from its operand. The scalar ops the dim still needs are cloned before the dispatch.
- The dispatch is created with those dims. They become workload ordinals of the dispatch, as for any IREE dispatch with dynamic shapes.
- The copies before the dispatch read the dims they start from through `util.optimization_barrier`. The dispatch region is not isolated, so CSE would otherwise replace the dispatch's own index math with the copies, and every derived value (`S + 2`, ...) would become a workload ordinal of its own. With the barriers the dispatch captures only the dims it reads.
- A dispatch only returns tensors, so a scalar it would return (typically a dim used by the ABI ops) is recomputed before the dispatch in the same way.
- A dim that depends on tensor contents is reported as an error.

The pass owns Torq's dispatch formation policy: which ops join the dispatch and which stay at the function boundary. That policy can change without a fork change or submodule update. The Torq-specific rules in the fork's copy of the IREE pass are no longer used by Torq and could be reverted to upstream.

The dim resolution uses generic MLIR patterns, so it carries over to any dispatch formation, for example several dispatches per function to reduce compile time. Keeping derived values inside the dispatch is specific to this pass: dispatches that IREE forms capture each derived size as its own workload ordinal.

### Shape computations

The Torq torch input pipeline runs torch-mlir's `ScalarizeShapes` before lowering to the backend contract, as the IREE and torch-mlir ONNX pipelines do. ONNX shape subgraphs (`Shape`, `Gather`, `Mul`, `Concat`) then become scalar index arithmetic. Otherwise they stay tensor ops whose contents set a dynamic size, which no dispatch formation can compute outside the dispatch.

torch-mlir also computes shapes in i32/i64, so a size derived from a dynamic dim arrives as `index_cast(index_cast(S + 2) - 2)`. That never folds back to `S`, because the cast round trip could overflow for an unbounded `S`. Before forming the dispatch, an index cast of an add/sub/mul expression whose leaves are index values cast to the integer type or constants, with at least one leaf derived from a tensor dim, is rebuilt on index and folded. This assumes shape math does not overflow the integer type, which holds for tensor sizes. Integer math not derived from a tensor dim is left alone.

### Frontend passes

Torq passes that run before dispatch formation never fail on a dynamic dim. Each pass or pattern decides how it handles dynamic shapes: it either supports them or does not apply to the op. A pass or pattern that skips an op because of a dynamic shape emits a log message saying so. Static models are unaffected. For example, `--torq-enable-annotate-tied-operands` does not tie a result with a dynamic dim to an input: equal dynamic types do not mean equal sizes.

### Codegen

Codegen is unchanged. A dispatch that still has dynamic dims at translation fails as today, unless a configuration step has made it static.

## Alternatives

- **Disable whole-graph dispatch formation for dynamic models.** This works today, but every dynamic model is split into many dispatches, each in its own executable, without cross-op fusion or LRAM residency between them.
- **Extend IREE's pass in the Torq fork.** The fork's copy of `MakeSingleDispatchForFunction` already carries Torq-specific rules, so this would extend an existing divergence without a second copy of the pass. Rejected because every future change to Torq's dispatch formation would need a fork change and a submodule update, and upstream uses the pass only in an experimental preprocessing pipeline, so the fork would likely carry the dim handling indefinitely.
- **Make all dims static in the frontend.** Cloning the graph once per size before dispatch formation needs no dynamic support in the frontend, but each size then forms its own dispatches and executables, so codegen never sees the sizes of one dispatch together.

## Further Work

- Extend shape-dependent frontend rewrites that skip dynamic ops, where the skipped optimization matters for a dynamic model.

## Consequences

### Positive

- Models with dynamic dims keep whole-graph dispatch formation.
- Dynamic dims reach codegen, which is a prerequisite for both per-size specialization and dynamic codegen.
- Torq owns its dispatch formation policy and can change it without an IREE fork change.

### Negative

- Every frontend rewrite must tolerate dynamic dims; a rewrite that skips them loses its optimization on dynamic models, visible only in its log.
- Torq maintains its own copy of the dispatch formation pass and does not inherit upstream changes to `MakeSingleDispatchForFunction`.
