# ADR0011 - Specialize dynamic dispatches per supported size in codegen configuration

## Status

**Proposed** | Accepted | Implemented

Supersedes the proposed ADR0006.

## Context

Some models have one dim that changes between calls but only needs a few sizes to run efficiently:

- LLM inference, where decode processes one token and prefill processes a prompt in chunks of a few supported lengths.
- CNNs and other per-row models, where a batch of inputs runs as one multi-row program.

Multi-row programs are much faster per row than repeated single-row programs: one LLM layer ran about 7 times faster per row with 16 to 256 rows than with one row on the SL2619 board.

Torq codegen compiles static dispatches only: NSS programs have no control flow and scratch is sized at compile time. Today each size is therefore exported and compiled as its own static graph. Every size forms its own dispatches, each in its own executable, so weights are stored and loaded once per size. Linking executables (ADR0008) deduplicates sections built from the same data, but not weights that the sizes tile and split differently.

IREE provides `iree-codegen-specialize-exports` for this case. During configuration, it clones a dispatch whose root op carries `iree_codegen.specialization_ranges` into one export per range, in the same executable, chained by `condition` and `fallback` regions and ending with the original dynamic export as the last fallback. `ConvertToHAL` turns the chain into export selection in VM code. Torq's configuration pipeline is empty today.

## Decision

A model is exported once, with the varying dim dynamic and all other dims static. The supported sizes are a compile option, for example `--torq-batch-sizes=1,64,128`. Only one dynamic dim, the batched dim, is supported. The dynamic dim reaches configuration in a single dispatch per graph (ADR0009).

A dispatch can carry several dynamic workload ordinals, for example a padded length `S + 2` or a total length `S + past` next to the batched dim `S`. Every dynamic workload ordinal must be a function of the batched dim computed on the host. Whole-graph dispatch formation keeps values derived from the batched dim inside the dispatch (ADR0009), so the only ordinals left are the batched dim, which sizes the inputs, and output sizes derived from it, which configuration takes from the stored values. An ordinal that depends on tensor data or on another dynamic input dim is a compile error naming the dispatch.

### Configuration

The Torq configuration pipeline runs, per executable:

1. **Range annotation.** For each dispatch with a dynamic input size, the batched dim is the one workload ordinal that sizes its input loads; a dispatch whose inputs have several dynamic sizes is a compile error. `iree-codegen-specialize-exports` maps the iteration dims of the annotated op to workload ordinals through `IREE::Util::findDim`, which only sees through loads, so almost no op of a whole-graph dispatch qualifies. Instead, a dead `linalg.fill` is added on an input load sized by the batched dim and annotated with one range list per supported size, in which the batched dims are pinned to that size (`<umin = S, umax = S>`) and all other dims are unconstrained (`<>`). The ranges only select the ordinal to pin; canonicalization erases the fill.
2. **Specialization.** Run `iree-codegen-specialize-exports`, then `canonicalize` and `cse`. Canonicalization folds the pinned ranges into the inputs and everything computed from them. Where an op cannot change its operand types it leaves a cast from the static value back to the dynamic type; `tensor.concat` gets an extra pattern that takes the static source of such a cast.
3. **Binding types.** All exports share the pipeline layout, so their bindings keep the dynamic type with a constant dim (`tensor<1x?x256>{%c64}`). Rewrite them to static types. An output whose size has its own ordinal (`S + 2`) takes the shape of the static value stored into it. A tensor that is still dynamic in a specialized export is a compile error naming the op.
4. **Fallback.** The dynamic fallback export is reached only when the dim matches none of the supported sizes. Its body is emptied and its workload count region, which runs in host code, fails the call with `INVALID_ARGUMENT` naming the dispatch and the supported sizes, before anything is dispatched.

Translation then receives one executable per dispatch with one static export per supported size (ADR0010). The weights of a dispatch are one set of constants cloned into every export, so sections built from the same weight are deduplicated by data identity. Weights that the sizes tile and split differently are shared as described in ADR0012.

### Execution

The VM code of the public function selects the export from the size of the dynamic dim in each call. A call with an unsupported size fails.

The caller splits its work into chunks of supported sizes and calls the function once per chunk, passing any state (for example an LLM's KV cache) as ordinary inputs and outputs. The supported sizes are therefore part of the model's interface, and export tooling records them with the model for the caller.

## Alternatives

- **One static public function per size, created in the frontend.** Each size forms its own dispatches and executables, so codegen never sees the sizes of one dispatch together. Sharing split weights would then need merging executables before codegen, which breaks IREE's assumption that one executable holds one dispatch in Flow.
- **Compile each size separately and link the executables (ADR0008).** Only sections built from the same data are shared; split weights differ per size. Disabling constant splitting shares every weight but makes single-token decode slower (8.2 to 5.5 tokens/s measured on one model).
- **Dynamic codegen (ADR0007).** General, but needs control flow in NSS programs and dynamic scratch sizing. The two approaches combine: once a dynamic dispatch compiles, the fallback export can run it instead of failing.
- **Make the last specialized size unconditional instead of failing.** This removes the fallback export, but runs the program of one size on an input of another size, with wrong results.
- **Chunk inside one dispatch in the Torq runtime.** One call would cover any size, but the format would need per-binding roles and the runtime a chunk controller. Chunking in the caller needs no format change, and a chunk loop in VM code (for example through a model wrapper, ADR0003) can be added later without one.
- **Choose the sizes in the compiler.** Good sizes depend on tiling breakpoints of the target, which needs probe compiles. Export tooling can run those probes and pass the sizes to the compiler.

## Consequences

### Positive

- One exported graph and one compile produce every size. All sizes of a dispatch are exports of one executable, and its weights are stored once.
- Export selection uses IREE's existing mechanism in VM code; the runtime only needs multi-entry executables (ADR0008).
- The specialization is an upstream IREE pass, used without IREE changes. Torq adds the range annotation, the static binding types and the failing fallback.
- Every specialized export is static and compiled by the unchanged codegen, so each size gives the same results as a static export of that size.

### Negative

- Dispatch formation and frontend rewrites see the dynamic graph, so their decisions cannot depend on the size. The performance of each size must be checked against a static export of that size.
- Compile time and image size grow with the number of sizes. The sizes of one dispatch are translated in one translation unit, serially today; translating them in parallel trades compile memory for time.
- The caller must know the supported sizes and chunk its work; an unsupported size fails at runtime.
- Only one dynamic dim is supported.
- IREE's `CollapseDimensions` can merge the batched dim with static dims in a purely elementwise dispatch (`[S, 256]` to `[S*256]`). The ordinal is then a multiple of the batched dim, no size matches, and every call fails at runtime. Dispatches with a matmul, conv or reduction are not affected.
- Exporters must produce a graph with a dynamic dim, for example writing an LLM's cache update in terms of the row count instead of a fixed chunk length.
