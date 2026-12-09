# ADR0008 - Multi-entry Torq executables

## Status

**Proposed** | Accepted | Implemented

## Context

An IREE executable can hold several exports, each a dispatch function, and the HAL selects one by its export ordinal. A Torq executable today holds exactly one dispatch: the flatbuffer carries one image-level list of bindings, host actions and buffer debug information that the runtime runs for export ordinal zero. Torq therefore cannot run an executable with more than one export.

Executables with several exports appear in two ways:

- Export specialization (`iree-codegen-specialize-exports`) clones a dispatch with dynamic dimensions into one export per supported size inside the same executable, and the host selects the export that matches the actual size. Any model with a dynamic dimension produces such executables, for example the sequence length of an LLM or the batch size or resolution of a CNN. The exports use the same constants.
- Linking merges several executables into one. The Torq target's linking pipeline is empty today.

A dispatch can run NSS, CSS and host programs. NSS and CSS code is stored in the executable's XRAM sections. Host code is one shared library per executable.

Runtime version 3 executables are relocatable (ADR0002). The runtime reserves one window per executable in the device's XRAM address space and moves the executable as a whole by one placement delta; offsets inside the executable stay as the compiler laid them out. At load, the runtime maps the read-only sections and the mutable sections (relocatable code, uninitialized sections and scratch allocations) into their own buffers and patches every relocation record. Each relocation targets a section, a binding, a scratch allocation or an LRAM descriptor. The action list is recorded once and replayed on each dispatch. The relocation records, like the bindings and actions, are image-level lists for export ordinal zero.

## Decision

A Torq executable is an **image** plus a table of **entry points**. The image is a list of XRAM sections and their contents. An entry point holds the information necessary to schedule a dispatch. One entry point corresponds to one HAL export, and the export ordinal is the entry point's index in the table. An executable with one export has one entry point.

This ADR defines the format and the runtime. Which compiler stages produce executables with several exports is decided separately (see Further Work).

### Executable format

The image level of `ExecutableDef` holds:

- the sections, each with its section kind from ADR0002 (read-only, relocatable or uninitialized);
- the executable name, the hardware id and the runtime version.

Each `EntryPoint` holds:

- its export name and ordinal, which must equal its position in the table;
- its bindings, host actions (including its scratch allocations) and optional buffer debug information;
- its host code, if any;
- its relocation records.

Entry points reference the image's sections. A read-only section used by several entry points is stored once. A relocation belongs to the entry point whose code contains it. Its section index refers to the image's sections, so a shared section is referenced the same way by every entry point that uses it. Binding and scratch allocation targets refer to the entry point's own bindings and allocations.

The compiler lays out all entry points in one executable layout. Entry points of one executable never run concurrently, so their scratch allocations may use the same address range.

Host code is tracked per entry point, because the shared libraries of several dispatches would make their entry points clash. Host code is expected to be removed from executables, so no effort goes into sharing it. CSS code needs no special treatment: it is stored in sections like NSS code.

The image-level `bindings`, `actions`, `buffers_debug_info`, `host_code` and `relocations` fields are deprecated. New models leave them empty, and the runtime loads a legacy model, which has no entry point table, as a table with one entry point built from those fields.

The format is runtime version 4. Version 4 executables are always relocatable; the fixed-address version 2 format stays single-entry.

### Loading and execution

Loading and execution work as for a relocatable executable with one entry point, once per executable:

- The executable's window covers the sections, bindings and scratch allocations of all entry points. Hardware needs (XRAM footprint, NPU network, host code) are computed over all entry points.
- Read-only and mutable sections are mapped once, when the executable is loaded, and the relocation records of every entry point are patched then.
- Each entry point records its action list once and replays it on each of its dispatches.
- Later ADR0002 stages (relocatable sections loaded per invocation, an uninitialized area shared by all dispatches of a command buffer, chaining) apply to the selected entry point exactly as to an executable with one entry point.

### Dispatch

- Export lookup maps a name to the ordinal of the entry point with that name. Unknown names fail with `NOT_FOUND`.
- The command buffer validates the caller's bindings against the selected entry point (binding count, minimum range per binding id, dispatch constant count) before mapping any buffer.
- Inputs, actions, outputs and cleanup use only the selected entry point.
- Logs, profiling events, dumps and test vectors carry the entry point name.

### Compatibility

The runtime accepts legacy (version 2 and 3) and entry-point-table (version 4) images during the migration. Compatibility between releases is not guaranteed, so the legacy path is not tested and is removed once the migration is complete.

### Delivery order

1. The ADR0002 relocations (runtime version 3, done).
2. The entry point table in the format, multi-entry dispatch and legacy loading in the runtime.
3. Compiler stages that produce executables with several exports.

## Alternatives

- **Split every executable into one executable per export.** The format stays as it is, but each specialized size becomes its own executable with its own copy of the constants, and the host-side selection that IREE builds between the exports of one executable has to be rebuilt across executables.
- **Deduplicate identical sections at runtime across executables.** This needs no compiler change, but the model file still stores every copy, and the runtime has to hash the contents of every executable at load to find the duplicates.
- **Remove the image-level schedule fields.** This leaves one schedule reader in the runtime, but every existing model stops loading as soon as the runtime is updated.

## Further Work

- Translate executables with several exports in the Torq pipeline, which today accepts one function per executable.
- Link all executables of a module into one. This would store identical read-only sections once and allocate a model's data in one larger contiguous region (fewer mappings, larger pages, better IOMMU performance), at the cost of making residency a per-section concern instead of a per-executable one. It is an optimization and needs its own decision.
- Make the different shape variants of one graph produce identical weights, so that weights which tiling or constant splitting transforms differently per variant are shared as well. This is a separate problem for a dedicated ADR.
- Allow concurrent execution of independent entry points, which needs separate scratch ranges. This will be important for the next chip.

## Consequences

### Positive

- Torq runs any executable IREE creates with several exports, whatever programs (NSS, CSS, host) its dispatches use.
- Exports of one executable store and load their shared read-only sections once.
- All exports of one executable use one XRAM window, one set of buffers and one relocation pass at load, instead of one per executable.
- Legacy models keep loading during the migration.

### Negative

- Multi-entry executables need relocations; there is no fixed-address multi-entry format.
- Only sections built from the same data are shared. Weights that are tiled or split differently by different exports are still stored once per export.
- Host code is not shared between entry points.
- The runtime keeps a legacy reader until the migration is complete.
