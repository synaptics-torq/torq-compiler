# ADR0010 - Translate executables with several exports as one unit

## Status

Proposed | **Accepted** | Implemented

## Context

ADR0008 makes a Torq executable an image plus a table of entry points, one per HAL export, and leaves to separate decisions which compiler stages produce executables with several exports. This ADR decides it for translation, which still accepts exactly one function per executable variant ("expected a single function in the module").

IREE can create executables with several exports before translation. `iree-codegen-specialize-exports`, used by ADR0011, places every specialized size of a dispatch in the same executable during configuration. These exports use the same constants, and some decisions need to see several of them at once, for example tiling a weight so that every size can share its split pieces (ADR0012). IREE translates each executable independently and in parallel, so only exports of the same executable can be coordinated during translation.

## Decision

Translation accepts an executable variant with one or more functions, one per export.

### Lowering

- Each function is lowered by the existing single-function pipeline.
- Steps that are per executable run once over all functions: XRAM layout, NSS program placement and serialization.
- Steps that coordinate exports (ADR0012) are separate passes over the module. With one export they do nothing, so a single-export executable compiles as today.

### Data

- Identical constants of different entry points get one address in the executable layout and are emitted once, referenced by every entry point that uses them.
- Entry points never run concurrently, so their uninitialized sections and scratch allocations share one address range of the executable layout, sized for the largest entry point (ADR0008).

### Serialization

- One entry point per export, in export ordinal order, in the ADR0008 format.
- Host code is tracked per entry point, with symbols made unique per entry point.

### Addresses

The compiler assigns the sections, bindings and scratch allocations of all entry points one executable layout. The relocation runtime (ADR0002) moves an executable as a whole by one placement delta, so the offsets of each entry point stay valid whichever entry point runs. Relocation records are per entry point as in ADR0008.

An executable with several exports is always emitted with relocations, in the ADR0008 format (runtime version 4). Compiling one with `--torq-emit-relocations=false` fails; single-export executables can still be emitted in the fixed-address version 2 format.

## Alternatives

- **Split the executable into one executable per export before translation.** Translation stays single-function, but exports can no longer be coordinated, because each executable is translated on its own, and each export stores its own copy of the constants (rejected in ADR0008 for the same reason). Linking the executables afterwards, listed as further work in ADR0008, only shares sections built from identical data.

## Consequences

### Positive

- Executables that IREE creates with several exports compile, including those from export specialization.
- Exports of one executable share their constants and scratch without depending on linking.
- Translation can coordinate decisions across the exports of an executable.

### Negative

- The exports of one executable are translated serially, not in parallel.
- Translation memory grows with the number of exports in an executable.
- Per-executable passes must handle several functions.
- Executables with several exports cannot be emitted in the fixed-address version 2 format.
