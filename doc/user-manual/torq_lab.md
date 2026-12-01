# How torq-lab Works

This page explains what `torq-lab` does with a model, and why it works the way it does. To use
it, start with the [Getting Started tutorial](getting_started.md); for tasks, see the
[How-to Guides](torq_lab_howto.md); for the options, the [Reference](torq_lab_reference.md).

## One pipeline, several entry points

Deploying a model on Torq takes several tools: an importer that turns the ONNX or TFLite model
into MLIR, `torq-compile` that compiles the MLIR into a `.vmfb`, `torq-run-module` that runs it
on the simulator or a board, a reference to compare the outputs with, and the profiling tools.
Each has its own options, and the options must agree: the inputs you give the runtime must match
what the compiler produced, a model compiled for a board must be compiled for the board's CPU,
and so on.

`torq-lab` is one pipeline around these tools:

```
model (.onnx, .tflite, .mlir) ──import──► .mlir ──compile──► .vmfb ──run──► outputs
                                                                        │
                                              reference outputs ──compare──► match or not
                                                                        │
                                                    debug info ──annotate──► profile
```

Each command runs the pipeline up to a stage, and starts from what it is given: `compile` stops
at the `.vmfb`, `run` adds the run, `verify` the comparison, `profile` the profile. Given a
`.vmfb`, `run` skips the import and the compile; given a TFLite model, it does them first. The
importers are loaded only when needed, so compiling an MLIR model doesn't need the `onnx` or
`tflite` extras.

`torq-lab` doesn't replace `torq-compile` and `torq-run-module`: it calls them, and
`--compiler-option` and `--runtime-option` pass any of their options through. The commands it
runs are in the manifest of the run (see below), so you can always repeat a step by hand.

## Where the model runs

`--runtime-hw-type` names where the model runs, and `torq-lab` sets up both ends for it:

- **`sim`** (the default) runs the model on your computer, with the Torq simulator of the
  `torq-runtime` wheel. The simulator computes what the NPU computes, bit for bit, but much more
  slowly. The parts of the model that run on the host CPU are compiled for your computer.
- **`astra_machina`** runs the model on an Astra Machina board, reached with `--remote` over SSH
  or ADB. The host parts are compiled for the board's CPU. `torq-lab` copies the model and its
  inputs to the board, runs `torq-run-module` there, and copies the outputs back.

The `--chip` option is independent: it says which NPU to compile for (SL2610 by default, or
SR200). A model compiled for one chip refuses to run on another.

The **emulator** sits between the two: an Astra SL board, Linux, kernel driver and all, emulated
in QEMU on your computer, with the simulator in place of the NPU. For `torq-lab` it is a board
like any other, reached over ADB, so you can test the board flow before you have a board.
`torq-lab boards` installs the Torq runtime on boards, emulated or not.

## The work directory

Each run writes everything it uses and produces into one directory, `<model-stem>-run` by
default: the imported MLIR, the `.vmfb`, the inputs, the outputs, the debug information, the
profiles. Nothing is written elsewhere, so a run can be inspected, shared or deleted as a whole.

A second run of the same model doesn't overwrite the first: it gets a new directory with a
suffix, so two runs never mix their inputs and outputs. `--reuse-work-dir` runs into the same
directory on purpose, for example to profile a model compiled earlier with its debug
information. Each profile gets its own subdirectory, so repeated measurements are kept.

## The manifest

Each run writes a `manifest.json` into its work directory. It records three things:

- **what the run was asked to do**: its configuration, in the same form as a `--config` file;
- **what it produced**: the commands it ran and their times, the outputs, the profiles, the
  comparison and the diagnosis of a failure;
- **what the model is**: its function, its inputs and outputs, the chip, the compile command and
  the source model.

The last part is why a `.vmfb` is easier to use with its manifest. A `.vmfb` holds the compiled
model, but not a readable description of its inputs and outputs; `torq-lab` needs one to
generate inputs and read the outputs. It looks for the description in the manifest next to the
`.vmfb`, then in the source model, then in the options you give (`--input-spec`); `inspect`
shows which source each fact came from. Keep the manifest with a `.vmfb` you share.

Because the configuration part is a valid configuration file, a manifest repeats its run:
`torq-lab run --config model-run/manifest.json`.

## Configuration files

The options of a run can also come from JSON files, layered in order: later files override
earlier ones, and the command line overrides them all. This is meant for a base file with the
model and its compile options, plus one small file per target (the simulator, a board). The same
files drive `torq-gen-config`, which reads the extra `gen_config` section that `torq-lab` ignores.

## When the compile fails

When the compile fails, `compile`, `run`, `verify` and `profile` don't stop at the compiler's
error message. They compile the model again to collect evidence, sort the failure into a class
(an unsupported operation, a memory limit, a dynamic shape...), and print what to try next and
the files to attach to a bug report. `debug` does the same on purpose, and can try alternative
options (`--probe`) or compile each ONNX layer alone (`--bisect`). See
[Debugging compile errors](debugging_compile_errors.md).

## Checking the outputs

`verify` compares the outputs of the model on Torq with a reference. The reference is either
outputs you give (`--golden`), or the outputs of an ONNX model, computed with ONNX Runtime. When
ONNX Runtime can't run a node (some bf16 operations), `torq-lab` computes it with its own numpy
implementation. If neither can, `verify` names the operation and asks for `--golden`.

A run that produces no outputs while a reference is given is a mismatch, not a success: a missing
output never passes for a correct one.
