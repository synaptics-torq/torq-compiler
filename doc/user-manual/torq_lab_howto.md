# torq-lab How-to Guides

Each guide does one task with `torq-lab`. They assume you have installed the wheels
([Installation](installation.md)) and know the basic commands from the
[Getting Started tutorial](getting_started.md). Every option is listed in the
[torq-lab Reference](torq_lab_reference.md).

## Compile a model

`torq-lab compile` accepts ONNX (`.onnx`), TFLite (`.tflite`) and MLIR (`.mlir`) models. ONNX
needs the `onnx` extra, TFLite the `tflite` extra.

```shell
$ torq-lab compile model.onnx
```

The compiled model is `model-run/model.vmfb`; `-o PATH` writes it elsewhere. To compile for
another chip, name it (`torq-compile --torq-hw=list` lists them):

```shell
$ torq-lab compile model.onnx --chip SR200
```

To pass an option of `torq-compile`, repeat `--compiler-option`, with `=`:

```shell
$ torq-lab compile model.onnx --compiler-option=--torq-convert-dtypes
```

A float32 model usually needs `--torq-convert-dtypes`, which converts it to bf16 for the NPU (see
[Compile-Time Dtype Conversion](input_guide.md#compile-time-dtype-conversion)). The compiler needs
static shapes: re-export the model with fixed input sizes, or for TFLite use
[`convert_static`](#prepare-a-model-quantize-convert-dtypes-fix-shapes).

If the compile fails, `torq-lab` prints a diagnosis and the next step: see
[Debugging compile errors](debugging_compile_errors.md).

## Run a model

`run` takes a compiled `.vmfb`, or a model it compiles first:

```shell
$ torq-lab run model.onnx --input-npy input0.npy --input-npy input1.npy
```

Give one `--input-npy` per model input, in order. To make one from a picture, use
`torq-image-to-tensor` (see [Converting Images](input_guide.md#converting-images-to-npy-or-bin)).
Or let `torq-lab` generate random inputs:

```shell
$ torq-lab run model.vmfb --random-inputs --seed 42
```

The outputs are in `<work-dir>/outputs/output_<i>.bin`, as raw tensors: read them with
`numpy.fromfile(path, dtype=...)` and the output shape `inspect` prints.

A `.vmfb` alone carries no description of its inputs and outputs. `torq-lab` finds them in the
`manifest.json` or the `.mlir` that `compile` wrote next to it. For a `.vmfb` you received on
its own, give them:

```shell
$ torq-lab run model.vmfb --input-spec 1x224x224x3xi8 --output-spec 1x1000xi8 --random-inputs
```

Each run writes into its own work directory: a second run next to a previous one gets a suffix
(`model-run_3fa2c1d0`). `--work-dir DIR` picks the directory, `--reuse-work-dir` runs into an
existing one.

## Check the outputs of a model

`verify` runs the model and compares its outputs with a reference. For an ONNX model, the
reference is the ONNX model itself, run with ONNX Runtime:

```shell
$ torq-lab verify model.onnx --random-inputs
```

For another model, give the expected outputs, or an ONNX model to compute them:

```shell
$ torq-lab verify model.tflite --input-npy input.npy --golden expected.npy
$ torq-lab verify model.vmfb --random-inputs --reference onnx:model.onnx
```

The exit code tells the result: `0` the outputs match, `2` they don't, `1` an error (see
[Exit codes](torq_lab_reference.md#exit-codes)).

## Profile a model

```shell
$ torq-lab profile model.onnx --random-inputs
```

`profile` compiles the model with profiling on, runs it and writes the profile into
`<work-dir>/profiles/<date>/`: `host_profile.csv` and, with the `profile` extra, a Perfetto
trace (`.pb`) and `perfetto_viewer.html`. Each profile gets its own directory, so you can compare
runs.

The summary has an overview of the profile, for a first look without the viewer:

- `measured`: the time of the run and of each NPU unit (slices, CSS, DMA, CDMA), the time in
  which the NPU only moves data (`DMA/CDMA without compute`), and the host, HAL and idle times.
  The run records when each NPU program starts and ends, not each unit: the time of a unit is
  that of the programs that use it. A simulated run has no measured times, because its times are
  not NPU times: the summary says `host_sim` for a run on the simulator (`--runtime-hw-type sim`)
  and `sim` for a run on the [emulator](#run-a-model-on-the-emulator).
- `compiler estimate`: the same times as the compiler estimates them, and the operators with the
  most estimated time. The `@L` number is the line of the operator in the compiled MLIR (for an
  ONNX or TFLite model, `<work-dir>/<model>.mlir`). The time of an operator includes its data
  transfers, so the times of the operators overlap. The estimate does not model host work.

For an int8 TFLite model on the simulator:

```text
  measured: none (host_sim: the C model gives no NPU timing)
  compiler estimate (host work not modelled):
    total: 6.505ms (6,505,344 cycles at 1000 MHz)
    slices: 4.762ms (73.2%)
    DMA: 3.237ms (49.8%)
    DMA/CDMA without compute: 1.743ms (26.8%)
    top operators (their times overlap):
      tosa.rescale@L959: 774.146µs (11.9%)
      tosa.conv2d@L441: 264.568µs (4.1%)
      ...
```

With `--json`, the overview is in `profile_overview`, with the times in nanoseconds.
`torq-lab compile --profile-compile` prints the compiler estimate too, without running the model.

Profile from the source model rather than from a `.vmfb`: the annotated profile needs the debug
information of the compile. Without it, `profile` reports `profile: raw` and writes only the CSV.

Add `--profile-compile` to also get the compiler's estimate of each operation in the trace, and as
a CSV. See [Performance Profiling](profiling.md) for how to read the profile.

## Find the best compiler options for a model

```shell
$ torq-lab tune model.mlir --jobs auto
```

`tune` compiles the model with several sets of `torq-compile` options and recommends the fastest,
using the compiler's own estimate, **without running the model**. It always compiles a
**baseline** (no extra options: the compiler's default schedule), then each candidate with its
options added. An `.onnx` or `.tflite` model is imported once, and all the builds use the same
`.mlir`. Before the first build, `tune` deletes `<work-dir>/tune`, the builds of an earlier run
(the report and the imported model stay); to keep the builds of a run, give the next run another
`--work-dir`. `tune` writes the file `.torq-lab-tune` in `<work-dir>/tune` and deletes the
directory only when this file is there: if `<work-dir>/tune` was not made by `tune`, `tune` stops
with an error and deletes nothing. `--print-plan` shows the candidates and their work directories without importing or
compiling.

With no `--candidates`, `tune` tries a built-in list of option sets (a baseline plus 8
stream-schedule variations: tile budgets, fusion mode, slicing off and list-scheduler settings).
The built-in list was tuned on SL2610 (512 KB LRAM, 2 slices). The tile-budget options are a
percentage of LRAM, so on a chip with another LRAM size or slice count (for example SR200: 256 KB,
1 slice) the best options can be different: pass your own `--candidates` there. That list is a JSON file shipped with the package (`torq/lab/cli/default_candidates.json`): copy
it as a starting point. To try your own sets, write a JSON file and pass it with `--candidates`:

```json
{
  "candidates": [
    {
      "name": "stream-prefetch",
      "compiler_options": ["--torq-prefetch-algorithm=stream-schedule"]
    },
    {
      "name": "stream-prefetch-60",
      "compiler_options": [
        "--torq-prefetch-algorithm=stream-schedule",
        "--torq-list-prefetch-percent=60"
      ]
    }
  ]
}
```

```shell
$ torq-lab tune model.mlir --candidates candidates.json --output tuning-report.json
```

By default `tune` compiles one candidate at a time. `--jobs N` compiles `N` candidates at the same
time, and `--jobs auto` one per CPU (never more than the number of builds). Each build mostly uses
one core, so `--jobs auto` is usually much faster. Each build also needs memory: about 3 GB for a
full LLM such as Gemma3-270m, much less for a vision model. On a machine with 16 GB or less, use a small `N` for LLMs.

Each build stops after `--timeout` seconds (default 600), because an unusual option set can make
the compiler run for a very long time; a build that stops is reported as an error. Each build is
compiled with compile-time profiling on, and the candidates are ranked by the compiler's
**estimated cycles**. The estimate depends on the chip (`--chip`), so compare reports only for the
same chip.

`tune` supports only builds with one dispatch. That is the default: the compiler puts the full
model in one dispatch. The debug information gives the cycles of one call per executable, not the
number of calls, so a build with more than one executable (for example with
`--torq-disable-dispatch-fusion`) is reported as an error.

The estimate models only the NPU work (DMA, CDMA and slice programs): host work counts 0 cycles,
and each CSS program a fixed 8000 cycles. So don't compare candidates that move work between the
NPU, the CSS and the host (for example `--torq-disable-css`, `--torq-disable-host` or
`--torq-fallback-f32-to-host`): such a candidate can look faster than it is.

The JSON report (`<work-dir>/tuning-report.json`, or `--output`) records the chip, the number of
parallel builds (`jobs`) and, for each candidate, the estimated cycles, compile time, options and
status; `--json` also prints it. To reuse the winner, pass each entry of
`recommended.effective_compiler_options` to `torq-lab compile` as `--compiler-option=<flag>`.

```{warning}
Because nothing is executed, `tune` does **not** verify numerical correctness (a candidate only
has to compile), and the compiler's estimate can differ from the hardware. It doesn't search
arbitrary option combinations or guarantee a global optimum. Always measure the recommended
options on the target (for example with `torq-lab profile` on a board) before relying on them.
```

## Run a model on a board

You need an Astra Machina board that runs the Torq runtime, reachable over SSH or ADB.

```shell
$ torq-lab run model.onnx --random-inputs \
    --runtime-hw-type astra_machina \
    --remote root@192.168.1.20
```

`--runtime-hw-type astra_machina` compiles the model for the board (`torq-lab` adds the right
compiler options) and runs it there. `--remote` is `user@host` or a host name for SSH, `adb` for
the first ADB device, or an ADB serial (`adb devices` lists them). `torq-lab` copies the model
and its inputs to the board, runs it, and copies the outputs back. `verify` and `profile` take the
same options.

`torq-lab` runs the `torq-run-module` it finds on the board's `PATH`. To use another one, give
its path on the board (`--remote-runner /tmp/torq-run-module`), or a local one to copy there
(`--stage-runner ./torq-run-module`).

To install the runtime and the kernel driver of a release on ADB boards:

```shell
$ torq-lab boards acquire
$ torq-lab boards setup --release <version>
```

`setup` installs `torq-run-module` as `/tmp/torq-run-module`: pass that path to
`--remote-runner`. Without `--release`, it installs the latest development snapshot.

## Run a model on the emulator

The emulator runs an Astra SL board in QEMU on your computer, with the NPU simulated. Use it to
test the board flow (the board's Linux, kernel driver and runtime) without a board. Install
`adb` (Android SDK Platform-Tools) first.

1. Install the emulator and the board image, once:

   ```shell
   $ torq-lab emulator install
   $ torq-lab emulator image pull astra-sl
   ```

2. Start an emulated board. It is ready when the command returns (up to a few minutes):

   ```shell
   $ torq-lab emulator start
   ```

3. Install the Torq runtime and kernel driver on it. Do this after each `emulator start`:

   ```shell
   $ torq-lab boards acquire --adb-device 127.0.0.1:5555
   $ torq-lab boards setup
   ```

4. Run the model on it:

   ```shell
   $ torq-lab run model.onnx --random-inputs \
       --runtime-hw-type astra_machina \
       --remote 127.0.0.1:5555 --remote-runner /tmp/torq-run-module
   ```

5. When you are done:

   ```shell
   $ torq-lab boards release
   $ torq-lab emulator stop
   ```

To open a shell on the emulated board, use `adb -s 127.0.0.1:5555 shell`, or
`torq-lab emulator serial` for its serial console (press Enter for the prompt, **Ctrl+]** to
detach). `torq-lab emulator logs -f` follows its console log. To start several boards, add
`--num-instances N`: their ADB ports are 5555, 5556, and so on.

## Use a board interactively

`torq-lab boards` keeps a list of the ADB boards you work with (an allocation), so that several
terminals or tools share them without running on the same board at the same time.

```shell
$ torq-lab boards acquire           # all boards that adb devices lists as "device"
$ torq-lab boards connect           # a shell on a free board; the board is yours until you exit
$ torq-lab boards release           # forget the allocation
```

Repeat `--adb-device SERIAL` with `acquire` to take only some boards. `wait` checks that the
boards of the allocation are still connected. `release` does not stop emulators or uninstall
the runtime.

## Use configuration files

Instead of repeating options, put them in a JSON file:

```json
{
  "model_path": "model.onnx",
  "chip": "SL2610",
  "compiler_options": ["--torq-convert-dtypes"],
  "random_inputs": true
}
```

```shell
$ torq-lab run --config base.json
```

Repeat `--config` to layer files: later files override earlier ones, and options on the command
line override the files. Keep a base file and one per target, for example a board:

```json
{
  "runtime_hw_type": "astra_machina",
  "remote": { "address": "root@192.168.1.20" }
}
```

```shell
$ torq-lab run --config base.json --config board.json
```

The `manifest.json` of a run is also a valid configuration file: it repeats that run. See
[Configuration keys](torq_lab_reference.md#configuration-keys).

## Prepare a model: quantize, convert dtypes, fix shapes

These commands write a new model, which you then compile:

| To | Run |
|---|---|
| Quantize an ONNX float32 model to int8, with calibration | `torq-lab quantize static -i model.onnx -o model.int8.onnx` |
| Quantize without calibration | `torq-lab quantize dynamic -i model.onnx -o model.int8.onnx` |
| Quantize only the weights (LLMs) | `torq-lab quantize weights -i model.onnx -o model.w8.onnx --bits 8` |
| Find the layers that lose accuracy when quantized | `torq-lab analyze dynamic -i model.onnx -o report.json` |
| Give a TFLite model static shapes | `torq-lab convert_static tflite -i model.tflite -o model_static.tflite` |

Their options are in [Model preparation commands](torq_lab_reference.md#model-preparation-commands).

## Choose where each operation runs

`torq-lab gen_config` tests each layer of an ONNX model on the NPU, the CSS and the host, and
writes the assignment the compiler then uses. It is `torq-gen-config` under another name: see
[torq-gen-config](torq-gen-config.md).

```shell
$ torq-lab gen_config discover --model model.onnx --output-dir results/ --skip-mode
```

## Explore a model interactively

Run `torq-lab` with no arguments. It asks for a model and the compile options, compiles it, then
offers a menu: run, profile, verify, inspect, gen_config, quantize, recompile. Press Ctrl-D to
quit.

## Use torq-lab from Python

The commands are a Python API:

```python
from pathlib import Path

from torq.lab.pipeline.workflow import ModelPipeline, PipelineConfig

config = PipelineConfig(model_path=Path("model.onnx"), random_inputs=True, reference="onnx")
pipe = ModelPipeline(config)
compile_result, vmfb_path = pipe.ensure_vmfb()   # compiles if needed
run_result = pipe.run(vmfb_path)
comparison = pipe.verify_outputs(run_result)
print(comparison.passed, comparison.reason)
```

See [Python API](torq_lab_reference.md#python-api) for the other classes and functions.
