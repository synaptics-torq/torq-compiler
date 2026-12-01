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

Profile from the source model rather than from a `.vmfb`: the annotated profile needs the debug
information of the compile. Without it, `profile` reports `profile: raw` and writes only the CSV.

Add `--profile-compile` to also get the compiler's estimate of each operation. See
[Performance Profiling](profiling.md) for how to read the profile.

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
| Convert an ONNX model to bf16 | `torq-lab convert_dtype onnx -i model.onnx -o model_bf16.onnx -d bf16 --convert-io` |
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
