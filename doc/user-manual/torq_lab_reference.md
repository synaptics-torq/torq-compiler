# torq-lab Reference

The commands, options and files of `torq-lab`, for looking things up. Each section names its
source of truth: when this page and the source disagree, the source is right (and this page needs
a fix). For how they fit together, see [How torq-lab Works](torq_lab.md); for tasks, see the
[How-to Guides](torq_lab_howto.md).

## Commands

Source: `torq-lab --help`.

```shell
$ torq-lab <command> [model] [options]
$ python -m torq.lab <command> [model] [options]     # the same
$ torq-lab                                           # interactive mode
```

| Command | Does |
|---|---|
| `compile` | Compile a model to a `.vmfb` |
| `run` | Compile if needed, then run the model |
| `verify` | Compile and run if needed, then compare the outputs with a reference |
| `profile` | Compile and run if needed, with profiling on; write the profile |
| `tune` | Compile the model with several option sets and recommend the one with the fewest estimated cycles; never runs the model (see [Find the best compiler options](torq_lab_howto.md#find-the-best-compiler-options-for-a-model)) |
| `inspect` | Describe a `.vmfb`, `.mlir`, `.onnx` or work directory, and print the next commands |
| `debug` | Diagnose a compile failure (see [Debugging compile errors](debugging_compile_errors.md)) |
| `gen_config` | Per-layer executor discovery; the same as `torq-gen-config` (see [torq-gen-config](torq-gen-config.md)) |
| `quantize`, `analyze`, `convert_static` | Write a prepared model (see [Model preparation commands](#model-preparation-commands)) |
| `emulator` | Install and run the Astra SL emulator (see [emulator](#emulator)) |
| `boards` | Manage ADB boards and install the runtime on them (see [boards](#boards)) |

`model` is a `.onnx`, `.tflite` or `.mlir` model (imported and compiled when needed) or a `.vmfb`
(`run`, `verify`, `profile`, `inspect`). It can come from `--config` instead. The model
preparation, `emulator` and `boards` commands take no `model`: each has its own options
(`torq-lab <command> --help`).

## Options

Source: `torq-lab <command> --help`. Each group applies to the commands in its title.

**Common** (all model commands)

| Option | Description |
|---|---|
| `--config PATH` | JSON configuration file; repeat to layer them, later wins (see [Configuration keys](#configuration-keys)) |
| `--work-dir DIR` | Work directory (default `./<model-stem>-run`) |
| `--timeout SECONDS` | Time limit of each tool run (compile, run, each remote command), not of the whole command. Default: none; 15 s for each remote command; 600 s for `debug` and for each `tune` build |
| `--reuse-work-dir` | Run into an existing work directory instead of a new one with a suffix |
| `--no-auto-debug` | Don't diagnose a compile failure (the diagnosis compiles again) |

**Target and compile** (`compile`, `debug`, `run`, `verify`, `profile`, `tune`)

| Option | Description |
|---|---|
| `--runtime-hw-type TYPE` | Where the model runs: `sim` (default, the Torq simulator on this computer) or `astra_machina` (a board). Also sets the compile for that target |
| `--chip CHIP` | Chip to compile for, passed as `--torq-hw` (default `SL2610`; see [Compiling Models for Synaptics SoCs](custom_hw.md)) |
| `--compiler-option=OPT` | Extra `torq-compile` option (repeatable) |
| `--dump-ir` | Save the IR after each compiler pass in `<work-dir>/debug/ir` |
| `--dump-phases` | Save the compilation phases in `<work-dir>/phases` |
| `--profile-compile` | Add the compiler's time estimates to the profile |
| `-o, --output PATH` | `compile` only: path of the `.vmfb` (default `<work-dir>/<model-stem>.vmfb`) |
| `--probe`, `--bisect` | `debug` only: try compiler options; compile each ONNX layer alone |

**Run** (`run`, `verify`, `profile`)

| Option | Description |
|---|---|
| `--input-npy PATH` | Input `.npy` file, one per model input, in order |
| `--random-inputs` | Generate random inputs |
| `--seed N` | Seed of the random inputs (default `1234`) |
| `--input-spec SPEC`, `--output-spec SPEC` | Tensor type of each input or output, such as `1x224x224x3xi8`, for a `.vmfb` with no `manifest.json` or `.mlir` next to it |
| `--function NAME` | Function to run (default: read from the model, else `main`) |
| `--runtime-option=OPT` | Extra `torq-run-module` option (repeatable) |
| `--convert-io-dtypes ...` | The `.vmfb` was compiled with `--torq-convert-dtypes --torq-convert-io-dtype`: `all`, `input:IDX`, `output:IDX`, or all but `!input:IDX` / `!output:IDX` |

**Verification** (`verify`)

| Option | Description |
|---|---|
| `--golden PATH ...` | Expected outputs, one `.npy` per output |
| `--reference onnx:PATH` | Compute the expected outputs with this ONNX model; `onnx` alone uses the model's own ONNX source. Default for an `.onnx` model without `--golden` |

The reference runs with ONNX Runtime; when ONNX Runtime can't run a node (some bf16 ops),
`torq-lab` uses its own numpy implementation. Put `--golden` after the model: a model path after
`--golden` is read as one more golden file.

**Board** (`run`, `verify`, `profile`)

| Option | Description |
|---|---|
| `--remote ADDR` | `adb` (first ADB device), an ADB serial, `user@host` or a host name (SSH) |
| `--remote-port PORT` | SSH port (default `22`) |
| `--remote-key PATH` | SSH private key |
| `--remote-runner PATH` | Path of `torq-run-module` on the board (default: the board's `PATH`) |
| `--stage-runner PATH` | Local `torq-run-module` to copy to the board |

## Remote transport API

Source: `torq.lab.pipeline.remote`.

`remote_command_runner_factory(address, timeout=15)` returns the shared SSH or ADB
`RemoteCommandRunner`. Use a currently connected ADB serial to select a specific
device, or an SSH address such as `user@host`. The runner supports:

| Method | Contract |
|---|---|
| `run_cmd(cmd)` | Run a command and return stdout; raises `RemoteCommandError` on failure |
| `run_cmd_result(cmd, timeout=None)` | Return exit code and separate stdout/stderr; non-zero exits are returned |
| `run_cmd_result_with_input(cmd, input_data, timeout=None)` | As above, sending raw bytes on stdin |
| `copy_files(src, dst, ..., timeout=None, check=True)` | Transfer files; `board_dst=True` uploads, otherwise downloads |

For `copy_files`, the default `check=True` returns `None` and raises on failure.
`check=False` returns a `CompletedProcess` with the exit code and separate output
streams. An explicit timeout applies to that operation. With no timeout, ADB
transfers use the runner timeout; quiet SSH/SCP transfers remain unbounded to
preserve the existing large-transfer behavior.

```python
from torq.lab.pipeline.remote import remote_command_runner_factory

with remote_command_runner_factory("adb") as runner:
    result = runner.run_cmd_result(["uname", "-m"])
    if result.returncode:
        raise RuntimeError(result.stderr)
```

**Output** (model commands)

| Option | Description |
|---|---|
| `--print-plan` | Print what the command would do, and stop |
| `--json` | Print the result as one JSON object |

**tune**

| Option | Description |
|---|---|
| `--candidates JSON` | JSON file of option sets to try (default: the built-in `torq/lab/cli/default_candidates.json`) |
| `--jobs N\|auto` | Number of candidates to compile at the same time; `auto`: one per CPU, never more than the number of builds (default `1`) |
| `--output PATH` | Path of the report (default `<work-dir>/tuning-report.json`) |

**inspect**: `--artifact MANIFEST` (read this manifest), `--source MODEL` (read the I/O from this
`.mlir` or `.onnx`), `--function NAME`.

## PDU power API

Source: `torq.lab.burn.netbooter` and `torq.lab.burn.tool`.

`NetBooter` controls NetBooter NP-05, TopPDU, IP9258 and APC devices directly
over HTTP(S), without the external `netbooter` script, curl, Jenkins or monitoring
callbacks. Provide `username` and `password`, or set `NETBOOTER_USERNAME` and
`NETBOOTER_PASSWORD`. The public API has no built-in credentials.

```python
import os
from torq.lab.burn import NetBooter

with NetBooter(
    "192.168.1.50",
    username=os.environ["NETBOOTER_USERNAME"],
    password=os.environ["NETBOOTER_PASSWORD"],
) as pdu:
    family = pdu.identify()        # INFO: auto-detect the PDU family
    states = pdu.status("1 2")     # GET: {1: True/False, 2: True/False}
    # These calls change power; only target outlets reserved for this test.
    pdu.set_power([1, 2], False)   # OFF, then verify each outlet
    pdu.set_power([1, 2], True)    # ON, then verify each outlet
```

Outlets are one-based integers, a whitespace-separated string or a sequence
of integers. Multiple outlets are handled sequentially. `pdu_type` can be
`auto` (default), `netbooter`, `toppdu`, `ip9258` or `apc`. HTTP requests have
a per-request `timeout` (default 10 seconds). State verification polls for
`verify_timeout` seconds (default 10), with `poll_interval` defaulting to
0.5 seconds; an in-flight HTTP request is still bounded by its request timeout.
Network, authentication, unrecognized responses and unconfirmed state changes
raise `NetBooterError`. Invalid configuration raises `ValueError`.
Failed writes are not repeated automatically because the NetBooter relay
endpoint toggles the current state. The context manager logs out APC sessions.

PDU requests bypass proxy environment variables and reject cross-origin
redirects. Use legacy HTTP devices only on a trusted lab network.

`netbooter_ac_cycle(...)` now uses this controller for OFF/ON, keeping its
existing power-off/power-on delays. It accepts `username`, `password`,
`pdu_type` and `http_timeout`. Its old `env_script` argument is deprecated
and no longer configures PDU control: configure credentials in Python or
the process environment instead.

`netbooter_ac_cycle_and_wait_for_adb(...)` accepts the same PDU options, then
uses the shared ADB discovery API. Its `env_script` configures only ADB.
The ADB deadline starts after the ON operation is verified and includes the
initial boot wait. Nonzero ADB results and missing/offline devices are retried;
ADB launch errors and command timeouts propagate immediately.

## Exit codes

Source: `torq.lab.cli.commands`.

| Code | Model commands | `debug` |
|---|---|---|
| `0` | Success; for `verify`, the outputs match | The model compiles |
| `1` | A tool failed, or `verify` has no reference | Diagnosed failure |
| `2` | `verify`: the outputs don't match the reference (or there are none) | Invalid usage |

## How inspect finds a model's description

Source: `torq.lab.pipeline.artifacts.describe`. `inspect`, `run` and `verify` take the function,
inputs and outputs of a `.vmfb` from the first source that has them, and `inspect` shows which:

1. the manifest given with `--artifact`;
2. a `manifest.json` next to the model;
3. a `.mlir` or `.onnx` next to the `.vmfb`, or given with `--source`;
4. `--input-spec` and `--output-spec`.

If none names the function, it is `main` (shown as a guess).

## Model preparation commands

Source: `torq-lab <command> --help`. Each command is also installed as its own tool, with the same
options: `torq-quantize-model`, `torq-convert-static`.

**`quantize static -i IN -o OUT`**: int8 with calibration (`-o` defaults to `<in-stem>.int8.onnx`).

| Option | Description |
|---|---|
| `--num-calib N` | Number of random calibration samples (default 20) |
| `--per-channel` | Per-channel weight quantization |
| `--full-integer` | Integer model inputs and outputs (no input Q, no output DQ) |
| `--quant-format {qdq,qoperator,hybrid}` | ONNX quantization format (default `qdq`); `hybrid` uses `qoperator` for the ops it supports well and `qdq` for the others |
| `--quant-dtype A8W8` | Activation and weight types (only `A8W8`) |
| `--quantize-only-ops OPS ...`, `--quantize-only-nodes NODES ...` | Quantize only these op types or nodes |
| `--exclude-nodes NODES ...` | Don't quantize these nodes (for example the list `analyze` writes) |

**`quantize dynamic -i IN -o OUT`**: int8 without calibration, with ONNX Runtime. Options:
`--quantize-only-ops`, `--quantize-only-nodes`, `--exclude-nodes`, `--skip-preprocess`,
`--uint8-weights`, `--per-tensor`.

**`quantize weights -i IN -o OUT`**: weight-only int4 or int8 quantization of `MatMul`
weights, for LLMs. Needs `--bits` or `--config`.

| Option | Description |
|---|---|
| `--bits {4,8}` | Bit width for uniform weight quantization |
| `--block-size N` | Block size (default 32) |
| `--config PATH` | Per-layer bit widths, written by `analyze weights`. Set an entry in `layers` to `null` to skip that layer. Omitted layers use `default`. |
| `--dequantize-weights` | Write dequantized weights back as FP32 (no DQ nodes) |
| `--skip-layers SUBSTR ...` | Leave these layers alone (for example `lm_head`) |

**`analyze {static,dynamic,weights} -i IN -o REPORT`**: how much accuracy each node (or layer)
loses when quantized. `static` and `dynamic` take `--exclude-output PATH` and `--exclude-class
{MEDIUM,HIGH,CRITICAL}` (default `HIGH`) to write the list of nodes for `--exclude-nodes`, plus
`--op-types` (default `MatMul Gemm`), `--skip-nodes`, `--calibration-data NPZ` and `--seed`.
`weights` needs `--embeddings NPY` and writes the per-layer configuration with
`--config-output PATH`; see `torq-lab analyze weights --help` for its prompt and threshold
options.

:::{important}
Since **Torq v3.0.0** `quantize weights` accepts only 4 or 8 bits. Replace a legacy layer entry such as `"lm_head": {"bits": 16}` with `"lm_head": null`. For BF16 without weight quantization, compile the original model with `--torq-convert-dtypes`.
:::

Use the original FP32 ONNX model for weight quantization and sensitivity analysis. `analyze weights --bits 16` simulates BF16 rounding in an FP32 graph. Pytest's `--fake-quantize` option still rounds initializer values while preserving their original ONNX dtypes.

:::{important}
**Torq v3.0.0** removes ONNX dtype conversion commands. Pass `--torq-convert-dtypes` at compile time, and add `--torq-convert-io-dtype` to narrow the public inputs and outputs. See [Model conversion](model_conversion.md).
:::

**`convert_static tflite -i IN -o OUT`**: give a TFLite model its default static shapes. Needs the
`tf` extra.

## emulator

Source: `torq-lab emulator <command> --help`.

| Command | Does |
|---|---|
| `install` | Download and install QEMU |
| `image pull astra-sl` | Download the Astra SL board image |
| `start` | Start emulated boards and wait until ADB reaches them; prints `adb_devices=...` |
| `status` | Show each board (zero-based ID), its QEMU process and its ADB and SSH ports |
| `logs [ID] [-f]` | Print the QEMU and console log of a board (default `0`); `-f` follows it |
| `serial [ID]` | Attach to the serial console of a running board (Ctrl+] detaches) |
| `stop` | Stop the emulated boards |

| Option | Commands | Description |
|---|---|---|
| `--release TAG` | `install`, `image pull` | Release to download from (default `snapshot`) |
| `--archive PATH` | `install`, `image pull` | Install from a local `.tar.gz` or `.zip` |
| `--output-dir DIR` | `install`, `image pull` | Where to install (default `$XDG_CACHE_HOME/torq/emulator`, or `~/.cache/torq/emulator`) |
| `--num-instances N` | `start` | Number of boards (default 1) |
| `--adb-port-base PORT`, `--ssh-port-base PORT` | `start` | First ADB and SSH ports (default 5555 and 2222, one more per board) |
| `--image DIR` | `start` | Image directory (default: the installed `astra-sl`) |
| `--qemu-bin-dir DIR` | `start` | Directory of `qemu-system-aarch64` (default: the installed one) |
| `--cache-emulation` | `start` | Emulate a CPU data cache that keeps what the NPU writes stale until the guest invalidates it, to find missing cache maintenance (see [Testing How-to Guides](../dev-manual/testing_howto.md#find-missing-cache-maintenance)) |
| `--fast-sleep` | `start` | Run QEMU with `-icount shift=0,sleep=off`: idle guests jump to their next timer instead of waiting. Guest time then runs ahead of the host (the guest's daily cleanup can delete `/tmp` files after a few hours), and each idle board keeps a host CPU busy. Default: `sleep=on`. |
| `--timeout SECONDS` | `start` | How long to wait for ADB (default 600) |
| `--log-dir DIR` | all but `install`, `image` | Logs and process state (default `~/.cache/qemu_logs`); give the same to every command |

Environment variables `QEMU_COUNT`, `ADB_PORT_BASE`, `SSH_PORT_BASE`, `QEMU_BUILD_DIR` and
`QEMU_LOG_DIR` set the same defaults; options override them.

While the boards boot, `start` hashes the emulator files: the version it writes to each board, so
that test results are shared only between boards with the same emulator. A QEMU or image directory
with an `archive.sha256` file counts by that hash of the archive it was extracted from instead (the
CI test images write it); delete the file after changing the files.

With `--fast-sleep`, `start` first reads the disk image into the host's page cache: disk reads
during the boot would make guest time race ahead, and the boot could freeze.

`start` boots a board again when its boot froze (systemd's `Freezing execution`), at most twice,
within the `--timeout` limit; the log of each frozen boot is kept as `<ID>.frozen-<N>.log` in the
log directory. While the boards boot, `start` also writes `boot-stats.log` there: each second,
the host and guest time of each board, its QEMU's CPU time and disk reads, and the host's I/O and
CPU pressure and memory (Linux only); then how long the read and the hash took, each board's boot
time and guest uptime, and how much of the disk image was in the page cache. It helps find out why
a boot is slow.

## boards

Source: `torq-lab boards <command> --help`. These commands work on ADB boards, physical or
emulated. The other `boards` commands are for the Synaptics CI.

| Command | Does |
|---|---|
| `acquire` | Record an allocation: all boards that `adb devices` lists as `device`, or those given with `--adb-device SERIAL` (repeatable) |
| `wait` | Check that the boards of the allocation are connected and ready |
| `setup` | Install supplied runtime artifacts on each board: runner, kernel module, and/or runtime wheel |
| `connect` | Open a shell on a free board; the board is locked until the shell exits |
| `release` | Delete the allocation (doesn't stop emulators or uninstall anything) |

The allocation is in `~/.config/torq-control.json`; every command takes `--control-file PATH`
for another one. Release an allocation before acquiring a new one in the same file.

`setup` takes the runtime from one of:

| Option | Source |
|---|---|
| none | The `snapshot` release |
| `--release TAG` | A release |
| `--archive PATH` | A local `astra-release.tar.gz` |
| `--local-runner-path PATH` (and `--local-ko-path PATH`) | Your own `torq-run-module` (and kernel module); without `--local-ko-path` the driver isn't changed |
| `--local-runtime-wheel-path PATH --remote-venv-path PATH` | Install a local `torq-runtime` wheel into the existing virtual environment on each board; the wheel is force-reinstalled without dependency changes and its import is checked |

`--repo OWNER/REPO` downloads from another repository (default
`synaptics-torq/torq-compiler`). The local wheel can be combined with local runner or kernel-module
paths, but not with release, archive, run, or repository download options. For example:

```shell
torq-lab boards setup \
  --local-runtime-wheel-path ./torq_runtime.whl \
  --remote-venv-path /home/torq-examples/.venv
```

Python callers that already hold a board lease can pass their existing remote
runner to `BoardsControl.setup_board(..., runner=runner)`. This skips acquiring
a second board lock and leaves runner cleanup to the caller. Passing a
`command_results` list collects each command and transfer result; this is useful
when the caller needs to preserve per-step logs. `remote_ko_path` selects the
kernel-module staging path.

## Configuration keys

Source: `PipelineConfig` in `torq.lab.pipeline.workflow` and `RemoteTarget` in
`torq.lab.pipeline.remote`. A configuration file is a JSON object with these keys, the same names
as the options:

| Key | Option |
|---|---|
| `model_path`, `work_dir` | `model`, `--work-dir` |
| `chip`, `runtime_hw_type` | `--chip`, `--runtime-hw-type` |
| `compiler_options`, `runtime_options` | `--compiler-option`, `--runtime-option` (lists) |
| `function`, `timeout`, `reuse_work_dir` | `--function`, `--timeout`, `--reuse-work-dir` |
| `random_inputs`, `input_seed`, `input_npy` | `--random-inputs`, `--seed`, `--input-npy` (list) |
| `input_specs`, `output_specs`, `convert_io_dtypes` | `--input-spec`, `--output-spec`, `--convert-io-dtypes` (lists) |
| `expected_output_npy`, `reference` | `--golden` (list), `--reference` |
| `dump_ir`, `dump_phases`, `profile_compile` | `--dump-ir`, `--dump-phases`, `--profile-compile` |
| `remote.address`, `remote.port`, `remote.private_key` | `--remote`, `--remote-port`, `--remote-key` |
| `remote.remote_runner_path`, `remote.stage_runner` | `--remote-runner`, `--stage-runner` |
| `gen_config.*` | Options of `torq-gen-config` only (for example `skip_mode`, `collect_timing`); `torq-lab` ignores them |

## Work directory

Source: `torq.lab.pipeline.workflow`.

```
<work-dir>/
├── <model-stem>.mlir   # the imported model (ONNX and TFLite)
├── <model-stem>.vmfb   # the compiled model
├── manifest.json       # what the run used and produced
├── inputs/             # the inputs, as .bin (and .npy)
├── outputs/            # output_<i>.bin, raw tensors
├── debug/              # compiler debug information; ir/ with --dump-ir; diagnosis files
├── phases/             # --dump-phases
├── profiles/<date>/    # host_profile.csv, Perfetto traces, perfetto_viewer.html
├── remote/             # files staged for a board run
├── tune/.torq-lab-tune # tune: marks tune/ as made by tune, which deletes it at the next run
├── tune/NN-<name>/     # tune: the build of each candidate (00-baseline first)
└── tuning-report.json  # tune: the report
```

`manifest.json` has three parts: `config` (the configuration of the run, usable as a `--config`
file), `results` (the commands, times, outputs, profiles, comparison and diagnosis) and
`artifact` (function, inputs and outputs, chip, compile command, source: what `inspect` reads).
It contains the absolute paths of the run: remove them before sharing it.

## Python API

Source: the modules below.

| Module | Contents |
|---|---|
| `torq.lab.pipeline.workflow` | `PipelineConfig`, `ModelPipeline` (`ensure_vmfb`, `run`, `verify_outputs`, `profile`, `write_manifest`), `load_config` |
| `torq.lab.pipeline.remote` | `RemoteTarget`: pass one to `ModelPipeline` to run on a board |
| `torq.lab.pipeline.artifacts` | `describe(path)`: what `inspect` prints, as an `ArtifactInfo` |
| `torq.lab.verification.compare` | `compare_outputs(observed, expected)`: a `ComparisonResult` with `passed` and `reason` |
| `torq.lab.verification.reference` | `onnx_reference_outputs(model, inputs)`: the reference outputs of an ONNX model |
| `torq.lab` | `LabError`, the base class of the errors |

```python
from torq.lab.pipeline.workflow import PipelineConfig, load_config

config = PipelineConfig.from_file("model-run/manifest.json")         # repeat a run
config = PipelineConfig.from_dict(load_config(["base.json", "board.json"]))
```
