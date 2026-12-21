# torq.lab developer guide

`torq.lab` is the generic compile / run / verify / profile / tune orchestration layer around `torq-compile` and `torq-run-module`. It is exposed three ways: the `torq-lab` command line, a no-argument interactive session, and an importable Python package. End-user usage is documented in the [torq.lab user guide](https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/torq_lab.html); this page is for people modifying the code.

## Source layout

| Path | Contents |
|------|----------|
| `cli/` | The `torq-lab` command line: `parser.py` (subcommands + option groups), `commands.py` (dispatch, `main()`, delegated-command interception), `tuning.py` (compile-only candidate ranking by estimated cycles + JSON reports), `interactive.py` (the no-argument session), `output.py` (`Plan`/`Summary` dataclasses and their human/JSON formatters). |
| `pipeline/` | `workflow.py` (`PipelineConfig`, `ModelPipeline`, result types, config-file layering), `io.py` (MLIR I/O-spec parsing, input/output materialization, the converted-dtype policy), `artifacts.py` (`describe`, `manifest.json`), `remote.py` (`RemoteTarget`, SSH/ADB transports, remote staging/execution, and the Linux-bridge SR execution), `tools.py` (discovery of the `torq-compile` / `torq-run-module` binaries). |
| `verification/` | `compare.py` (numeric output comparison) and `reference.py` (ONNX/numpy golden-reference generation). |
| `quantization/onnx/` | The `static` / `dynamic` / `weights` quantization and sensitivity-analysis implementations; `cli.py` is the `torq-quantize-model` entry point that `torq-lab quantize` and `torq-lab analyze` delegate to. |
| `model_tools/` | `importers/` (ONNX, TFLite), `shape_conversion/` (`torq-convert-static`), `extraction/` (layer/subgraph extraction). |
| `profiling/` | Host-profile annotation and Perfetto trace rendering (the `[profile]` extra; the module must import cleanly without it). |
| `utils/`, `logging.py`, `metrics.py`, `reporting.py` | Shared helpers. |

`torq/lab/__init__.py` defines the package-wide types no single functional owner takes: `LabError` (base error) and `Case` (named case container).

`remote.py` owns both execution paths: `AstraSLExecutor` runs directly on a board,
and `AstraSRExecutor` runs through a local or SSH SR host configured by `SrBridgeTargetConfig`.
SR / Zephyr uses the bridge path; see
[SR / Zephyr bridge](#sr--zephyr-bridge).

## Core API

Two entry points cover most day-to-day work: the pipeline classes in `torq.lab.pipeline.workflow` (which the CLI handlers call) and the CLI's `main()` (callable in-process).

### Driving the pipeline

```python
from torq.lab.pipeline.workflow import ModelPipeline, PipelineConfig

config = PipelineConfig(
    model_path="mm_add.onnx",       # .onnx/.tflite/.mlir is imported to MLIR first
    work_dir="mm_add-run",
    chip="SL2610",
    runtime_hw_type="sim",           # "astra_machina" for a board build
    input_npy=["mm_add_input.npy"],
    reference="onnx",                # verify against the model's own ONNX reference
)
pipe = ModelPipeline(config)

compile_result, run_result = pipe.compile_run()
print(compile_result.vmfb_path)      # mm_add-run/mm_add.vmfb
print(run_result.outputs[0])         # numpy array; raw .bin files in output_paths

comparison = pipe.verify_outputs(run_result)   # None if no golden/reference is configured
pipe.write_manifest(compile_result=compile_result, run_result=run_result,
                    comparison=comparison, status="ok")

# manifest.json round-trips back into a config, so the run is reproducible:
config2 = PipelineConfig.from_file("mm_add-run/manifest.json")
```

Notes for `workflow.py`:

- `compile()` and `run()` can be called separately; `ensure_vmfb()` returns a pre-compiled VMFB from the work dir instead of recompiling. `profile()` sets `profile_runtime` *before* `ensure_vmfb()` (so a source that needs compiling gets `--torq-enable-profiling` on) and returns `(compile_result, run_result)` with the `RunResult` profiling fields populated.
- `verify_outputs()` compares against explicit goldens if configured, else a generated reference (onnxruntime, falling back to the numpy path), else returns `None`. The `ComparisonResult` it returns carries `.passed` / `.reason`.
- `CompileResult.command` / `RunResult.command` record the exact `torq-compile` / `torq-run-module` argv — the in-tree tests assert on them, so keep the flag spelling stable.

### Running the CLI in-process

Every `torq-lab` command is a `main(argv) -> int` function, so the CLI can be driven from Python with the same exit codes as the shell (`0` ok, `1` error, `2` verification failed):

```python
from torq.lab.cli import commands as lab_cli

rc = lab_cli.main(["verify", "mm_add.onnx", "--work-dir", "mm_add-run",
                   "--random-inputs", "--reference", "onnx"])
```

The delegated mains have the same signature: `lab_cli.main(["quantize", "static", "-i", "model.onnx", ...])` intercepts the task name and forwards `argv[1:]` to the tool's own parser, which is also how `commands.main()` keeps the tools' heavy imports out of parse time.

## Packaging

`torq.lab` ships in the `torq-compiler` wheel:

- Optional dependencies are declared as extras in `compiler/setup.py` (`onnx`, `tflite`, `tf`, `profile`, and `all`), and the features that need them must import them lazily so the base wheel stays lean. A missing extra surfaces as a clear error naming the package.
- Console scripts (`torq-lab`, `torq-gen-config`, `torq-quantize-model`, `torq-convert-static`) are registered in `compiler/setup.py`.

## Adding a command

`torq-lab` commands come in two shapes (see `cli/commands.py`):

1. **Native pipeline subcommands** (`compile` / `run` / `verify` / `profile` / `tune` / `inspect`): add the subparser in `cli/parser.py` (`_build_parser`) and a `_cmd_*` handler in `cli/commands.py`. Options flow through `PipelineConfig` (and `RemoteTarget`), which gives you config-file layering (`--config`), `--print-plan`, and `--json`. Subparsers keep `allow_abbrev=False`. `tune` is not in the interactive session menu: it is a batch of builds, not one step of a session.
2. **Delegated standalone tools** (`gen_config` / `quantize` / `analyze` / `convert_static`): the tool implements its own `main()` under `python/torq/...` and registers a console script in `compiler/setup.py`; `commands.main()` intercepts the task name *before* the parser is built so the tool's heavy dependencies (onnxruntime, tensorflow) are not imported at parse time. The delegated groups are listed in the parser epilog, which is how `torq-lab --help` advertises them.

## SR / Zephyr bridge

SR has no network interface. `AstraSRExecutor` in `pipeline/remote.py` runs `torq-cli` on a Linux
host with the board attached over USB, either locally or over SSH. That host is only a bridge: the
board is the inference target. Only `run` and `verify` use this path. Booting Zephyr is an explicit
`burn` step, never part of a run.

`ModelPipeline._run_remote()` passes paths and tensor specs to the executor, not `torq-run-module`
arguments. SR requires static tensor shapes, and it rejects runtime options and profiling.

### Configuration

A `remote.sr` block on a `RemoteTarget` selects this path. The fields are in `SrBridgeTargetConfig`:

| Field | Meaning |
| --- | --- |
| `host_transport` | `local` or `ssh`. `local` requires address `localhost`, port 22 and no `private_key`. |
| `assets_root` | Absolute assets root on the host (holds `hosttool/`, `images/`, `samples/`). Passed to the CLI as `TORQ_CLI_ROOT`. |
| `torq_cli` | Absolute path to the `torq-cli` entry point from the torq-cli wheel. |
| `python` | Absolute Python executable on the host. Runs the host file helper: staging of models, inputs and outputs for `run`, and the `burn --zephyr-image` upload. |
| `console_com` | Nonnegative ttyUSB index. |
| `jtag_cfg` | OpenOCD configuration filename. |
| `workspace_root` | Absolute parent of per-run workspaces; never `/`. |
| `lock_file` | Host-wide bench lock. Defaults to `/var/lock/torq-lab-sr.lock`. |

### Board pools and burn

The pool file (`--sr-board-pool`, default `/etc/torq/astra-sr-pool-config.json`) lists the SR
hosts. `boards setup-for-ci --backend sr-cli` and `boards acquire` write a control file holding the
pool and any reservation; later commands read the hosts from it. A board with no `torq>` prompt is
reported as `new`, and acquisition skips it until it is burned.

`torq-lab burn --board-lease <control-file> --sr-board-id <id|all>` initializes boards:

- `--sr-board-id` defaults to the board that the control file reserves (`boards acquire`). A plain
  `boards acquire` only takes a board that already shows the `torq>` prompt; add `--sr-provision`
  to also take a board that does not (connected, not leased), so it can be burned under the lease.
  Without it, a board that was never flashed could not be reserved and then burned. Plain acquire
  stays strict so a run that does not flash never gets a board without a shell.
- If a `torq>` shell already responds, burn only publishes readiness. `--force-flash` always
  flashes, and so does `--zephyr-image`, because an explicit image must run on the board.
- A reserved board is burned under its own lease: `burn` sends the lease with the request, and the
  host flashes the board without releasing it, so no other job can take it in between. This needs a
  `torq-cli` host that accepts `lease` in the `burn` request.
- Flashing starts with an APBL/ROM check: one SPI ping with a 2-second timeout. A ROM reply means
  APBL must be uploaded first. Any other result skips APBL.
- The Zephyr image is then RAM-booted over JTAG, and `torq>` must respond before the board is ready.
- `--zephyr-image <file>` uploads a local image to each host, verifies its size and SHA-256, and
  installs it as the host's default `images/zephyr.bin`. A backup of the default is written to
  `zephyr.bin.bak-torq`.
- `--sr-board-id all` burns each connected board, reports each failure, and exits non-zero if any
  board or host failed.

The host protocol is JSON on stdin/stdout: `TORQ_CLI_ROOT=<assets_root> <torq_cli> pool <action>`,
with actions `discover`, `acquire`, `renew`, `release` and `burn`. Lease tokens go through stdin,
never argv or logs. `acquire` takes an optional `provisioning` flag that also accepts a board that
is not ready yet. `burn` takes an optional `lease` field: with it, the host burns that leased board
and keeps the lease valid (renewed) afterwards; without it, the host takes a lease of its own for
the burn and releases it, so the board must be unreserved.

### Run a model on an SR board

An Astra Machina SR200 board is driven through a Linux host that has the board attached over USB.
Describe the host in a pool file (`pool.json`), then set up the bench:

```shell
$ torq-lab boards setup-for-ci --backend sr-cli --sr-board-pool pool.json \
    --control-file bench-control.json
$ torq-lab burn --board-lease bench-control.json --sr-board-id all
```

`burn` initializes each board: it boots the Zephyr image over JTAG and waits for its `torq>` prompt.
Add `--zephyr-image zephyr.bin` to install a specific image. A board that shows no `torq>` prompt is
not ready, so burn it before running models.

Pass the input and output specs of your model:

```shell
$ torq-lab run model.vmfb --board-lease bench-control.json \
    --input-spec 1x224x224x3xi8 --output-spec 1x1000xi8 --random-inputs
```

`--board-lease` reserves a board from the control file for the run. Compile the model for SR first
with `torq-lab compile model.onnx --chip SR200`.

### torq-cli contract

`torq-cli` is a separately provisioned dependency, not part of the torq-compiler wheel.

The capability query (`--automation-version`) must not touch hardware or write files. torq-lab reads
only its stdout JSON, so stderr warnings are harmless:

```json
{"schema_version": 1, "default_function": "main", "max_outputs": 1,
 "board_pool_version": 1, "data_transport_version": 1}
```

`max_outputs` must be at least the model's output count. `board_pool_version: 1` is needed when a
board lease is used. `data_transport_version: 1` is always needed.

Inference takes absolute host paths, with one `--input` per tensor index in order:

```text
TORQ_CLI_ROOT=<assets_root> <torq_cli>
  --console-com 3 --jtag-cfg ftdi_jtag_m85.cfg
  --work-dir <workspace>
  --model <workspace>/model.vmfb
  --input <workspace>/input_0.bin
  --output-dir <workspace>/outputs
  --result-json <workspace>/result.json
  --request-id <request-id>
  --lock-file <lock_file>
  --timeout <seconds>
  [--pool-lease-stdin]
```

`--pool-lease-stdin` is added when a lease is used; the lease is read from stdin, not argv.

On success the CLI exits 0 and atomically writes `result.json` with `"status": "ok"`,
`"data_transport": "usb-cdc"`, and complete inputs and outputs ordered by zero-based index. Output
paths are relative to the workspace. The model and inputs go over CDC, and outputs come back over
OpenOCD/JTAG. The CLI takes `--lock-file` before any hardware access and bounds all waits by
`--timeout`. It exits nonzero on any failure, missing output, timeout, or cancellation.

### Correctness and artifacts

- torq-lab validates tensor shapes, counts and byte sizes before transfer. It does not quantize or
  reinterpret inputs.
- Each run uses a workspace `sr-<request-id>` under `workspace_root`. Staged files are checked by
  SHA-256 on the host.
- A zero CLI exit is not enough: the result JSON must match. Outputs are checked for count, index,
  size, safe relative path and digest before the pipeline sees them. A failed run never reuses
  outputs from an earlier invocation.
- Failures raise `RemoteStageError` with the stage name. Timeouts and disconnects are not retried.
  Timing fields are unset for SR, so USB and SSH time is not reported as board latency.
- The CLI output, result JSON and argv are saved under `<work-dir>/remote/sr-<request-id>/`. Only
  successful workspaces are removed.

Exit codes: 0 success, 1 execution or infrastructure error, 2 numerical mismatch.

### Validation

`tests/lab/test_lab_remote_bridge.py` runs a fake `torq-cli` in real subprocesses over a simulated
SSH transport. `tests/lab/test_lab_sr_boards.py` covers the pool and burn logic. Hardware acceptance
needs a provisioned SR bench: an explicit burn, a known-good VMFB in local and SSH modes, and
concurrent callers serialized by the lock.
