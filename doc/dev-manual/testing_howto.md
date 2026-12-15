# Testing How-to Guides

Short recipes for the usual testing tasks. They assume you have done the tutorial of
[Testing](testing.md). For why things work this way, see
[Testing Architecture](testing_architecture.md); for every setting, see
[Testing Reference](testing_reference.md).

## Run tests

Run ``pytest`` from the root of the repository, with the development virtual environment active.

| To run | Command |
|---|---|
| The tests of one folder (e.g. the op tests) | ``pytest tests/ops`` |
| One test plan (a test module) | ``pytest tests/ops/test_tosa_ops.py`` |
| The tests whose name contains a text | ``pytest tests/ops/test_keras_ops.py -k avgpool`` |
| One test | ``pytest "tests/ops/test_tosa_ops.py::test_mlir_files_torq[add-single-rescale.mlir-sim-sl2610-v1]"`` |
| Only the tests CI runs | add ``-m ci`` |
| For another chip | add ``--torq-chips sr200-v1`` (or several: ``--torq-chips sl2610-v1,sr200-v1``) |
| On several processes | add ``-n auto`` (or ``-n 8``) |
| Without the cached results | add ``--recompute-cache`` |
| What CI runs on the C model, for one chip | ``pytest -m ci -n auto --torq-chips sl2610-v1`` (long) |

To see the tests a command would run, add ``--collect-only -q``.

## Run test cases on a board

To run tests on a board (physical or emulated), first ensure adb is working: `adb devices`
lists the board. To start emulated boards, see the
[Run a model on the emulator](../user-manual/torq_lab_howto.md#run-a-model-on-the-emulator). Then acquire a connection
to the board, once (this is persistent across reboots as long as the board name doesn't
change):

```
$ torq-lab boards acquire
```

This writes `~/.config/torq-control.json`, which pytest then uses to find the boards.


Then install the runtime and kernel driver on the board. Using latest build from CI:

```
$ torq-lab boards setup
```

Using a local SoC build, from a local SoC build:

```
$ torq-lab boards setup --soc-build-tree <path/to/soc/build/tree>
```

Without a SoC build, use the files of the `astra-sl-release` artifact of a CI run
(`tools/astra-sl-torq-run-module` and `lib/syna_npu.ko` in `astra-release.tar.gz`):

```
$ torq-lab boards setup --local-runner-path release/tools/astra-sl-torq-run-module \
    --local-ko-path release/lib/syna_npu.ko
```

To test a change to the kernel driver (`runtime/torq_hw/hal/SL2610`) on macOS, build the module
with `scripts/build_soc_ko_macos.sh --from-ci` (needs `brew install make llvm lld` and `gh`)
and pass `--local-ko-path tmp/soc-ko-macos/module/syna_npu.ko`. Run the tests with
`--torq-runtime-hw-type astra_machina`, so they go through `/dev/torq`, and with
`--recompute-cache`: the cached results don't depend on the kernel module. Likewise, to test a
runtime change, build the runner with
`scripts/build_astra_runtime_macos.sh --host-build-dir <host build>` (see "Flow C" in
[](getting_started.md)) and pass
`--local-runner-path tmp/astra-runtime-macos/build/runtime/tools/torq-run-module`.

On a physical board this step is optional. On an emulated board it is needed: the driver
of the guest image doesn't start, so there is no `/dev/torq` until `setup` loads one.
Run it again after each restart of the emulator.

Finally, run the tests. On emulated boards, the default runtime (`sim`) runs on them:

```
$ pytest tests/ops/test_tosa_ops.py -m ci -k add
```

On a physical board, add `--torq-runtime-hw-type astra_machina`.

## Find missing cache maintenance

QEMU doesn't model the CPU caches, so a runtime that forgets to invalidate a buffer the NPU wrote
(or another cache maintenance step) passes on the emulated boards and fails only on the
physical ones, and there only some of the time. To catch it on the emulator, start the boards
with the cache emulation:

```
$ torq-lab emulator start --cache-emulation
$ torq-lab boards setup --local-runner-path <your torq-run-module>
$ pytest -m astra_machina_sl_ci --torq-chips sl2610-v1 --tflite-layer-test-generate-full-model-only
```

Every line the NPU writes then stays stale for the CPU until the runtime invalidates it, so a
missing invalidate fails the test every time, typically with "output is all zero". Buffers the
runtime maps non-cacheable (the uncached dma-buf heap) are not affected. The emulated boards get
another emulator version, so their test results are cached apart from the others.

To see which pages each job cleaned or invalidated, set `TORQ_CACHE_TRACE=1` before
`torq-lab emulator start`, and read the `torq-cache:` lines with `torq-lab emulator logs`.
Writes the CPU doesn't clean before a job are not emulated yet. For how the emulation works, see
`tests/astra_sl_linux/README.md` in `third_party/qemu`.

## Flash a bench board

`torq-lab burn` installs an Astra SDK firmware image on lab boards through U-Boot, when the board
runs an older build (the `test-image-burn.yml` workflow runs it on the CI bench). It needs a bench
set up for it:

- a Linux computer that serves TFTP (default root `/tftproot`) on `eth0` or `eth1`;
- the boards' serial consoles connected to this computer;
- a supported network PDU for each board (NetBooter NP-05, TopPDU, IP9258 or APC),
  reachable directly over HTTP(S);
- `NETBOOTER_USERNAME` and `NETBOOTER_PASSWORD` set to the PDU credentials;
- `pip install "torq-compiler[burn]"`.

Describe the boards in an INI file, one section per board (default `~/cases/env_config.ini`, or
set `CONFIG_PATH`):

```ini
[board1]
serial_port = /dev/ttyUSB0
netbooter_ip = 192.168.1.50
outlet = 1
```

Then flash a firmware build, named by its build version (`YYYYMMDDHHMM`) and profile, from your
firmware file server:

```shell
$ torq-lab burn --astra-version 202611181200 --profile sl2619_oobe_scarthgap \
    --image-base-url https://<firmware server>/
```

or give the URL of the firmware archive (`.zip` or `.tar.gz`) with `--image-url`.

`burn` flashes the first board whose serial port is connected; set `BOARD=all` to flash all of
them, or `BOARD=<section>` for one. `--force-flash` flashes even when the board already runs that
build.

Options (source: `torq-lab burn --help` and `torq.lab.burn.tool`):

| Option | Description |
|---|---|
| `--astra-version YYYYMMDDHHMM` | Firmware build version |
| `--profile PROFILE` | Build profile (default `sl2619_oobe_scarthgap`) |
| `--image-base-url URL` | Firmware file server, with `--astra-version` and `--profile` |
| `--image-url URL` | Firmware archive (`.zip` or `.tar.gz`); overrides the three options above |
| `--force-flash` | Flash even when the board runs the same or a newer build |

| Variable | Description |
|---|---|
| `CONFIG_PATH` | Board configuration file (default `~/cases/env_config.ini`) |
| `BOARD`, `SECTION` | Board to flash: a section name, or `BOARD=all`. Default: the first board whose serial port is connected |
| `TFTP_ROOT` | TFTP root where images are staged (default `/tftproot`) |
| `OUTPUT_DIR` | Logs and `platforminfo.json` (default: current directory) |
| `USE_PDU_AC` | `0` to not power-cycle the board with the NetBooter (default `1`) |
| `NETBOOTER_USERNAME`, `NETBOOTER_PASSWORD` | Credentials for native HTTP PDU power control; no external `netbooter` executable is needed |
| `BUILD_VERSION`, `PROFILE`, `IMAGE_URL`, `IMAGE_BASE_URL`, `FORCE_FLASH` | Defaults of the options |

Each section of the configuration file needs `serial_port`, `netbooter_ip` and `outlet`, and can
set `build_version` and `profile`. Exit codes: `0` flashed or up to date, `1` failure, `11`
configuration error, `12` no answer on the serial console.

## Add a test case

Add the smallest test that shows the feature or the bug. Choose the kind of case from what you
have:

| You have | Add it to | Section |
|---|---|---|
| A Keras layer or small model | ``tests/testdata/keras_ops/<family>.py`` | [Keras model](#keras-model) |
| A PyTorch module or an ONNX graph | ``tests/testdata/torch_ops/<op>.py`` | [PyTorch module or ONNX graph](#pytorch-module-or-onnx-graph) |
| An MLIR file (TOSA, linalg, StableHLO) | ``tests/testdata/tosa_ops/`` (or ``linalg_ops/``, ``stablehlo_ops/``) | [MLIR file](#mlir-file) |
| A whole model, and its layers | the model test of its format, in ``tests/models/`` | [A model and its layers](#a-model-and-its-layers) |
| A compiler behavior to check, without running the model | a regression test in ``tests/compiler/`` | [Compiler regression test](#compiler-regression-test) |
| The output IR or a diagnostic of one pass, on hand-written IR | a lit test in ``tests/compiler/lit/`` | [Pass test (lit)](#pass-test-lit) |

Then run the new tests on both chips, ``--torq-chips sl2610-v1,sr200-v1``.

### Keras model

A family module of ``tests/testdata/keras_ops/`` defines ``CASES``: a dictionary from a case name
to a builder of the Keras model. ``torq.testing.keras_builder`` has the builders:

```python
from torq.testing.keras_builder import layers, sequential, conv2d

CASES = {
    "relu_8x8x4": sequential((8, 8, 4), layers.ReLU()),
    "conv2d_k3x3_s1x1_valid_16x16x2_oc3": conv2d((16, 16, 2), filters=3, kernel_size=(3, 3)),
}
```

- **Name** the case by what it tests: the op, its parameters and the input shape (H x W x C).
  Don't add a copy of an existing model under another name: it would test the same thing twice.
- **Quantization:** each case is tested in int8 and in int16, as ``<name>_int8`` and
  ``<name>_int16``. To test only one, set ``QUANTIZE = "int8"`` in the module, or
  ``"quantize": "int8"`` in the case's ``CONFIG`` entry: the case is then named ``<name>``, with
  no suffix.
- **Settings of one case** (compiler options, tolerances) go in the module's ``CONFIG`` table (see
  [Change the settings of a case](#change-the-settings-of-a-case)).
- **A new family module** also needs its marker, the module name, in ``pytest.ini``.

### PyTorch module or ONNX graph

A module of ``tests/testdata/torch_ops/`` sets ``KIND`` and lists its builders in ``CASES``. A
PyTorch case also gives its input shapes and types in ``IO``:

```python
import torch
import torch.nn as nn

KIND = "torch"

class SimpleModule(nn.Module):
    def forward(self, x):
        return torch.abs(x)

def make_abs():
    return SimpleModule().eval()

IO = {"abs": [[[2, 16], "f32"]]}

CASES = {"abs": make_abs}
```

For an ONNX graph, set ``KIND = "onnx"`` and make the builder return an ``onnx.ModelProto``.
``torq.testing.onnx_builder`` builds small graphs. The model is converted to MLIR when the test
runs, so there is no MLIR file to commit.

Cases that must run on the host or the CSS go in ``tests/testdata/torch_ops_host_css/``.

### MLIR file

Copy the file to ``tests/testdata/tosa_ops/`` (or ``linalg_ops/``, ``stablehlo_ops/``): the file
is the case, and its name is the case name. The function is compiled for Torq and for the CPU,
and the outputs are compared.

The cases of ``tosa_ops`` and ``linalg_ops`` must run on the NPU: they are compiled with
``--torq-disable-host --torq-disable-css``, so a change that moves them to the host fails. Files
that need the host or the CSS go in ``tosa_ops_host_css/`` (or ``linalg_ops_host_css/``).

Files that must run on the CSS go in ``css_ops/``. ``tests/runtime/test_css_mpact.py`` compiles
them with ``--torq-disable-slices`` and has a list of the file names: add the new name there.

### A model and its layers

The model tests turn a model into one test for the full model and one test per layer (or block).
Add the model to the model list of a test plan of ``tests/models/`` that has models of the same
format: TFLite (``test_tflite_*.py``), Keras applications (``test_keras_app.py``), ONNX
(``test_onnx_*.py``, ``test_moonshine_models.py``) or PyTorch (``test_torch_zoo_turbine.py``).

The same layer often appears several times, in one model or in several. The model test plans
remove these duplicates (see
[Testing Architecture](testing_architecture.md#cases-from-models)). Check how many new tests you
added with ``--collect-only -q``.

To try a model without adding a test plan, copy it to ``tests/testdata/onnx_models/`` (or
``tflite_models/``, ``torch_models/``) and run the matching test of ``tests/harness/``, e.g.
``pytest tests/harness/test_onnx_model.py``. These generic tests are not run in CI.

### Compiler regression test

A test of one compiler behavior compiles a model and checks the IR or the diagnostics, without
running it. These tests are in ``tests/compiler/``. The easiest is an MLIR file in
``tests/testdata/linalg_compilation/``: the ``test_linalg_compilation.py`` tests check that it
compiles for each chip. Give the file its
compiler options in a comment:

```
// TORQ_COMPILE_OPTIONS: --torq-flag1 --torq-flag2
```

For other checks, add a test module to ``tests/compiler/``, with a test function that uses the
``torq_compiler`` fixture (the path of ``torq-compile``) and checks the output. Keep these tests fast and give them the ``ci`` marker.

### Pass test (lit)

A lit test runs one pass, or a short pipeline, on hand-written IR with ``iree-opt`` and checks the output with ``FileCheck``. Write one when the input that reaches the pass is hard to produce from a model or an op case, when you need to check the IR rather than the numerical results, or to check a diagnostic. When an op case can show the bug, prefer it: it also checks the results on the simulator.

Add an ``.mlir`` file to ``tests/compiler/lit/``. Its ``RUN:`` lines give the command, and its ``CHECK:`` lines the expected output:

```
// RUN: iree-opt %s --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-assign-lram-addresses))" | FileCheck %s
```

Prefix the command with ``not`` (a lit builtin) when it must fail, and match ``2>&1`` to check its diagnostic. Use FileCheck variables (``[[#ADDR:]]``, ``[[#ADDR+64]]``) rather than absolute addresses, so the test does not depend on the memory layout of the chip.

``tests/compiler/test_lit.py`` runs each file as one ``ci`` test:

```
$ pytest tests/compiler/test_lit.py
$ pytest tests/compiler/test_lit.py -k lram-compaction
```

To run a file with ``lit`` directly, put ``iree-opt`` and ``FileCheck`` of your build in the ``PATH``:

```
$ export PATH=$PWD/../iree-build/third_party/iree/tools:$PWD/../iree-build/third_party/iree/llvm-project/bin:$PATH
$ lit -v tests/compiler/lit/lram-compaction.mlir
```

## Change the settings of a case

| Setting | Keras case | PyTorch / ONNX case | MLIR file |
|---|---|---|---|
| Compiler options | ``CONFIG = {"<name>": {"compiler_options": [...]}}`` | ``CONFIG``, ``compiler_options`` (replaces the default ones) | ``CONFIG`` table of ``test_tosa_ops.py``, ``torq_compiler_options`` |
| Tolerances | ``CONFIG``, ``comparison``: ``{"fp_avg_tol": 0.05}`` | ``CONFIG``, ``comparison`` | a comment: ``// TORQ_FP_AVG_TOL: 0.05`` |
| Range of the random inputs | | ``CONFIG``, ``input_range: [low, high]`` | a comment: ``// TORQ_INPUT_DATA_RANGE: 0 8``, or ``CONFIG`` table, ``tweaked_input_data_range`` |
| Range of one input | | | case settings, ``tweaked_input_data_range_by_input``: ``{-1: (0, 32)}`` for the last input |
| Runtime options | | ``CONFIG``, ``runtime_options`` (e.g. ``["--torq_fill_memory=0xff"]``) | |
| Runtime timeout | | ``CONFIG``, ``sim_runtime_timeout`` (seconds) | |

The tolerance keys are listed in [Testing Reference](testing_reference.md#comparison-settings).
Settings for one quantization of a Keras case go in an ``int8`` or ``int16`` entry of its
``CONFIG``.

## Handle a known failure

**Declare it.** If a test fails because of a bug that your pull request doesn't fix, file an
issue, then add a line to the ``-xfails.txt`` file next to the test module, e.g.
``tests/ops/test_tosa_ops-xfails.txt`` for ``tests/ops/test_tosa_ops.py``:

```
test_mlir_files_torq[add-single-rescale.mlir-sim-sr200-v1] synaptics-torq/torq-compiler-dev#1234
```

A line covers one test: one runtime and one chip. The test is reported ``xfailed`` and not run.
Entries for internal chips or models go in the file of the same name in ``extras/xfail``.

**Skip only a crash.** Skip a case only when running it crashes the test process, or when it has
no reference to compare with. A skipped test never runs, so nobody sees when it passes again.

**Check whether known failures pass again:**

```
$ pytest tests/ops/test_tosa_ops.py --try-xfails --recompute-cache
```

A test that passes is reported ``XPASS``: remove its line. To run only the tests of one issue,
use ``--issue synaptics-torq/torq-compiler-dev#1234``.

**Remove the lines of renamed or removed cases.** The C model CI job fails when a line matches no
test. To check before pushing:

```
$ pytest tests/ops/test_tosa_ops.py -m ci --check-xfails --collect-only
```

### Update the xfail files from a test run

To update many lines at once, record the outcome of every test in a report, then let
``torq.testing.issues`` update the files:

```
$ pytest --try-xfails --save-test-status-report-to=report.json --recompute-cache
$ python3 -m torq.testing.issues update --dry-run --report-path report.json --parent-issue ${PARENT_ISSUE}
```

It removes the lines of the tests that pass, and adds lines for the tests that fail, each with
an issue: an existing child issue of ``PARENT_ISSUE`` with the same error, or a new one. Without
``--dry-run``, it changes the files and creates the issues.

To get the reports from CI, add the ``generate-test-status-report`` label to a pull request. The
CI jobs then run the known failures too, and attach a report to the workflow run. Use
``--run-id ${RUN_ID}`` (the number in the URL of the run) instead of ``--report-path``.

## Choose the CI jobs of a test

A marker on the test function, or on a case, selects the CI jobs that run it:

| Marker | Run by |
|---|---|
| ``ci`` | The C model job, on every pull request |
| ``fpga_ci`` | The AWS FPGA job, in the merge queue and on ``main``; on a pull request, only with the ``test-aws`` label |
| ``astra_machina_sl_ci`` | The Astra Machina board job, in the merge queue and on ``main``; on a pull request, only with the ``test-astra-machina-sl`` label |
| ``host_sim_smoke`` | With ``ci``, also the host_sim smoke job, on every pull request: give it to a fast test that covers a host runtime path (host programs, CSS, relocation), so that ``host_sim`` keeps working |
| ``astra_machina_sr_ci`` | The Astra Machina SR job, in the merge queue and on ``main``; on a pull request, only with the ``test-astra-machina-sr`` label |

A test without these markers runs only when someone selects it.

**A slow test.** If a test is too slow for every pull request, give it the ``release_only``
marker: the C model job then runs it in the merge queue and on ``main``, and on a pull request
only with the ``run-release-only`` label.

**A run too slow for the C model job.** If the run of a case on the C model takes over 100 s in
CI (the ``fixture torq_results_dir`` step in the slowest tests of the C model job's log), or the
whole test is slow while smaller cases check the same computation, add the case to
``tests/sim-compile-only.txt``, with the runtime as ``*`` and the chip only if the run is
slow on that chip only. Its test function must take its compile (``torq_compiled_model``) and its
reference as parameters, call ``compile_only_on_sim(request)`` first, and get its results with
``request.getfixturevalue`` (see ``tests/models/test_onnx_rtdetr.py``). On ``sim`` and
``host_sim``, pytest then only compiles the case, also in the C model job in the merge queue and
on ``main``: the test passes, so the case keeps its compile-time estimates on the dashboard. The
FPGA and Astra Machina jobs still run the case, and compare its outputs with the framework
reference only (``no_cmodel_run``).

**Run a slow case on the C model.** Pass ``--run-slow-model-sim``, and select the case with
``-k``, for example ConvNeXt-Tiny:

```
$ pytest tests/models/test_keras_app.py -m ci --run-slow-model-sim -k convnext_tiny
```

Without ``-k``, the option runs every case of ``tests/sim-compile-only.txt`` that the other options
select. In CI, add the ``run-slow-model-sim`` label to the pull request.

**Update the slow groups.** ``tests/slow-compile.txt`` and ``tests/slow-simulate.txt`` list the
tests whose compile or run is slow or needs much memory: ``--torq-group=slow`` runs them, and
``fast`` the others. ``scripts/update_slow_tests.py`` updates them from the step timings of the
compile and C model jobs of a CI run (their ``cmodel_compile_profiling_logs_*`` artifacts), or of
a local run with ``--torq-step-timings`` (and ``--recompute-cache``, so that the steps are
computed):

```
$ scripts/update_slow_tests.py --run <CI run id>
$ scripts/update_slow_tests.py --step-timings step_timings.json
```

It adds a test whose compile or run took at least 60 s, or whose compile peaked at 3.5 GB or more
(options change the limits); it removes a listed test whose computed steps were all faster, and
keeps the tests it has no computed step for. Review the diff: the times of a loaded CI job vary,
and the jobs of the slow group run fewer tests at a time, so a slow test there can take less than
the limit and still be too slow for the fast group.

**A case that doesn't need the FPGA.** To keep one case of an ``fpga_ci`` test function off the
FPGA job, give the case the ``not_fpga_ci`` marker. For Keras cases, add its name to
``tests/ops/keras_ops-not-fpga-ci.txt``.

## Debug a failing test

- ``--debug-ir`` saves the IR after each compiler pass, in the ``ir`` directory of the compiled
  model (``.pytest_cache/d/versioned_fixtures/torq_compiled_model_dir/...``).
- ``--no-output-capture`` prints the whole output of the compiler and the runtime, not only the
  end of it.
- ``scripts/diff-tensor.py`` shows where the outputs differ: the failing test prints the command.
- ``--recompute-cache`` reruns every step, if you think a cached result is wrong.

## Profile a test

| To get | Add |
|---|---|
| A runtime profile of each test | ``--torq-runtime-profiling-output-dir DIR`` |
| The time of each compiler pass | ``--torq-compile-time-profiling-output-dir DIR`` |
| Where the time and the memory of each test go (compile, reference, run) | ``--torq-step-timings FILE`` |

On an Astra Machina board, add ``--update-astra-runtime`` to the runtime profile to also get a
summary at the end of the session:

```bash
pytest tests/harness/test_onnx_model.py -k <case> \
  --torq-runtime-hw-type=astra_machina \
  --torq-addr root@<board address> \
  --torq-runtime-profiling-output-dir=./profile \
  --update-astra-runtime \
  --recompute-cache
```

``--update-astra-runtime`` copies your local ``torq-run-module`` to a per-user path on the board
(``/home/root/iree-build-soc/<username>/``) and measures the wall time of each run. The session
ends with a **Host Profile Overview** per model, read from the Perfetto traces: ``WALL_TIME`` is
the end-to-end time measured on the host (including SSH), ``OVERALL`` and the rows below it
(DMA, slices, CSS, overlap, idle, host copies) come from the trace on the board. The wall time is
also logged during the test, saved as ``wall_time.txt`` in the test results directory and
attached to the test report as the ``wall_time`` property.
