# Testing Reference

The settings, files and CI facts of the test framework, for looking things up. Each section
names its source of truth, the file or command that defines it: when this page and the source
disagree, the source is right (and this page needs a fix). For how these pieces fit together, see
[Testing Architecture](testing_architecture.md).

## Test folders

Source: the folders of ``tests/``. Each folder holds one test plan, with its known failures and
helper modules.

| Folder | What its tests check |
|---|---|
| ``tests/ops/`` | One op or a short op pattern, compiled, run and compared with a reference |
| ``tests/models/`` | A full model, and its layers or blocks |
| ``tests/compiler/`` | One compiler behavior, without running the model |
| ``tests/runtime/`` | The execution paths: host, CSS, heterogeneous runs, the runtime API |
| ``tests/harness/`` | Any model file, layer by layer; for investigations, not in CI |
| ``tests/lab/`` | ``torq-lab`` and its tools, without the compiler |
| ``tests/framework/`` | The ``torq.testing`` plugin |
| ``tests/sweeps/`` | Opt-in sweeps, not run by default |

``tests/testdata/`` holds the cases and models shared by the test plans, and ``extras/tests/`` the
tests of internal models.

## Test names

Source: pytest node IDs.

```
tests/ops/test_tosa_ops.py::test_mlir_files_torq[add-single-rescale.mlir-sim-sl2610-v1]
<test module>             ::<test function>     [<case>-<runtime>-<chip>]
```

- **Case:** the name of a ``Case``, e.g. a file name or a Keras case name with its quantization
  (``avgpool_k3x3_s3x3_valid_10x10x4_int8``).
- **Runtime:** ``sim``, ``host_sim``, ``aws_fpga``, ``host_aws_fpga`` or ``astra_machina``.
- **Chip:** a chip name, e.g. ``sl2610-v1``.

The ``-xfails.txt`` files and the ``-k`` option use these names.

## Markers

Source: ``pytest.ini`` (``pytest --markers`` lists them).

| Marker | Meaning |
|---|---|
| ``ci`` | Run by the C model CI job |
| ``fpga_ci`` | Run by the AWS FPGA CI job |
| ``astra_machina_sl_ci`` | Run by the Astra Machina SL board CI job |
| ``astra_machina_sr_ci`` | Run by the Astra Machina SR board CI job |
| ``release_only`` | Run by the CI jobs in the merge queue and on ``main``; on a pull request only with the ``run-release-only`` label |
| ``not_fpga_ci`` | Not run by the FPGA CI job, even when its test function is ``fpga_ci`` |
| ``no_cmodel_run`` | Not run by the C model CI job, which only compiles it: the jobs on hardware compare its outputs with the framework reference only, not with the C model |
| ``host_sim_smoke`` | Also run by the host_sim smoke job, the only CI job that uses the C model in the host runtime (``host_sim``) |
| ``int8``, ``int16`` | Keras op cases of one quantization |
| ``pooling``, ``conv``, ... | Keras op cases of one family module (the module name) |
| ``layer``, ``full_model`` | Layer and full-model cases of the TFLite model tests |
| ``conv_sweep``, ``gen_config_standalone`` | Opt-in suites, deselected by default (see [More testing](more_testing.md)) |

An explicit ``-m`` replaces the default selection of ``pytest.ini``, which deselects the opt-in
suites.

## Options

Source: ``pytest --help``, section "Custom options". The most used ones:

| Option | What for |
|---|---|
| ``--torq-chips CHIPS`` | The chips to compile for: chip names, comma-separated, or ``all``. Default ``sl2610-v1`` |
| ``--torq-runtime-hw-type TYPES`` | The runtimes: ``sim`` (default, the emulated Astra SL board), ``host_sim`` (the C model on the host), ``aws_fpga`` (the FPGA behind an emulated Astra SL board), ``host_aws_fpga`` (the FPGA in the host runtime), ``astra_machina`` |
| ``--recompute-cache`` | Redo every step, ignoring the cache |
| ``--debug-cache`` | Print why each cached step is reused or redone |
| ``--remote-cache-read STORES``, ``--remote-cache-write STORE`` | Read cached results from stores (directories or ``s3://bucket/prefix``, comma-separated), and write the computed ones to a store. Default ``$TORQ_REMOTE_CACHE_READ``, ``$TORQ_REMOTE_CACHE_WRITE`` |
| ``--test-cache-require FIXTURES`` | Fail a test instead of computing a result of these fixtures (comma-separated) that isn't in the cache; default ``$TORQ_TEST_CACHE_REQUIRE`` |
| ``--torq-step STEP`` | ``compile`` or ``reference``: only the compile (``torq_compiled_model``) or the references (``*reference_results``) of each test, then skip it; ``simulate``: the whole test, with its compile and references from the test cache (fail if they aren't there); ``all`` (default): the whole test |
| ``--torq-group GROUP`` | ``slow``: only the tests of the slow list of the step (``tests/slow-compile.txt`` with ``--torq-step=compile``, ``tests/slow-simulate.txt`` with ``simulate``, either list otherwise); ``fast``: only the others |
| ``--test-cache-summary FILE`` | Append to ``FILE`` (Markdown) how many cached results each test file and fixture reused, fetched from a store and computed |
| ``--try-xfails`` | Run the known failures, and report those that pass (``XPASS``) |
| ``--issue ISSUE`` | Run only the tests of the known failures of an issue |
| ``--check-xfails`` | Fail when a line of an ``-xfails.txt`` file matches no test |
| ``--save-test-status-report-to FILE`` | Write the outcome of each test, for ``torq.testing.issues`` |
| ``--run-slow-model-sim`` | Run on ``sim`` and ``host_sim`` the cases of ``sim-compile-only.txt``, which are otherwise only compiled there; select one with ``-k``, e.g. ``--run-slow-model-sim -k convnext_tiny`` |
| ``--debug-ir [DIR]`` | Save the IR after each compiler pass |
| ``--no-output-capture`` | Print the whole compiler and runtime output |
| ``--extra-torq-compiler-options OPTS`` | Add compiler options to every test |
| ``--torq-verify-ir`` | Verify the IR after each compiler pass (``torq-compile --verify``), which ``torq-compile`` doesn't do by default. It doesn't change the compiled model, so it's not part of the cache key. CI uses it on ``main``, and on PRs with the ``verify-ir`` label |
| ``--torq-compiler-timeout S``, ``--torq-runtime-timeout S`` | Time limits of one compilation and one run (default 300 s and 240 s) |
| ``--torq-runtime-runs N``, ``--torq-runtime-runs-timing median\|min`` | On a board (Astra Machina, emulated, or the FPGA), run each model N times (default 1): the first run is a warm-up, and each timing is the median (default) or the minimum of the other runs. The trace is the one of the fastest run. CI uses 10 runs and the median on Astra Machina, and 3 runs and the minimum on the FPGA, where a slow host stretches single runs |
| ``--torq-runtime-profiling-output-dir DIR`` | Save a runtime profile of each test |
| ``--torq-compile-time-profiling-output-dir DIR`` | Save the time of each compiler pass of each test |
| ``--torq-step-timings FILE`` | Save where the time of each test goes, and its peak memory (resident memory of the worker and of the processes it starts, per step and per test, with ``psutil``), and print the slowest tests and those with the highest memory |
| ``--tflite-layer-test-generate-full-model-only`` | TFLite model tests: only the full models, not their layers |

## Files

| File | Content |
|---|---|
| ``tests/<folder>/test_x-xfails.txt`` | The known failures of ``tests/<folder>/test_x.py``, next to it: ``<test function>[<test parameters>] <issue>`` per line, ``#`` for comments |
| ``extras/xfail/test_x-xfails.txt`` | The same, for internal chips and models |
| ``tests/sim-compile-only.txt``, ``extras/tests/sim-compile-only.txt`` | The cases only compiled on ``sim`` and ``host_sim`` without ``--run-slow-model-sim`` (their run there takes over 100 s, or smaller cases cover a slow one), with the ``no_cmodel_run`` marker on every runtime: ``<test file name>::<test name>`` per line (the file name without its folder), ``*`` as the only wildcard, with the runtime written as ``*``. Their test functions call ``compile_only_on_sim`` (``torq.testing.sim_compile_only``) |
| ``tests/slow-compile.txt``, ``tests/slow-simulate.txt`` (and in ``extras/tests``) | The tests whose compile, or run on the C model, is slow or needs much memory (``--torq-group``): ``<test file name>::<test id>`` per line, ``*`` as the only wildcard, the runtime written as ``*``, ``#`` comments. Kept by hand, and updated by ``scripts/update_slow_tests.py`` |
| ``tests/ops/keras_ops-not-fpga-ci.txt`` | Keras op case names that get the ``not_fpga_ci`` marker |
| ``tests/ops/keras_known_failures.py`` | ``SKIP_TESTS``: Keras op cases that are skipped (they crash the test process) |
| ``tests/testdata/chips/<chip>.json`` | A chip description; ``extras/chips`` for internal chips |
| ``tests/testdata/keras_ops/*.py`` | Keras op cases, see [Keras module](#keras-module) |
| ``tests/testdata/torch_ops/*.py`` | PyTorch and ONNX op cases, see [PyTorch and ONNX module](#pytorch-and-onnx-module) |
| ``tests/testdata/{tosa,linalg,stablehlo}_ops/*.mlir`` | MLIR op cases, see [MLIR file](#mlir-file) |
| ``tests/testdata/*_host_css/`` | Cases that may run on the host or the CSS |
| ``tests/testdata/linalg_compilation/*.mlir`` | Compile-only cases of ``tests/compiler/test_linalg_compilation.py`` |
| ``.pytest_cache/d/versioned_fixtures/`` | The cache; can be deleted at any time |

## Case settings

### Keras module

Source: the docstring of ``tests/ops/keras_ops_models.py``.

| Name | Content |
|---|---|
| ``CASES`` | ``{case name: builder}``; ``builder()`` returns the Keras model (``torq.testing.keras_builder``) |
| ``QUANTIZE`` | The quantizations of every case, default ``("int8", "int16")``: case names ``<name>_int8``, ``<name>_int16``. A single string (``"int8"``) gives one case named ``<name>`` |
| ``DEFAULT_CONFIG`` | Settings of every case of the module |
| ``CONFIG`` | ``{case name: settings}``, with the keys ``quantize`` (as ``QUANTIZE``), ``compiler_options`` (added torq-compile options), ``comparison`` ([comparison settings](#comparison-settings)), ``int8``, ``int16`` (settings of one quantization only) |

### PyTorch and ONNX module

Source: the docstring of ``tests/ops/torch_ops_models.py``. The module is read without being
imported: these names must be plain literals.

| Name | Content |
|---|---|
| ``KIND`` | ``"torch"`` (builders return an ``nn.Module``) or ``"onnx"`` (builders return an ``onnx.ModelProto``) |
| ``CASES`` | ``{case name: builder}``: a function of the module or a ``functools.partial`` of one. Names starting with ``disable`` are skipped |
| ``IO`` | PyTorch only: ``{case name: [[shape, dtype], ...]}``, the example inputs of ``torch.export`` |
| ``CONFIG`` | ``{case name: settings}``, with the keys ``compiler_options`` (replace the default ones), ``runtime_options`` (``torq-run-module`` flags), ``comparison``, ``reference`` (the name of the reference fixture), ``input_range`` (``[low, high]`` of the random inputs), ``sim_runtime_timeout`` (seconds) |

### MLIR file

Sources: ``comparison_config_from_mlir`` and ``input_data_range_from_mlir`` in
``python/torq/testing/iree.py``, the ``CONFIG`` table of ``tests/ops/test_tosa_ops.py``.

- **Tolerances:** comments ``// TORQ_<KEY>: <number>``, with a [comparison setting](#comparison-settings)
  in upper case, e.g. ``// TORQ_FP_MAX_TOL: 0.05``.
- **Range of the random inputs:** a comment ``// TORQ_INPUT_DATA_RANGE: <low> <high>``, with two
  finite numbers and ``low < high``, e.g. ``// TORQ_INPUT_DATA_RANGE: 0 8`` for the shift amounts
  of a shift. The range applies to every input of the function; the upper bound is exclusive for
  integer inputs and boolean inputs ignore it. If the file has several of these comments the last
  one is used, and a malformed one fails the test. The ``tweaked_input_data_range`` of the case
  settings (see below) takes precedence over the comment. With neither, 8 and 16-bit integer
  inputs use their whole range and the other types ``(-40, 40)``.
- **Range of one input:** ``tweaked_input_data_range_by_input`` in the case settings,
  ``{position: (low, high)}``. A negative position counts from the end, so ``{-1: (0, 32)}``
  sets the range of the last input, e.g. an offset that must stay inside a tensor. It takes
  precedence over the two above for the inputs it names; the other inputs keep their range.
- **Other settings of a tosa_ops file:** the ``CONFIG`` table of ``test_tosa_ops.py``,
  ``{file stem or pattern: settings}``. A pattern uses ``*`` and ``?`` (``"identity-*"``).
  The keys are ``torq_compiler_options`` (added), ``torq_compiler_timeout`` and
  ``tweaked_input_data_range`` (``(low, high)`` of the random inputs). Settings under an
  ``"aws_fpga"`` key apply on the FPGA only. Every entry must match a file.
- **linalg_ops** sets its per-file settings in the ``case_config`` of ``test_linalg_ops.py``.
- **Compile-only cases** (``linalg_compilation``): ``// TORQ_COMPILE_OPTIONS: --flag1 --flag2``.

## Comparison settings

Source: ``DEFAULT_COMPARISON_CONFIG`` and ``compare_outputs`` in
``python/torq/lab/verification/compare.py``.

Integer outputs pass when every element differs from the reference by at most ``int_tol``. For
float outputs, the relative difference of an element is
``|observed - expected| / (|observed| + |expected| + epsilon)``; they pass when the fraction of
elements whose relative difference is over ``fp_max_tol`` is at most ``allowed_wrong``.

| Key | Default | Meaning |
|---|---|---|
| ``int_tol`` | 1 | Integers: largest allowed difference |
| ``int_thld`` | 1 | Integers: has no effect, since an element over ``int_tol`` already fails the test |
| ``fp_max_tol`` | 0.01 | Floats: an element over this relative difference is wrong |
| ``allowed_wrong`` | 0 | Floats: largest allowed fraction of wrong elements |
| ``use_abs_tol_gate`` | false | Floats: an element is wrong only if its absolute difference is also over ``fp_abs_tol_frac`` times the largest expected value |
| ``fp_abs_tol_frac`` | 0 | See ``use_abs_tol_gate`` |
| ``fp_avg_tol`` | 0.01 | Floats: the relative difference over which an element is counted in the "number of differences" printed on failure; it doesn't decide the result |
| ``epsilon`` | 1e-6 | Floats: added to the denominator of the relative difference |
| ``allow_all_zero`` | false | Accept an output that is all zeros when the reference is not |
| ``skip_nan_check`` | false | Floats: don't check that NaNs are at the same places |

## CI

Sources: ``.github/workflows/test.yml`` (pull requests and merge queue), ``release.yml``
(pushes), ``test-build.yml`` and the job workflows it calls.

### Jobs

| Job (workflow) | Selection | Runtime, chips | Workers |
|---|---|---|---|
| C model compile (``test-cmodel.yml``) | ``-m ci``; on pull requests ``ci and not release_only``, unless ``run-release-only``; ``--torq-step compile``, ``--torq-group fast`` or ``slow`` | ``sim``; per chip of the ``TEST_CHIPS`` variable, a fast and a slow job | fast 14, slow 4 (``CMODEL_COMPILE_FAST_WORKERS``, ``CMODEL_COMPILE_SLOW_WORKERS``), ``--dist worksteal`` |
| C model references (``test-cmodel.yml``) | As the compile jobs; ``--torq-step reference`` | ``sim``; one job for all the chips | 14 (``CMODEL_REFERENCE_WORKERS``) |
| C model (``test-cmodel.yml``) | As the compile jobs; ``--torq-step simulate``, ``--torq-group fast`` or ``slow`` | ``sim``; per chip, a fast and a slow job, after the compile and reference jobs | fast 16 on 9 emulated boards, slow 4 on 4 (``CMODEL_SIMULATE_FAST_WORKERS``, ``_BOARDS``, ``CMODEL_SIMULATE_SLOW_WORKERS``, ``_BOARDS``) |
| AWS FPGA (``test-aws-fpga.yml``) | ``-m "fpga_ci and not not_fpga_ci"``, plus ``not release_only`` like the C model jobs | ``aws_fpga``; one job per chip of the ``FPGA_TEST_CHIPS`` variable (SL2610 runs on the boards instead) | ``auto``, ``--dist worksteal`` |
| Astra Machina SL (``test-astra-machina-sl.yml``) | ``-m astra_machina_sl_ci``, plus ``not release_only`` like the C model jobs | ``astra_machina``; one job per chip of the ``BOARD_TEST_CHIPS`` variable | 4 |
| host_sim smoke (``test-cmodel.yml``) | ``-m "ci and host_sim_smoke"``, in ``tests/compiler``, ``tests/runtime`` and ``tests/test_torq_wrapper.py`` | ``host_sim``; ``sl2610-v1`` | 8 |
| Astra Machina SR (``test-astra-machina-sr.yml``) | ``-m astra_machina_sr_ci``, plus ``not release_only`` like the C model jobs | ``astra_machina_sr``; one job per chip of the ``SR_BOARD_TEST_CHIPS`` variable | 4 |
| torq-lab (``test-torq-lab.yml``) | ``tests/lab/test_lab_*.py``, without the ``torq.testing`` plugin | none | 1 |

- **When:** the C model, host_sim smoke and torq-lab jobs run on every pull request. The FPGA and board jobs run
  in the merge queue and on pushes, and on a pull request only with their label. They start after
  the C model jobs pass (or are skipped). A failure of the SR board job doesn't block the merge
  queue for now.
- **C model steps:** the compile and reference jobs share their results with the C model jobs
  through the test cache store (see [Testing Architecture](testing_architecture.md#fitting-in-the-time)):
  a test whose compile or reference isn't stored fails there, and a failed compile or reference
  job skips the C model jobs. The slow groups are the tests of ``tests/slow-compile.txt`` and
  ``tests/slow-simulate.txt``. Only the C model jobs upload results to the test dashboard, as the
  batches ``cmodel-<chip>-fast`` and ``cmodel-<chip>-slow``. Without the store (``TEST_CACHE``
  isn't ``true``), the compile and reference jobs are skipped and the C model jobs do every step.
  The repository variables of the Workers column change the workers and the emulated boards of
  each job.
- **Emulated boards:** The shared test action starts the Astra SL emulators for both the C model
  and AWS FPGA jobs and passes their ADB device IDs to bench setup. Each C model job starts the
  boards of its chip, from the image directory that ``test-cmodel.yml`` gives each chip
  (``board_image``); SR200 runs on the Astra SL boards until it has boards of its own.
- **AWS FPGA timing:** The emulated boards multiply FPGA job durations by
  ``aws_fpga.frequency_mhz / npu_frequency_mhz`` from the selected chip configuration.
  After checking out extras, the test action reads this factor with
  ``python3 -m torq.testing.aws_fpga get-timescale --chip-name CHIP``,
  then programs the slot with ``python3 -m torq.testing.aws_fpga load --chip-name CHIP``.
  It passes the factor to the emulator launcher as ``TORQ_TIME_SCALE``.
- **AWS FPGA runs:** each model runs 3 times, and each timing is the minimum of the 2 runs after
  the warm-up (``--torq-runtime-runs=3 --torq-runtime-runs-timing=min``). A single run can be
  many times slower when the emulated board that drives the FPGA gets less of the host's CPU:
  all its events stretch, the host ones too. The job also writes ``--torq-step-timings`` to
  ``step_timings.json`` in the artifact ``aws_fpga_profiling_logs_<chip>``.
- **C model options:** ``--check-xfails``, ``--durations=30``, ``--torq-step-timings``, and
  compile-time profiles, in the compile, reference and C model jobs alike: the options that are
  part of the version of a result must be the same in all of them. The step timings and profiles
  of each job are in the artifact ``cmodel_compile_profiling_logs_<label>``: ``<chip>_compile_fast``
  and ``<chip>_compile_slow`` for the compile jobs, ``reference``, and ``<chip>_fast`` and
  ``<chip>_slow`` for the C model jobs, which have the compile-time profiles of all their tests.
- **Test cache:** with the ``TEST_CACHE`` repository variable, the C model jobs read and write the
  store of shared test results (see [Testing Architecture](testing_architecture.md)); the FPGA and
  board jobs only read it, and require the models the C model jobs compiled and their C model
  outputs (``TORQ_TEST_CACHE_REQUIRE``): a test the C model jobs didn't run fails there. With
  ``skip-test-cmodel``, that means every test whose compile changed. The SR job doesn't require
  them yet. For sr200-v1 the C model jobs compile with an aarch64 host target
  (``_is_emulated_sr200`` in ``python/torq/testing/iree.py``), and the SR job compiles with
  ``--torq-disable-host``, since the board firmware can't load host programs, so the cache keys
  differ. Reusing their models is [#3358](https://github.com/synaptics-torq/torq-compiler-dev/issues/3358).
- **SR host:** the SR job runs in the test container on the Linux PC that is connected to the
  boards, using local transport. The board pool is read from ``/etc/torq/astra-sr-pool-config.json``,
  and ``ASTRA_MACHINA_SR_DOCKER_OPTIONS`` mounts it with the ``torq-cli`` assets and passes through
  the JTAG and console devices; the pool file is only read, so the mount can be read-only. The job
  acquires one board with ``torq-lab boards acquire`` (with ``--sr-provision`` when it flashes) and keeps it pinned until "Release bench",
  instead of leasing a board per test; each test renews the lease. When ``SRSDK_REPOSITORY_URL`` is
  set, the job also flashes the ``zephyr.bin`` built by Forge (``zephyr-sample``) to that board with
  ``torq-lab burn --zephyr-image``, on every run. Without it, the job flashes nothing, and the board
  must already show the ``torq>`` prompt. Tests run with ``-n 4`` on the pinned board; the host's
  bench lock (``lock_file``) serializes the runs on it.
- **All jobs** pass ``--tflite-layer-test-generate-full-model-only``. They check out ``extras``
  at the commit of ``scripts/extras.gitlink`` (update it with ``scripts/pin_extras.sh``), and
  upload their results to the test dashboard.
- **Dashboard link:** on a pull request, the "Dashboard link" job of ``test.yml`` adds each run
  to a comment of ``github-actions`` when the run starts: its commit, its trigger (a push or a
  label) and a link to the dashboard page ``/workflow-runs/<run ID>/``. That page opens the
  session of the run once a job has uploaded results. After a re-run it lists the session of each
  attempt: a re-run of the failed jobs only has their results. The comment keeps the last 30 runs.

### Time limits

| Limit | Value | Set in |
|---|---|---|
| pytest | 80 min (``timeout 4800``); the tests still running are lost | ``.github/actions/tests/action.yml`` |
| C model jobs (compile, references, C model) | 120 min (``timeout-minutes``) | ``test-cmodel-step.yml`` |
| FPGA and board jobs | 50 min (``timeout-minutes``) | the job workflows |
| CodeBuild runner | 60 min | the runner |
| torq-lab job | 20 min | ``test-torq-lab.yml`` |

### Labels

| Label | Effect on a pull request |
|---|---|
| ``test-aws`` | Run the FPGA jobs |
| ``test-astra-machina-sl`` | Run the Astra Machina board job |
| ``test-astra-machina-sr`` | Run the Astra Machina SR board job |
| ``skip-test-cmodel`` | Don't run the C model jobs; the FPGA and board jobs still run if labeled |
| ``no-test-cache`` | Compute every result: the C model jobs read no store, and share their results through a store of the run only; the FPGA and board jobs compute what they need |
| ``skip-test-torq-lab`` | Don't run the torq-lab job |
| ``run-release-only`` | Run the ``release_only`` tests in the C model, FPGA and board jobs |
| ``run-slow-model-sim`` | Run the cases of ``tests/sim-compile-only.txt`` in the C model jobs, which otherwise only compile them, also in the merge queue and on ``main`` (``--run-slow-model-sim``) |
| ``generate-test-status-report`` | Run the known failures too (``--try-xfails``), attach a status report per job, don't fail on test failures |
| ``test-stage-dashboard`` | Upload the results to the staging dashboard instead of production, and link it in the PR comment |
| ``verify-ir`` | Verify the IR after each compiler pass (``--torq-verify-ir``), as on ``main`` |

Adding a label starts a new run; removing one doesn't. Re-running a workflow run reuses the
labels it had when it started.
