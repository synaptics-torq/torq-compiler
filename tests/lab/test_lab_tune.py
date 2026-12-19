# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""``torq-lab tune`` contracts (hardware-free).

The candidates go through the real pipeline with the fake ``torq-compile`` of
``_lab_fake_tools``. The fake compiler writes no debug info, so the reading of
the cycle estimate is faked in the CLI tests and tested on its own with fake
dispatches.
"""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from torq.lab.cli import commands as cli
from torq.lab.cli import tuning
from torq.lab.pipeline import io
from torq.lab.profiling.overview import estimated_cycles
from ._lab_fake_tools import write_fake_compile

TOSA_MLIR = """
module {
  func.func @main(%arg0: tensor<1x4xf32>) -> tensor<1x4xf32> {
    return %arg0 : tensor<1x4xf32>
  }
}
"""

DYNAMIC_MLIR = """
module {
  func.func @main(%arg0: tensor<?x4xbf16>) -> tensor<?x4xbf16> {
    return %arg0 : tensor<?x4xbf16>
  }
}
"""

# A fake torq-compile that waits until three builds run at the same time. It
# fails if they do not, so a test can prove that --jobs compiles in parallel.
BARRIER_COMPILE = r"""#!/usr/bin/env python3
import os, sys, pathlib, time
barrier = pathlib.Path(os.environ["FAKE_BARRIER_DIR"])
(barrier / str(os.getpid())).touch()
deadline = time.time() + 10
while len(list(barrier.iterdir())) < 3:
    if time.time() > deadline:
        sys.exit("fewer than 3 builds ran at the same time")
    time.sleep(0.05)
argv = sys.argv[1:]
pathlib.Path(argv[argv.index("-o") + 1]).write_bytes(b"FAKEVMFB")
"""


@pytest.fixture
def fake_tools(tmp_path, monkeypatch):
    compile_tool = write_fake_compile(tmp_path / "tools")
    monkeypatch.setenv("TORQ_COMPILE", str(compile_tool))
    monkeypatch.setattr(tuning, "_estimated_cycles", _fake_cycles)
    return tmp_path


def _fake_cycles(debug_dir):
    # The debug dir is in the work dir of the candidate, which carries its name,
    # so the stream candidates (lower estimate) differ from the baseline.
    return 550 if "stream" in str(debug_dir) else 950


def _write_model(directory):
    model = directory / "model.mlir"
    model.write_text(TOSA_MLIR)
    return model


def _write_candidates(directory, candidates):
    path = directory / "candidates.json"
    path.write_text(json.dumps({"candidates": candidates}))
    return path


def _read_report(work_dir):
    return json.loads((work_dir / "tuning-report.json").read_text())


def test_tune_ranks_by_estimated_cycles(fake_tools, capsys):
    model = _write_model(fake_tools)
    candidates = _write_candidates(fake_tools, [
        {"name": "stream-schedule", "compiler_options": ["--torq-prefetch-algorithm=stream-schedule"]}
    ])
    report_path = fake_tools / "reports" / "tuning.json"

    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "work"),
        "--candidates", str(candidates),
        "--output", str(report_path),
        "--json",
    ])

    assert rc == 0
    printed = json.loads(capsys.readouterr().out)
    saved = json.loads(report_path.read_text())
    assert printed == saved
    assert saved["schema_version"] == 1
    assert saved["chip"] == "SL2610"
    assert [c["name"] for c in saved["candidates"]] == ["baseline", "stream-schedule"]
    assert [c["estimated_cycles"] for c in saved["candidates"]] == [950, 550]
    assert all(c["status"] == "ok" for c in saved["candidates"])
    assert saved["recommended"]["name"] == "stream-schedule"
    stream = saved["candidates"][1]
    assert stream["effective_compiler_options"] == ["--torq-prefetch-algorithm=stream-schedule"]
    # Profiling is passed to torq-compile for the estimate, but it is not in the
    # flags to use again.
    assert "--torq-enable-profiling" in stream["compiler_command"]
    assert "--torq-enable-profiling" not in stream["effective_compiler_options"]
    assert stream["work_dir"].endswith("tune/01-stream-schedule")


def test_tune_errors_when_nothing_compiles(fake_tools, monkeypatch, caplog):
    monkeypatch.setenv("FAKE_RC", "1")
    monkeypatch.setenv("FAKE_STDERR", "boom")
    model = _write_model(fake_tools)
    candidates = _write_candidates(fake_tools, [{"name": "c1", "compiler_options": ["--x"]}])

    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "work"),
        "--candidates", str(candidates),
    ])

    assert rc == 1
    saved = _read_report(fake_tools / "work")
    assert saved["recommended"] is None
    assert all(c["status"] == "error" for c in saved["candidates"])
    assert "boom" in saved["candidates"][0]["error"]
    # The reason is in the message, not only in the report.
    assert "(baseline: ToolError" in caplog.text


def test_tune_rejects_unknown_candidate_schema(fake_tools):
    model = _write_model(fake_tools)
    candidates = fake_tools / "candidates.json"
    candidates.write_text(json.dumps({"not_candidates": []}))
    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "work"),
        "--candidates", str(candidates),
    ])
    assert rc == 1


def test_tune_rejects_slash_in_candidate_name(fake_tools):
    model = _write_model(fake_tools)
    candidates = _write_candidates(fake_tools, [{"name": "a/b", "compiler_options": ["--x"]}])
    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "work"),
        "--candidates", str(candidates),
    ])
    assert rc == 1


def test_tune_uses_builtin_defaults_when_no_candidates(fake_tools):
    model = _write_model(fake_tools)

    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "work"),
    ])

    assert rc == 0
    saved = _read_report(fake_tools / "work")
    # The default candidate list is a JSON file shipped next to tuning.py.
    assert saved["candidates_source"] == str(tuning.DEFAULT_CANDIDATES_PATH)
    shipped = json.loads(tuning.DEFAULT_CANDIDATES_PATH.read_text())["candidates"]
    names = [c["name"] for c in saved["candidates"]]
    # The baseline (default schedule) is always first, then the shipped list.
    assert names == ["baseline", *[c["name"] for c in shipped]]
    assert "stream-tile-budget-100" in names
    assert "stream-matmul-budget-33" in names
    # No DMA burst-size (MTU) candidates: the estimate overrates them.
    assert not any("mtu" in option for c in shipped for option in c["compiler_options"])


def test_tune_parallel_jobs_keep_candidate_order(tmp_path, monkeypatch):
    barrier_compile = tmp_path / "tools" / "torq-compile"
    barrier_compile.parent.mkdir(parents=True)
    barrier_compile.write_text(BARRIER_COMPILE)
    barrier_compile.chmod(0o755)
    (tmp_path / "barrier").mkdir()
    monkeypatch.setenv("TORQ_COMPILE", str(barrier_compile))
    monkeypatch.setenv("FAKE_BARRIER_DIR", str(tmp_path / "barrier"))
    monkeypatch.setattr(tuning, "_estimated_cycles", _fake_cycles)
    model = _write_model(tmp_path)
    names = ["c1", "c2", "c3", "c4"]
    candidates = _write_candidates(tmp_path, [
        {"name": name, "compiler_options": [f"--{name}"]} for name in names
    ])

    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(tmp_path / "work"),
        "--candidates", str(candidates),
        "--jobs", "3",
    ])

    assert rc == 0
    saved = _read_report(tmp_path / "work")
    assert saved["jobs"] == 3
    assert [c["name"] for c in saved["candidates"]] == ["baseline", *names]
    assert all(c["status"] == "ok" for c in saved["candidates"])


def test_tune_auto_jobs_uses_cpus_but_not_more_than_builds(fake_tools, monkeypatch):
    model = _write_model(fake_tools)
    candidates = _write_candidates(fake_tools, [{"name": "c1", "compiler_options": ["--c1"]}])

    monkeypatch.setattr(tuning.os, "cpu_count", lambda: 64)
    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "many-cpus"),
        "--candidates", str(candidates),
        "--jobs", "auto",
    ])
    assert rc == 0
    # Two builds (baseline + c1): no more workers than builds.
    assert _read_report(fake_tools / "many-cpus")["jobs"] == 2

    monkeypatch.setattr(tuning.os, "cpu_count", lambda: 1)
    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "one-cpu"),
        "--candidates", str(candidates),
        "--jobs", "auto",
    ])
    assert rc == 0
    assert _read_report(fake_tools / "one-cpu")["jobs"] == 1


@pytest.mark.parametrize("jobs", ["0", "many"])
def test_tune_rejects_bad_jobs_value(fake_tools, jobs):
    model = _write_model(fake_tools)
    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "work"),
        "--jobs", jobs,
    ])
    assert rc == 1


def test_tune_rejects_output_over_model_with_default_candidates(fake_tools):
    model = _write_model(fake_tools)
    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "work"),
        "--output", str(model),
    ])
    assert rc == 1
    assert model.read_text() == TOSA_MLIR


def test_tune_imports_the_model_once(fake_tools, monkeypatch):
    onnx_path = fake_tools / "model.onnx"
    onnx_path.write_bytes(b"fake-onnx")
    calls = []

    def fake_convert(src, out, timeout=300):
        Path(out).write_text(TOSA_MLIR)
        calls.append(Path(out))

    monkeypatch.setattr("torq.lab.model_tools.importers.onnx.convert_onnx_to_mlir", fake_convert)
    candidates = _write_candidates(fake_tools, [
        {"name": "c1", "compiler_options": ["--c1"]},
        {"name": "c2", "compiler_options": ["--c2"]},
    ])

    rc = cli.main([
        "tune", str(onnx_path),
        "--work-dir", str(fake_tools / "work"),
        "--candidates", str(candidates),
        "--jobs", "3",
    ])

    assert rc == 0
    # One import for the three builds, into the top work dir.
    assert calls == [fake_tools / "work" / "model.mlir"]
    saved = _read_report(fake_tools / "work")
    shared = str((fake_tools / "work" / "model.mlir").resolve())
    assert all(shared in c["compiler_command"][1] for c in saved["candidates"])
    assert not any((fake_tools / "work" / "tune").glob("*/*.mlir"))


def test_tune_sets_a_default_build_timeout(fake_tools, monkeypatch):
    seen = []

    def fake_tune(config, candidates_path, report_path, jobs):
        seen.append(config.timeout)
        raise tuning.LabError("stop")

    monkeypatch.setattr(cli, "tune", fake_tune)
    model = _write_model(fake_tools)
    cli.main(["tune", str(model), "--work-dir", str(fake_tools / "a")])
    cli.main(["tune", str(model), "--work-dir", str(fake_tools / "b"), "--timeout", "30"])
    assert seen == [600, 30]


def test_tune_print_plan_lists_candidates_without_side_effects(fake_tools, capsys):
    model = _write_model(fake_tools)
    work = fake_tools / "work"

    rc = cli.main(["tune", str(model), "--work-dir", str(work), "--print-plan"])

    assert rc == 0
    out = capsys.readouterr().out
    assert out.startswith(f"Plan: tune {model}")
    shipped = json.loads(tuning.DEFAULT_CANDIDATES_PATH.read_text())["candidates"]
    for index, name in enumerate(["baseline", *[c["name"] for c in shipped]]):
        assert f"{name}: " in out
        assert str(tuning.candidate_work_dir(work, index, name)) in out
    assert not work.exists()


@pytest.mark.parametrize("option, reason", [
    ("--profile-compile", "every build is already profiled"),
    ("--no-auto-debug", "does not run the auto-debug"),
    ("--reuse-work-dir", "deletes the builds of an earlier run"),
])
def test_tune_refuses_options_it_cannot_use(fake_tools, caplog, option, reason):
    model = _write_model(fake_tools)
    work = fake_tools / "work"

    rc = cli.main(["tune", str(model), "--work-dir", str(work), option])

    assert rc == 2
    assert f"tune does not use {option}: " in caplog.text
    assert reason in caplog.text
    assert not work.exists()


def test_tune_deletes_the_builds_of_an_earlier_run(fake_tools):
    model = _write_model(fake_tools)
    work = fake_tools / "work"
    candidates = _write_candidates(fake_tools, [{"name": "c1", "compiler_options": ["--c1"]}])
    argv = ["tune", str(model), "--work-dir", str(work), "--candidates", str(candidates)]
    assert cli.main(argv) == 0
    assert (work / "tune" / tuning.BUILDS_MARKER).is_file()
    # Files of the earlier run: an old debug file of the baseline (it would be read
    # with the new one) and the build of a candidate that is not in the list now.
    old_debug = work / "tune" / "00-baseline" / "debug" / "main_dispatch_9_old.mlirb"
    old_build = work / "tune" / "05-removed" / "model.vmfb"
    for path in (old_debug, old_build):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"old")

    assert cli.main(argv) == 0

    assert not old_debug.exists()
    assert not old_build.parent.exists()
    assert (work / "tune" / tuning.BUILDS_MARKER).is_file()
    assert _read_report(work)["candidates"][0]["status"] == "ok"


def test_tune_keeps_a_tune_directory_it_did_not_make(fake_tools, caplog):
    model = _write_model(fake_tools)
    work = fake_tools / "work"
    user_file = work / "tune" / "notes.txt"
    user_file.parent.mkdir(parents=True)
    user_file.write_text("mine")

    rc = cli.main(["tune", str(model), "--work-dir", str(work)])

    assert rc == 1
    assert "was not made by torq-lab tune" in caplog.text
    assert user_file.read_text() == "mine"


def _fail_to_delete(path, *args, **kwargs):
    raise OSError("Device or resource busy")


def test_tune_stops_when_the_builds_cannot_be_deleted(fake_tools, monkeypatch, caplog):
    model = _write_model(fake_tools)
    work = fake_tools / "work"
    old_debug = work / "tune" / "00-baseline" / "debug" / "main_dispatch_9_old.mlirb"
    old_debug.parent.mkdir(parents=True)
    old_debug.write_bytes(b"old")
    (work / "tune" / tuning.BUILDS_MARKER).write_text("")
    monkeypatch.setattr(tuning.shutil, "rmtree", _fail_to_delete)

    rc = cli.main(["tune", str(model), "--work-dir", str(work)])

    # The old .mlirb must not be read with the new builds: tune stops instead.
    assert rc == 1
    assert "cannot delete the builds of an earlier run" in caplog.text
    assert "Device or resource busy" in caplog.text
    assert not (work / "tuning-report.json").exists()


def test_tune_checks_the_io_shapes_once(fake_tools, monkeypatch):
    calls = []
    original = io.dynamic_io_types

    def counting_dynamic_io_types(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(io, "dynamic_io_types", counting_dynamic_io_types)
    model = _write_model(fake_tools)
    candidates = _write_candidates(fake_tools, [
        {"name": "c1", "compiler_options": ["--c1"]},
        {"name": "c2", "compiler_options": ["--c2"]},
    ])

    rc = cli.main([
        "tune", str(model),
        "--work-dir", str(fake_tools / "work"),
        "--candidates", str(candidates),
        "--jobs", "3",
    ])

    assert rc == 0
    # One check for the three builds: the check parses the full model.
    assert len(calls) == 1


def test_tune_stops_once_on_dynamic_io_before_any_build(fake_tools, caplog):
    model = fake_tools / "dynamic.mlir"
    model.write_text(DYNAMIC_MLIR)
    work = fake_tools / "work"

    rc = cli.main(["tune", str(model), "--work-dir", str(work)])

    assert rc == 1
    assert caplog.text.count("dynamic dimension(s) in its entry function I/O") == 1
    assert not (work / "tune").exists()


def _cycles_by_candidate(debug_dir):
    # The debug dir is in the work dir of the candidate, which carries its name.
    if "broken" in str(debug_dir):
        raise tuning.LabError("no cycles")
    return 800 if "fast" in str(debug_dir) else 1000


def _cycles_without_baseline(debug_dir):
    if "baseline" in str(debug_dir):
        raise tuning.LabError("no cycles")
    return 800


def test_tune_reports_the_change_vs_the_baseline(fake_tools, monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(tuning, "_estimated_cycles", _cycles_by_candidate)
    model = _write_model(fake_tools)
    work = fake_tools / "work"
    candidates = _write_candidates(fake_tools, [
        {"name": "fast", "compiler_options": ["--fast"]},
        {"name": "broken", "compiler_options": ["--broken"]},
    ])

    rc = cli.main(["tune", str(model), "--work-dir", str(work), "--candidates", str(candidates)])

    assert rc == 0
    saved = _read_report(work)
    assert [c["vs_baseline_percent"] for c in saved["candidates"]] == [0.0, -20.0, None]
    assert saved["recommended"]["vs_baseline_percent"] == -20.0
    assert "fast: estimated cycles 800 (-20.0% vs baseline, compile" in caplog.text
    assert "baseline: estimated cycles 1000 (compile" in caplog.text
    assert "Fewest estimated cycles: fast (800; -20.0% vs baseline, compile" in caplog.text


def test_tune_has_no_change_vs_the_baseline_when_the_baseline_fails(fake_tools, monkeypatch, caplog):
    caplog.set_level("INFO")
    monkeypatch.setattr(tuning, "_estimated_cycles", _cycles_without_baseline)
    model = _write_model(fake_tools)
    work = fake_tools / "work"
    candidates = _write_candidates(fake_tools, [{"name": "fast", "compiler_options": ["--fast"]}])

    rc = cli.main(["tune", str(model), "--work-dir", str(work), "--candidates", str(candidates)])

    assert rc == 0
    saved = _read_report(work)
    assert [c["vs_baseline_percent"] for c in saved["candidates"]] == [None, None]
    assert "fast: estimated cycles 800 (compile" in caplog.text


# -- reading the cycle estimate (fake dispatches) ------------------------


def _op(**cycles):
    attributes = {name.replace("_", "-"): SimpleNamespace(value=value) for name, value in cycles.items()}
    return SimpleNamespace(attributes=attributes)


def _workunit(start, end):
    return SimpleNamespace(
        start_operation=_op(torq_start_time_cycles=start),
        end_operation=_op(torq_end_time_cycles=end),
    )


def test_dispatch_cycles_is_last_end_minus_first_start():
    dispatch = SimpleNamespace(workunits=[
        _workunit(100, 400),
        _workunit(50, 300),
        # A workunit without timing (for example a host op) is skipped.
        SimpleNamespace(start_operation=_op(), end_operation=None),
    ])
    assert estimated_cycles(dispatch) == 400 - 50


def test_dispatch_cycles_without_timing_is_zero():
    dispatch = SimpleNamespace(workunits=[SimpleNamespace(start_operation=_op(), end_operation=_op())])
    assert estimated_cycles(dispatch) == 0


class _FakeDebugInfo:
    """Debug info with the executables of ``dispatches``."""

    dispatches = {"dispatch_0": SimpleNamespace(workunits=[_workunit(0, 200), _workunit(150, 500)])}

    def __init__(self, debug_dir):
        self.dispatch_names = list(self.dispatches)

    def get_dispatch(self, name):
        return self.dispatches[name]


class _FakeMultiDispatchDebugInfo(_FakeDebugInfo):
    """Two executables, as with --torq-disable-dispatch-fusion."""

    dispatches = {
        "dispatch_0": SimpleNamespace(workunits=[_workunit(0, 1000)]),
        "dispatch_1": SimpleNamespace(workunits=[_workunit(0, 500)]),
    }


def _use_debug_info(monkeypatch, debug_info_class):
    fake_module = ModuleType("torq.lab.profiling.debug_info")
    fake_module.DebugInfo = debug_info_class
    monkeypatch.setitem(sys.modules, "torq.lab.profiling.debug_info", fake_module)


def test_estimated_cycles_of_one_dispatch(monkeypatch):
    _use_debug_info(monkeypatch, _FakeDebugInfo)
    assert tuning._estimated_cycles("debug") == 500


def test_estimated_cycles_rejects_more_than_one_executable(monkeypatch):
    # The debug info has the cycles of one call per executable, not the number
    # of calls, so a sum could miss executables that the host calls again.
    _use_debug_info(monkeypatch, _FakeMultiDispatchDebugInfo)
    with pytest.raises(tuning.LabError, match="2 executables"):
        tuning._estimated_cycles("debug")
