# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests for the torq.lab.profiling orchestration helpers and pipeline wiring.

The heavy annotation internals (pandas / perfetto) are faked so these run
without the optional ``[profile]`` extra and without real debug-info fixtures.
The end-to-end annotation of real debug info is exercised by the pytest suite
and the compile-run smoke test, not here.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from torq.lab import LabError
from torq.lab.pipeline.workflow import NPU_FREQUENCY_MHZ, ModelPipeline, PipelineConfig
from torq.lab.profiling import annotate as profiling
from ._lab_fake_tools import write_fake_compile, write_fake_run

TOSA_MLIR = """
module {
  func.func @main(%arg0: tensor<1x4xf32>) -> tensor<1x4xf32> {
    return %arg0 : tensor<1x4xf32>
  }
}
"""


# -- orchestration helpers (faked internals) -----------------------------


def test_perfetto_module_help_matches_documented_invocation():
    pytest.importorskip("google.protobuf")
    result = subprocess.run(
        [sys.executable, "-m", "torq.lab.profiling.perfetto", "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "Convert timeline CSV logs to Perfetto trace" in result.stdout


def test_profiling_helpers_require_extra(tmp_path, monkeypatch):
    # Simulate the [profile] extra being absent: the guard trips before any work.
    monkeypatch.setattr(profiling, "pd", None)
    with pytest.raises(LabError):
        profiling.annotate_run_profile(tmp_path / "d", tmp_path / "h.csv", tmp_path / "p")
    with pytest.raises(LabError):
        profiling.write_compile_trace(tmp_path / "d", tmp_path / "p", 1000)
    with pytest.raises(LabError):
        profiling.write_perfetto_report([], tmp_path / "v.html")


# -- pipeline wiring (faked profiling helpers) ---------------------------


def test_compile_run_profile_runtime_wires_viewer(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_COMPILE_RECORD", str(tmp_path / "c.txt"))
    monkeypatch.setenv("FAKE_RUN_RECORD", str(tmp_path / "r.txt"))
    monkeypatch.setenv("FAKE_OUTPUT_SIZES", str(1 * 4 * 4))
    compile_tool = write_fake_compile(tmp_path / "tools")
    run_tool = write_fake_run(tmp_path / "tools")

    def fake_annotate(debug, host, out_dir, target_frequency_mhz=None, measured_frequency_mhz=None):
        out_dir = Path(out_dir)
        (out_dir / "annotated_profile.xlsx").write_text("x")
        trace = out_dir / "trace.pb"
        trace.write_bytes(b"pb")
        return {"annotated": out_dir / "annotated_profile.xlsx", "trace": trace}

    def fake_report(pb_files, out_html):
        Path(out_html).write_text("<html></html>")
        return Path(out_html)

    monkeypatch.setattr(profiling, "annotate_run_profile", fake_annotate)
    monkeypatch.setattr(profiling, "write_perfetto_report", fake_report)

    model = tmp_path / "model.mlir"
    model.write_text(TOSA_MLIR)
    work = tmp_path / "out"
    # The fake compiler emits no debug info; seed a marker so the "has debug
    # info" gate lets annotation run (compile() keeps existing dir contents).
    (work / "debug").mkdir(parents=True, exist_ok=True)
    (work / "debug" / "info.json").write_text("{}")
    config = PipelineConfig(
        model_path=model, work_dir=work,
        compile_tool=str(compile_tool), run_tool=str(run_tool),
        random_inputs=True, profile_runtime=True,
    )
    pipe = ModelPipeline(config)
    compile_result, run_result = pipe.compile_run()

    profiles = work / "profiles"
    assert run_result.host_profile == profiles / "host_profile.csv"
    assert run_result.trace == profiles / "trace.pb"
    assert run_result.annotated_profile == profiles / "annotated_profile.xlsx"
    assert run_result.perfetto_viewer == profiles / "perfetto_viewer.html"
    assert run_result.perfetto_viewer.exists()

    manifest_path = pipe.write_manifest(compile_result=compile_result, run_result=run_result)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["results"]["run"]["perfetto_viewer"] == str(profiles / "perfetto_viewer.html")


def test_profile_sets_runtime_flag_before_compiling(tmp_path, monkeypatch):
    # profile() must set profile_runtime before ensure_vmfb() compiles a
    # source, so the compile picks up --torq-enable-profiling.
    monkeypatch.setenv("FAKE_COMPILE_RECORD", str(tmp_path / "c.txt"))
    monkeypatch.setenv("FAKE_RUN_RECORD", str(tmp_path / "r.txt"))
    monkeypatch.setenv("FAKE_OUTPUT_SIZES", str(1 * 4 * 4))
    compile_tool = write_fake_compile(tmp_path / "tools")
    run_tool = write_fake_run(tmp_path / "tools")

    def fake_annotate(debug, host, out_dir, target_frequency_mhz=None, measured_frequency_mhz=None):
        out_dir = Path(out_dir)
        (out_dir / "annotated_profile.xlsx").write_text("x")
        trace = out_dir / "trace.pb"
        trace.write_bytes(b"pb")
        return {"annotated": out_dir / "annotated_profile.xlsx", "trace": trace}

    def fake_report(pb_files, out_html):
        Path(out_html).write_text("<html></html>")
        return Path(out_html)

    monkeypatch.setattr(profiling, "annotate_run_profile", fake_annotate)
    monkeypatch.setattr(profiling, "write_perfetto_report", fake_report)

    model = tmp_path / "model.mlir"
    model.write_text(TOSA_MLIR)
    work = tmp_path / "out"
    # The fake compiler emits no debug info; seed a marker so the "has debug
    # info" gate lets annotation run (compile() keeps existing dir contents).
    (work / "debug").mkdir(parents=True, exist_ok=True)
    (work / "debug" / "info.json").write_text("{}")
    config = PipelineConfig(
        model_path=model, work_dir=work,
        compile_tool=str(compile_tool), run_tool=str(run_tool),
        random_inputs=True,
    )
    pipe = ModelPipeline(config)
    compile_result, run_result = pipe.profile()

    assert config.profile_runtime is True
    assert "--torq-enable-profiling" in (tmp_path / "c.txt").read_text()
    assert run_result.annotated_profile == work / "profiles" / "annotated_profile.xlsx"
    assert run_result.perfetto_viewer == work / "profiles" / "perfetto_viewer.html"


def test_run_without_profiling_skips_finalize(tmp_path, monkeypatch):
    # No profiling flags -> _finalize_profiles must not import or call profiling.
    monkeypatch.setenv("FAKE_COMPILE_RECORD", str(tmp_path / "c.txt"))
    monkeypatch.setenv("FAKE_RUN_RECORD", str(tmp_path / "r.txt"))
    monkeypatch.setenv("FAKE_OUTPUT_SIZES", str(1 * 4 * 4))
    compile_tool = write_fake_compile(tmp_path / "tools")
    run_tool = write_fake_run(tmp_path / "tools")

    def boom(*a, **k):
        raise AssertionError("profiling must not run without a profiling flag")

    monkeypatch.setattr(profiling, "annotate_run_profile", boom)
    monkeypatch.setattr(profiling, "write_perfetto_report", boom)
    monkeypatch.setattr(profiling, "write_compile_trace", boom)

    model = tmp_path / "model.mlir"
    model.write_text(TOSA_MLIR)
    config = PipelineConfig(
        model_path=model, work_dir=tmp_path / "out",
        compile_tool=str(compile_tool), run_tool=str(run_tool),
        random_inputs=True,
    )
    _, run_result = ModelPipeline(config).compile_run()
    assert run_result.perfetto_viewer is None


# -- NPU frequency --------------------------------------------------------


def test_npu_frequency_of_named_chips():
    config = PipelineConfig(model_path=Path("m.mlir"), work_dir=Path("w"))
    assert config.npu_frequency_mhz() == 1000
    config.chip = "sr200"
    assert config.npu_frequency_mhz() == 800
    config.target_frequency_mhz = 50
    assert config.npu_frequency_mhz() == 50
    config.target_frequency_mhz = None
    config.chip = "0x0:512:1:coral_v1:nss_v1"
    assert config.npu_frequency_mhz() is None


def test_npu_frequency_matches_the_test_chip_files():
    chips_dir = Path(__file__).resolve().parents[1] / "testdata" / "chips"
    chip_files = sorted(chips_dir.glob("*-v1.json"))
    assert chip_files
    for chip_file in chip_files:
        chip = json.loads(chip_file.read_text())
        assert NPU_FREQUENCY_MHZ[chip["target"]] == chip["npu_frequency_mhz"], chip_file.name


def _profile_with_recorded_frequency(tmp_path, monkeypatch, **config_args):
    monkeypatch.setenv("FAKE_COMPILE_RECORD", str(tmp_path / "c.txt"))
    monkeypatch.setenv("FAKE_RUN_RECORD", str(tmp_path / "r.txt"))
    monkeypatch.setenv("FAKE_OUTPUT_SIZES", str(1 * 4 * 4))
    compile_tool = write_fake_compile(tmp_path / "tools")
    run_tool = write_fake_run(tmp_path / "tools")
    frequencies = []

    def fake_annotate(debug, host, out_dir, target_frequency_mhz=None, measured_frequency_mhz=None):
        frequencies.append((target_frequency_mhz, measured_frequency_mhz))
        return {}

    monkeypatch.setattr(profiling, "annotate_run_profile", fake_annotate)
    monkeypatch.setattr(profiling, "write_perfetto_report", lambda pb_files, out_html: None)

    model = tmp_path / "model.mlir"
    model.write_text(TOSA_MLIR)
    work = tmp_path / "out"
    (work / "debug").mkdir(parents=True, exist_ok=True)
    (work / "debug" / "info.json").write_text("{}")
    config = PipelineConfig(
        model_path=model, work_dir=work,
        compile_tool=str(compile_tool), run_tool=str(run_tool),
        random_inputs=True, **config_args,
    )
    ModelPipeline(config).profile()
    return frequencies


def test_profile_converts_cycles_at_the_chip_frequency(tmp_path, monkeypatch):
    # torq-lab sets no target_frequency_mhz: the profile must use the chip's clock, not None.
    assert _profile_with_recorded_frequency(tmp_path, monkeypatch) == [(1000, 1000)]


def test_profile_of_custom_chip_stays_raw(tmp_path, monkeypatch):
    # Without a known clock, the annotation is skipped (raw profile) instead of failing.
    frequencies = _profile_with_recorded_frequency(
        tmp_path, monkeypatch, chip="0x0:512:1:coral_v1:nss_v1")
    assert frequencies == []


# -- profiles directory of a new run --------------------------------------


def test_profiles_follow_a_new_work_dir(tmp_path):
    # A second run gets a new work dir; the CLI's timestamped profiles dir must move with it.
    work = tmp_path / "out"
    (work / "inputs").mkdir(parents=True)
    config = PipelineConfig(model_path=tmp_path / "m.mlir", work_dir=work,
                            profiles_dir=work / "profiles" / "stamp")
    pipe = ModelPipeline(config)
    pipe._ensure_work_dir()
    assert pipe.work_dir != work.resolve()
    assert pipe.profiles_dir == pipe.work_dir / "profiles" / "stamp"


def test_profiles_outside_the_work_dir_stay(tmp_path):
    work = tmp_path / "out"
    (work / "inputs").mkdir(parents=True)
    elsewhere = tmp_path / "my-profiles"
    config = PipelineConfig(model_path=tmp_path / "m.mlir", work_dir=work, profiles_dir=elsewhere)
    pipe = ModelPipeline(config)
    pipe._ensure_work_dir()
    assert pipe.profiles_dir == elsewhere.resolve()
