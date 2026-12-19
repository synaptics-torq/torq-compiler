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


# -- interval subtraction and IR object keys -------------------------------


def _naive_subtract_intervals(base, subtract):
    from torq.lab.profiling.perfetto import merge_intervals

    if not base:
        return []
    if not subtract:
        return list(base)
    subtract = merge_intervals(subtract)
    result = []
    for base_start, base_end in base:
        current = base_start
        for sub_start, sub_end in subtract:
            if sub_end <= current or sub_start >= base_end:
                continue
            if sub_start > current:
                result.append((current, min(sub_start, base_end)))
            current = max(current, sub_end)
            if current >= base_end:
                break
        if current < base_end:
            result.append((current, base_end))
    return result


@pytest.mark.parametrize(
    "base,subtract",
    [
        ([], [(1, 2)]),
        ([(0, 10)], []),
        ([(0, 10)], [(2, 4), (6, 8)]),
        ([(0, 5), (5, 10)], [(2, 8)]),
        ([(0, 6), (4, 10)], [(3, 7)]),
        ([(2, 4)], [(0, 10)]),
        ([(5, 5), (10, 12)], [(0, 6), (11, 15)]),
        ([(10, 20), (0, 5)], [(12, 15), (2, 4), (3, 5)]),
    ],
)
def test_subtract_intervals_matches_reference(base, subtract):
    pytest.importorskip("google.protobuf")
    from torq.lab.profiling.perfetto import subtract_intervals

    assert subtract_intervals(base, subtract) == _naive_subtract_intervals(base, subtract)


def test_subtract_intervals_matches_reference_on_random_intervals():
    pytest.importorskip("google.protobuf")
    import random
    from torq.lab.profiling.perfetto import subtract_intervals

    rng = random.Random(0)

    def random_intervals():
        starts = [rng.randrange(100) for _ in range(rng.randrange(8))]
        return [(start, start + rng.randrange(15)) for start in starts]

    for _ in range(2000):
        base, subtract = random_intervals(), random_intervals()
        assert subtract_intervals(base, subtract) == _naive_subtract_intervals(base, subtract)


def test_subtract_intervals_scales_linearly():
    pytest.importorskip("google.protobuf")
    from torq.lab.profiling.perfetto import subtract_intervals

    count = 20000
    base = [(i * 10, i * 10 + 8) for i in range(count)]
    subtract = [(i * 10 + 2, i * 10 + 6) for i in range(count)]
    got = subtract_intervals(base, subtract)
    assert len(got) == count * 2
    assert got[0] == (0, 2)
    assert got[1] == (6, 8)
    assert got[-1] == ((count - 1) * 10 + 6, (count - 1) * 10 + 8)


def test_ir_key_identifies_operations_and_locations():
    ir = pytest.importorskip("iree.compiler.ir")
    from torq.lab.profiling.debug_info import HalOperation, _ir_key

    # Identical ops with one source location: the MLIR Python objects give them one hash value,
    # but each op must get its own key in operation_times_ns.
    ops_mlir = "\n".join('    "test.wait"() : () -> () loc(#loc)' for _ in range(200))
    mlir = f'#loc = loc("m.mlir":1:1)\nfunc.func @f() {{\n{ops_mlir}\n    return\n  }}\n'
    with ir.Context() as ctx:
        ctx.allow_unregistered_dialects = True
        module = ir.Module.parse(mlir)
        ops = list(module.body.operations[0].regions[0].blocks[0].operations)
        assert len({_ir_key(op) for op in ops}) == len(ops)
        assert _ir_key(ops[0]) == _ir_key(ops[0].operation)
        assert _ir_key(ops[0]) == _ir_key(ops[0].operation.opview)
        # The ops share one location: all its Python objects must give one key
        assert len({_ir_key(op.location) for op in ops[:-1]}) == 1

    hal_op = HalOperation(name="HAL_CALL", location="dispatch_0")
    assert _ir_key(hal_op) is hal_op


# -- summary of the profile viewer -----------------------------------------


def test_report_reads_the_overview_that_perfetto_writes(tmp_path):
    # report.py reads the overview strings of perfetto.py back from the .pb
    # file: a label that does not match removes its card from the viewer.
    pytest.importorskip("google.protobuf")
    from torq.lab.profiling import perfetto
    from torq.lab.profiling.report import extract_perfetto_summary

    times_ns = {"SLICE": 300_000, "SLICE_0": 200_000, "SLICE_1": 100_000, "CSS": 50_000,
                "DMA": 400_000, "DMA_IN": 30_000, "DMA_OUT": 20_000}
    lines = [
        f"{m.perfetto_thread_name} | " + perfetto.format_overview_summary(
            m.perfetto_label, {"time": times_ns.get(m.perfetto_name[0], 1_000), "percent": 10.0})
        for m in perfetto._METRICS
        if m.perfetto_label
    ]
    trace = tmp_path / "trace.pb"
    trace.write_bytes("\x00".join(lines).encode())

    summary = extract_perfetto_summary(trace)
    assert summary["slice_time"] == "300.000µs"
    assert summary["slice_0_time"] == "200.000µs"
    assert summary["slice_1_time"] == "100.000µs"
    assert summary["css_time"] == "50.000µs"
    assert summary["css_percent"] == "10.00"
    assert summary["dma_total_time"] == "400.000µs"
    assert summary["dma_in_time"] == "30.000µs"
    assert summary["dma_out_time"] == "20.000µs"
    assert summary["dma_out_percent"] == "10.00"


def test_report_reads_the_overview_of_older_traces(tmp_path):
    from torq.lab.profiling.report import extract_perfetto_summary

    trace = tmp_path / "trace.pb"
    trace.write_bytes("SLICE 0 total: 2.000ms (40.00%)\x00SLICE 1 total: 1.000ms (20.00%)\x00"
                      "CSS total: 5.000µs (0.10%)".encode())
    summary = extract_perfetto_summary(trace)
    assert (summary["slice_0_time"], summary["slice_1_time"], summary["css_time"]) == \
        ("2.000ms", "1.000ms", "5.000µs")


# -- compile-time overlay ---------------------------------------------------


def test_compile_overlay_skips_nss_programs_without_runtime_window():
    pytest.importorskip("google.protobuf")
    from torq.lab.profiling.debug_info import (
        HalDispatchDebugInfo, HalOperation, NssProgramWorkUnitDebugInfo, TimeDebugInfo,
    )
    from torq.lab.profiling.perfetto import _compile_placements

    dispatch = HalDispatchDebugInfo()

    def program(name, compile_window, runtime_start, runtime_end):
        start_op = HalOperation(name=f"{name}.start", location=name)
        wait_op = HalOperation(name=f"{name}.wait", location=name)
        dispatch.compile_operation_times_ns[start_op] = TimeDebugInfo(compile_window[0], None)
        dispatch.compile_operation_times_ns[wait_op] = TimeDebugInfo(None, compile_window[1])
        # An action that doesn't run logs no event, so its operation has no runtime times
        if runtime_start is not None:
            dispatch.operation_times_ns[start_op] = TimeDebugInfo(runtime_start, runtime_start + 1)
        if runtime_end is not None:
            dispatch.operation_times_ns[wait_op] = TimeDebugInfo(runtime_end - 1, runtime_end)
        workunit = NssProgramWorkUnitDebugInfo(dispatch, start_op, wait_op)
        dispatch.workunits.append(workunit)
        return workunit

    complete = program("complete", (0, 100), 1000, 1200)
    program("chained_to_next", (100, 200), 1300, None)  # its final WaitNSS didn't run
    program("chained_from_prev", (200, 300), None, 1600)  # its StartNSS didn't run
    program("zero_window", (300, 400), 1700, 1700)

    placements = _compile_placements(dispatch)

    assert [p.workunit for p in placements] == [complete]
    assert (placements[0].start, placements[0].end) == (1000, 1200)


# -- overview of a profile ----------------------------------------------------


@pytest.mark.parametrize("hw_type, measured, simulation, note", [
    ("astra_machina", {"total_duration": 5_000}, None, None),
    ("aws_fpga", {"total_duration": 5_000}, None,
     "FPGA times rescaled to the NPU clock, host work included"),
    # the times of a run on the C model are those of the simulation, not of the NPU
    ("sim", None, "host_sim", "the C model gives no NPU timing"),
])
def test_profile_overview_has_the_metrics_of_the_run(
        tmp_path, monkeypatch, hw_type, measured, simulation, note):
    monkeypatch.setenv("FAKE_COMPILE_RECORD", str(tmp_path / "c.txt"))
    monkeypatch.setenv("FAKE_RUN_RECORD", str(tmp_path / "r.txt"))
    monkeypatch.setenv("FAKE_OUTPUT_SIZES", str(1 * 4 * 4))
    compile_tool = write_fake_compile(tmp_path / "tools")
    run_tool = write_fake_run(tmp_path / "tools")
    monkeypatch.setattr(profiling, "annotate_run_profile",
                        lambda *args, **kwargs: {"measurements": {"total_duration": 5_000}})
    monkeypatch.setattr(profiling, "write_perfetto_report", lambda pb_files, out_html: None)

    model = tmp_path / "model.mlir"
    model.write_text(TOSA_MLIR)
    work = tmp_path / "out"
    (work / "debug").mkdir(parents=True, exist_ok=True)
    (work / "debug" / "info.json").write_text("{}")
    config = PipelineConfig(
        model_path=model, work_dir=work, runtime_hw_type=hw_type,
        compile_tool=str(compile_tool), run_tool=str(run_tool), random_inputs=True,
    )
    pipe = ModelPipeline(config)
    _, run_result = pipe.profile()
    assert run_result.measurements == {"total_duration": 5_000}

    overview = pipe.profile_overview(run_result)
    assert overview.measured == measured
    assert overview.simulation == simulation
    assert overview.measured_note == note
    # the fake compiler writes no dispatch debug info, so there is no estimate
    assert overview.estimates == []


def test_profile_overview_of_an_emulated_board_has_no_measured_times(tmp_path):
    from torq.lab.pipeline.workflow import RunResult

    config = PipelineConfig(model_path=tmp_path / "m.mlir", work_dir=tmp_path / "w",
                            runtime_hw_type="astra_machina")
    run_result = RunResult(command=[], measurements={"total_duration": 5_000},
                           execution={"emulator": True})
    overview = ModelPipeline(config).profile_overview(run_result)
    assert overview.measured is None
    assert overview.simulation == "sim"
    assert overview.measured_note == "the emulated NPU gives no NPU timing"


MAXIMUM_MLIR = """module {
  func.func @main(%arg0: tensor<4x64xbf16>, %arg1: tensor<4x64xbf16>) -> tensor<4x64xbf16> {
    %0 = tosa.maximum %arg0, %arg1 : (tensor<4x64xbf16>, tensor<4x64xbf16>) -> tensor<4x64xbf16>
    return %0 : tensor<4x64xbf16>
  }
}
"""


def test_compile_with_profile_compile_reports_the_estimate_of_the_compile_csv(tmp_path, capsys):
    # The estimate is read from the cycle attributes and locations of the debug info: check it
    # with the real compiler, against the compile CSV written by the same compile.
    pytest.importorskip("google.protobuf")
    pytest.importorskip("iree.compiler.ir")
    from torq.lab.cli import commands
    from torq.lab.pipeline import tools

    try:
        tools.find_compile_tool()
    except FileNotFoundError:
        pytest.skip("torq-compile not found")
    model = tmp_path / "maximum.mlir"
    model.write_text(MAXIMUM_MLIR)
    work = tmp_path / "out"

    argv = ["compile", str(model), "--work-dir", str(work), "--profile-compile", "--json"]
    assert commands.main(argv) == 0
    summary = json.loads(capsys.readouterr().out.splitlines()[-1])
    [estimate] = summary["profile_overview"]["estimates"]

    manifest = json.loads((work / "manifest.json").read_text())
    csv_lines = Path(manifest["results"]["compile"]["compile_profile"]).read_text().splitlines()
    # columns: taskId, elapsed_time(cycles), timestamp(cycles), event, location, bytes
    rows = [line.split(",") for line in csv_lines[1:]]
    starts = [int(row[2]) for row in rows]
    ends = [int(row[2]) + int(row[1]) for row in rows]
    assert estimate["cycles"] == max(ends) - min(starts)
    assert estimate["frequency_mhz"] == 1000
    assert estimate["metrics"]["total_duration"] == estimate["cycles"]  # 1 ns per cycle at 1000 MHz
    assert estimate["top_operators"][0]["label"] == "tosa.maximum@L3"


@pytest.mark.parametrize("line, name", [
    ("%4 = torch.aten.conv2d %arg0, %0, %none : !torch.vtensor<[1,3,224,224],bf16>",
     "torch.aten.conv2d"),
    ("%0:2 = linalg.generic {indexing_maps = [#map]} ins(%a : tensor<4xi8>)", "linalg.generic"),
    ('%1 = "tosa.add"(%a, %b) : (tensor<4xi8>, tensor<4xi8>) -> tensor<4xi8>', "tosa.add"),
    ("(%a, %b) = scf.for %i = %c0 to %c4 step %c1", "scf.for"),
])
def test_overview_names_operators_from_their_source_line(line, name):
    # The trace names only TOSA and ONNX operators; the overview names the others too
    from torq.lab.profiling.overview import _OPERATION_NAME

    assert _OPERATION_NAME.match(line).group(1) == name
