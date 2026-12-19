# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Unit tests for torq.lab.cli.output's Plan/Summary dataclasses and formatters."""

from pathlib import Path

import pytest

from torq.lab.pipeline.artifacts import ArtifactInfo
from torq.lab.cli.output import (
    Plan,
    StageTime,
    Summary,
    format_inspect,
    format_plan,
    format_summary,
)


def test_format_plan_names_import_and_compile_outputs():
    plan = Plan(
        command="run", model_path=Path("m.onnx"), import_output=Path("w/m.mlir"),
        compile_output=Path("w/m.vmfb"), execution_target="sim",
        input_source="random (seed=1234)", artifacts_dir=Path("w"), touches_board=False,
    )
    text = format_plan(plan)
    assert "import  -> w/m.mlir" in text
    assert "compile -> w/m.vmfb" in text
    assert "random (seed=1234)" in text
    assert "touches a board" not in text


def test_summary_to_dict_and_format():
    summary = Summary(
        command="run", status="ok",
        stages=[StageTime("compile", 1.5), StageTime("run", 0.25)],
        target="sim", input_provenance="random (seed=1234)",
        profile_quality="raw", reference=None, next_command="torq-lab inspect m.vmfb",
    )
    d = summary.to_dict()
    assert d["stages"] == [{"name": "compile", "elapsed_s": 1.5}, {"name": "run", "elapsed_s": 0.25}]
    text = format_summary(summary)
    assert "compile: 1.50s" in text
    assert "run: 0.25s" in text
    assert "profile: raw" in text
    assert "next: torq-lab inspect m.vmfb" in text


def test_format_inspect_reports_facts_and_provenance():
    info = ArtifactInfo(
        vmfb_path=Path("m.vmfb"), source_path=Path("m.mlir"), source_kind="mlir",
        function="qkv", entry_points=["qkv"], chip="SL2610",
        provenance={"function": "sibling m.mlir"},
    )
    text = format_inspect(info, ["torq-lab run m.vmfb"], annotated_profile_possible=False)
    assert "Function: qkv [sibling m.mlir]" in text
    assert "Chip: SL2610" in text
    assert "Annotated profiling possible: no" in text
    assert "torq-lab run m.vmfb" in text


def _estimate(dispatch="main_dispatch_0", **metrics):
    from torq.lab.profiling.overview import DispatchEstimate, OperatorTime

    return DispatchEstimate(
        dispatch=dispatch, cycles=900_000, frequency_mhz=1000,
        metrics={"total_duration": 900_000, "slice_time": 600_000, "slice_percent": 66.66,
                 "dma_time": 450_000, "dma_percent": 50.0, "cdma_time": 0, "cdma_percent": 0.0,
                 **metrics},
        top_operators=[OperatorTime("tosa.conv2d@L7", 500_000, 55.56)],
    )


def test_summary_shows_the_measured_times_and_the_compiler_estimate():
    pytest.importorskip("google.protobuf")
    from torq.lab.profiling.overview import ProfileOverview

    overview = ProfileOverview(
        measured={"total_duration": 1_000_000, "total_npu_operations": 950_000,
                  "slice_time": 600_000, "slice_percent": 60.0,
                  "idle_time": 0, "idle_percent": 0.0},
        estimates=[_estimate()],
    )
    summary = Summary(command="profile", status="ok", target="remote:board",
                      profile_overview=overview)
    text = format_summary(summary)
    assert ("\n  measured:\n    total: 1.000ms\n    NPU operations: 950.000µs\n"
            "    slices: 600.000µs (60.0%)\n") in text
    assert "idle" not in text  # a metric of 0 is left out
    assert ("  compiler estimate (host work not modelled):\n"
            "    total: 900.000µs (900,000 cycles at 1000 MHz)\n") in text
    assert "    DMA: 450.000µs (50.0%)\n" in text
    assert "CDMA" not in text
    assert ("    top operators (their times overlap):\n"
            "      tosa.conv2d@L7: 500.000µs (55.6%)") in text

    d = summary.to_dict()["profile_overview"]
    assert d["measured"]["total_duration"] == 1_000_000
    assert d["estimates"][0]["cycles"] == 900_000
    assert d["estimates"][0]["top_operators"] == [
        {"label": "tosa.conv2d@L7", "time_ns": 500_000, "percent": 55.56}]


def test_summary_says_why_a_run_has_no_measured_times():
    # No time to format: this must work without the [profile] extra
    from torq.lab.profiling.overview import ProfileOverview

    overview = ProfileOverview(simulation="host_sim", measured_note="the C model gives no NPU timing")
    text = format_summary(Summary(command="profile", status="ok", profile_overview=overview))
    assert "  measured: none (host_sim: the C model gives no NPU timing)" in text
    assert "compiler estimate" not in text


def test_summary_names_the_dispatch_of_each_estimate_and_the_css_estimate():
    pytest.importorskip("google.protobuf")
    from torq.lab.profiling.overview import ProfileOverview

    overview = ProfileOverview(
        estimates=[_estimate("d0"), _estimate("d1", css_time=8_000, css_percent=0.9)])
    text = format_summary(Summary(command="compile", status="ok", profile_overview=overview))
    assert "  compiler estimate of d0, one call (host work not modelled):" in text
    assert ("  compiler estimate of d1, one call "
            "(host work not modelled, a CSS program counts 8000 cycles):") in text
    assert "    CSS: 8.000µs (0.9%)" in text


def test_summary_without_profile_has_no_overview():
    summary = Summary(command="run", status="ok")
    assert summary.to_dict()["profile_overview"] is None
    assert "measured" not in format_summary(summary)
