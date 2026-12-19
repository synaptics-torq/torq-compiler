# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Plan, summary, and inspect view models and their text/JSON renderers."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional

from torq.lab.debug import PROBE_CONCLUSIONS


def _s(p):
    return None if p is None else str(p)


@dataclass
class Plan:
    """What a command would do, computed with no import, compile, run, or network access."""

    command: str
    model_path: Path
    import_output: Optional[Path] = None
    compile_output: Optional[Path] = None
    execution_target: str = ""
    input_source: str = ""
    artifacts_dir: Optional[Path] = None
    touches_board: bool = False

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "model_path": _s(self.model_path),
            "import_output": _s(self.import_output),
            "compile_output": _s(self.compile_output),
            "execution_target": self.execution_target,
            "input_source": self.input_source,
            "artifacts_dir": _s(self.artifacts_dir),
            "touches_board": self.touches_board,
        }


@dataclass
class StageTime:
    """Elapsed wall-clock time for one pipeline stage (``"compile"``, ``"run"``, ...)."""

    name: str
    elapsed: float


@dataclass
class Summary:
    """What a command produced: per-stage timing, target, inputs, and what to do next.

    ``profile_overview`` is the :class:`~torq.lab.profiling.overview.ProfileOverview` of a
    profiled command, or None.
    """

    command: str
    status: str
    stages: List[StageTime] = field(default_factory=list)
    target: str = ""
    input_provenance: str = ""
    profile_quality: Optional[str] = None
    reference: Optional[str] = None
    next_command: Optional[str] = None
    profile_overview: Optional[Any] = None

    def to_dict(self) -> dict:
        return {
            "command": self.command,
            "status": self.status,
            "stages": [{"name": s.name, "elapsed_s": s.elapsed} for s in self.stages],
            "target": self.target,
            "input_provenance": self.input_provenance,
            "profile_quality": self.profile_quality,
            "reference": self.reference,
            "next_command": self.next_command,
            "profile_overview": self.profile_overview.to_dict() if self.profile_overview else None,
        }


def format_plan(plan: Plan) -> str:
    """Render a :class:`Plan` as copy-pasteable human text."""
    lines = [f"Plan: {plan.command} {plan.model_path}"]
    if plan.import_output:
        lines.append(f"  import  -> {plan.import_output}")
    if plan.compile_output:
        lines.append(f"  compile -> {plan.compile_output}")
    board = " (touches a board)" if plan.touches_board else ""
    lines.append(f"  execute on {plan.execution_target}{board}")
    lines.append(f"  inputs: {plan.input_source}")
    if plan.artifacts_dir:
        lines.append(f"  artifacts: {plan.artifacts_dir}")
    return "\n".join(lines)


def format_summary(summary: Summary) -> str:
    """Render a :class:`Summary` as human text."""
    lines = [f"{summary.command}: {summary.status}"]
    for stage in summary.stages:
        lines.append(f"  {stage.name}: {stage.elapsed:.2f}s")
    lines.append(f"  target: {summary.target}")
    lines.append(f"  inputs: {summary.input_provenance}")
    if summary.profile_quality:
        lines.append(f"  profile: {summary.profile_quality}")
    if summary.reference:
        lines.append(f"  reference: {summary.reference}")
    if summary.profile_overview:
        lines.extend(format_profile_overview(summary.profile_overview, indent="  "))
    if summary.next_command:
        lines.append(f"  next: {summary.next_command}")
    return "\n".join(lines)


# Metrics of a profile overview after the total, in display order: (dashboard name, label).
# A metric that is absent or 0 is not shown.
_OVERVIEW_METRICS = (
    ("total_npu_operations", "NPU operations"),
    ("slice_time", "slices"),
    ("css_time", "CSS"),
    ("dma_time", "DMA"),
    ("cdma_time", "CDMA"),
    ("dma_only_time", "DMA/CDMA without compute"),
    ("host_time", "host"),
    ("host_copy_time", "host copies"),
    ("hal_time", "HAL"),
    ("idle_time", "idle"),
)


def _duration(ns) -> str:
    """Format a time as the profile viewer does, e.g. "1.234ms"."""
    # Imported here: only an overview with times needs it, and such an overview was made
    # with the same profiling modules
    from torq.lab.profiling.perfetto import format_time_duration

    return format_time_duration(ns)


def _format_metrics(metrics: dict, total: str, indent: str) -> List[str]:
    """The total and each non-zero metric of :data:`_OVERVIEW_METRICS`, with its percent."""
    lines = [f"{indent}total: {total}"]
    for name, label in _OVERVIEW_METRICS:
        value = metrics.get(name)
        if not value:
            continue
        # A time "x_time" has its percent of the total in "x_percent"
        percent = metrics.get(name[:-len("_time")] + "_percent") if name.endswith("_time") else None
        suffix = f" ({percent:.1f}%)" if percent is not None else ""
        lines.append(f"{indent}{label}: {_duration(value)}{suffix}")
    return lines


def format_profile_overview(overview, indent: str = "") -> List[str]:
    """Render a :class:`~torq.lab.profiling.overview.ProfileOverview` as summary lines."""
    lines = []
    inner = indent + "  "
    if overview.measured:
        note = f" ({overview.measured_note})" if overview.measured_note else ""
        lines.append(f"{indent}measured{note}:")
        total = _duration(overview.measured.get("total_duration", 0))
        lines.extend(_format_metrics(overview.measured, total, inner))
    elif overview.measured_note:
        simulation = f"{overview.simulation}: " if overview.simulation else ""
        lines.append(f"{indent}measured: none ({simulation}{overview.measured_note})")
    several = len(overview.estimates) > 1
    for estimate in overview.estimates:
        caveats = "host work not modelled"
        if estimate.metrics.get("css_time"):
            caveats += ", a CSS program counts 8000 cycles"
        dispatch = f" of {estimate.dispatch}, one call" if several else ""
        lines.append(f"{indent}compiler estimate{dispatch} ({caveats}):")
        total = (f"{_duration(estimate.metrics.get('total_duration', 0))} "
                 f"({estimate.cycles:,} cycles at {estimate.frequency_mhz:g} MHz)")
        lines.extend(_format_metrics(estimate.metrics, total, inner))
        if estimate.top_operators:
            lines.append(f"{inner}top operators (their times overlap):")
            for operator in estimate.top_operators:
                lines.append(f"{inner}  {operator.label}: {_duration(operator.time_ns)} "
                             f"({operator.percent:.1f}%)")
    return lines


def format_diagnosis(d) -> str:
    """Format a diagnosis, probe results, and reproduction paths for display."""
    lines = [f"diagnosis: {d.cls}"]
    if d.stage:
        lines.append(f"  stage: {d.stage}")
    if d.pass_name:
        lines.append(f"  pass: {d.pass_name}")
    if d.op:
        lines.append(f"  op: {d.op}")
    if d.source_loc:
        lines.append(f"  location: {d.source_loc}")
    if d.op_source:
        lines.append(f"  source op: {d.op_source}")
    if d.message or d.raw_message:
        lines.append(f"  message: {d.raw_message or d.message}")
    s = d.op_summary
    if s:
        lines.append(f"  source node: {s.get('source') or 'unknown'}")
        ns = s["nearest_supported"]
        lines.append(f"  nearest supported (https://synaptics-torq.github.io/torq-compiler/v/latest/user-manual/ops.html §{ns['ops_md_section']}): unmet: {', '.join(ns['commonly_unmet'])}")
        for flag, r in s["fallback"].items():
            if r["passed"] and r["executor"]:
                outcome = f"passes: executor {r['executor']}"
            elif r["passed"]:
                outcome = "passes"
            else:
                outcome = "fails"
            lines.append(f"  fallback drop {flag}: {outcome}")
        lines.append(f"  matcher reasons: {'; '.join(s['matcher_reasons']) or 'none reported'}")
    if d.probes and not s:
        lines.append("  probes:")
        for flag, passed in d.probes.items():
            conclusion = PROBE_CONCLUSIONS.get(flag) if passed else None
            lines.append(f"    {flag}: {'pass' if passed else 'fail'}" + (f": {conclusion}" if conclusion else ""))
    if d.bisect:
        lines.append(f"  bisect ({len(d.bisect)} layers):")
        for entry in d.bisect:
            if entry["cls"] == "ok":
                lines.append(f"    {entry['layer']}: ok")
            else:
                detail = f": {entry['message']}" if entry["message"] else ""
                lines.append(f"    {entry['layer']}: {entry['cls']}{detail}")
        failing = [e for e in d.bisect if e["cls"] != "ok"]
        if not failing:
            lines.append(
                "  every layer passed but the model failed: the cause is fusion, tiling, "
                "or memory, and that is a class signal in itself"
            )
        elif failing:
            groups = {}
            for e in failing:
                groups.setdefault(e["cls"], []).append(e["layer"])
            lines.append("  failing layers by class:")
            for cls in sorted(groups):
                lines.append(f"    {cls}: {', '.join(groups[cls])}")
    lines.append(f"  hint: {d.hint}")
    if d.doc:
        lines.append(f"  doc: {d.doc}")
    if d.excerpt and d.excerpt != d.message:
        lines.append("  excerpt:")
        lines.extend(f"    {l}" for l in d.excerpt.splitlines())
    if d.repro:
        lines.append("  repro:")
        lines.extend(f"    {p}" for p in d.repro)
    return "\n".join(lines)


def format_inspect(info, hints: List[str], annotated_profile_possible: bool) -> str:
    """Render an :class:`~torq.lab.pipeline.artifacts.ArtifactInfo` (``inspect``'s only output shape)."""
    lines = []
    if info.vmfb_path:
        lines.append(f"VMFB: {info.vmfb_path}")
    if info.source_path:
        lines.append(f"Source: {info.source_path} ({info.source_kind or 'unknown kind'})")
    lines.append(f"Function: {info.function} [{info.provenance.get('function', 'unknown')}]")
    if info.entry_points:
        lines.append(f"Entry points: {', '.join(info.entry_points)} [{info.provenance.get('entry_points', 'unknown')}]")
    if info.io_spec:
        source = info.provenance.get("io_spec", "unknown")
        lines.append(f"Inputs: {[t.to_arg() for t in info.io_spec.inputs]} [{source}]")
        lines.append(f"Outputs: {[t.to_arg() for t in info.io_spec.outputs]} [{source}]")
    else:
        lines.append("Inputs/Outputs: unknown")
    if info.converted_io:
        lines.append(f"Converted I/O: {info.converted_io}")
    lines.append(f"Chip: {info.chip or 'unknown'}")
    lines.append(f"Debug info: {'yes' if info.debug_dir else 'no'}")
    lines.append(f"Annotated profiling possible: {'yes' if annotated_profile_possible else 'no'}")
    if hints:
        lines.append("Next:")
        for hint in hints:
            lines.append(f"  {hint}")
    return "\n".join(lines)
