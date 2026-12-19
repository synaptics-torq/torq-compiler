# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Overview of a profile for the torq-lab summary: the time of each NPU unit and the operators
that take the most time, so that a profile can be read without opening its trace.

The times are the metrics of the CI dashboard (see ``perfetto.get_measurements``): the run's come
from the annotated host profile, the compiler estimate from the cycle estimates in the debug
info. Each unit's time is the union of its intervals, so overlapping work is counted once.

This module imports only the standard library; the debug info and Perfetto modules, which need
the compiler bindings and the ``[profile]`` extra, are imported when an estimate is read.
"""

import logging
import re
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

# Number of operators listed in an estimate
TOP_OPERATORS = 10


@dataclass
class OperatorTime:
    """Estimated time of one operator of the compiled source: the union of its work units."""

    label: str      # the operator and its line in the compiled MLIR, e.g. "tosa.conv2d@L307"
    time_ns: int
    percent: float  # of the estimated total of the dispatch


@dataclass
class DispatchEstimate:
    """The compiler estimate of one call of a dispatch."""

    dispatch: str
    cycles: int
    frequency_mhz: float
    metrics: Dict[str, float]  # dashboard metric name: ns, or percent of the total
    top_operators: List[OperatorTime] = field(default_factory=list)


@dataclass
class ProfileOverview:
    """The overview of a profile: the metrics of the run and the compiler estimate.

    ``measured`` has the dashboard metrics of the run, or None when the run measured nothing
    usable; ``measured_note`` says why, or how to read them. ``simulation`` names a simulated
    run as the tests do: ``host_sim`` for the C model of the runtime, ``sim`` for the emulator.
    ``estimates`` has one entry per dispatch with compile-time estimates.
    """

    measured: Optional[Dict[str, float]] = None
    measured_note: Optional[str] = None
    simulation: Optional[str] = None
    estimates: List[DispatchEstimate] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def _cycles_attr(operation, name: str) -> Optional[int]:
    """Return the integer cycle attribute ``name`` of ``operation``, or None."""
    if operation is None or name not in operation.attributes:
        return None
    return operation.attributes[name].value


def estimated_cycles(dispatch) -> int:
    """Return the estimated cycles of one call of a dispatch: last end minus first start.

    This is the same span as ``dispatch.total_time_ns``, but it reads the compiler's cycle
    attributes directly, so no clock frequency is needed. It is 0 when the compile had no
    ``--torq-enable-profiling``.
    """
    starts = []
    ends = []
    for workunit in dispatch.workunits:
        start = _cycles_attr(workunit.start_operation, "torq-start-time-cycles")
        end = _cycles_attr(workunit.end_operation, "torq-end-time-cycles")
        if start is not None:
            starts.append(start)
        if end is not None:
            ends.append(end)
    if not starts or not ends:
        return 0
    return max(ends) - min(starts)


# The operation name at the start of an MLIR line, after its results: "torch.aten.conv2d" in
# "%4 = torch.aten.conv2d %arg0, ..."
_OPERATION_NAME = re.compile(r'(?:[%(][^=]*=\s*)?"?([A-Za-z_][\w$]*\.[\w.$]+)')


def _operator_label(perfetto, group, source_lines) -> str:
    """The label of a location group. The trace names only TOSA and ONNX operators: name the
    others from their source line, e.g. "torch.aten.conv2d@L96", else by file, line and column."""
    if group.operator_type != perfetto._OTHER_LOCATIONS:
        return group.label
    source_line = perfetto._location_source_line(group.info, source_lines)
    if source_line is not None:
        match = _OPERATION_NAME.match(source_line[1].strip())
        if match:
            return f"{match.group(1)}@L{source_line[0]}"
    location = group.info.location
    file_name = Path(location.file.strip('"')).name
    return f"{file_name}:{location.line}:{location.col}"


def _top_operators(perfetto, dispatch, total_ns, top) -> List[OperatorTime]:
    """The ``top`` operators of a dispatch with the most estimated time, longest first."""
    groups = [group for group in perfetto._location_groups(dispatch) if group.total_ns > 0]
    groups.sort(key=lambda group: (-group.total_ns, group.label))
    groups = groups[:top]
    source_lines = perfetto._read_source_lines([group.info for group in groups])
    return [
        OperatorTime(_operator_label(perfetto, group, source_lines), group.total_ns,
                     100.0 * group.total_ns / total_ns if total_ns else 0.0)
        for group in groups
    ]


@contextmanager
def _without_debug_info_warnings():
    """Leave out the warnings of the debug info: its other readers, the annotation of the run and
    the compile trace, already log them."""
    debug_info_logger = logging.getLogger("torq.lab.debug_info")
    level = debug_info_logger.level
    debug_info_logger.setLevel(logging.ERROR)
    try:
        yield
    finally:
        debug_info_logger.setLevel(level)


def compile_estimates(debug_dir, frequency_mhz, top: int = TOP_OPERATORS) -> List[DispatchEstimate]:
    """Read the compiler estimate of each dispatch from the debug info of a compile.

    The cycles are converted to time at ``frequency_mhz``, the NPU clock. A dispatch without
    cycle estimates (a compile without ``--torq-enable-profiling``) is left out. Needs the
    compiler's Python bindings and protobuf (the ``[profile]`` extra).
    """
    from torq.lab.profiling import perfetto
    from torq.lab.profiling.debug_info import DebugInfo

    info = DebugInfo(str(debug_dir))
    estimates = []
    for name in info.dispatch_names:
        with _without_debug_info_warnings():
            dispatch = info.get_dispatch(name)
        cycles = estimated_cycles(dispatch)
        if cycles <= 0:
            continue
        dispatch.infer_runtime_profile_from_cycles(frequency_mhz)
        metrics = perfetto.get_measurements(perfetto.compute_compile_metrics(dispatch))
        top_operators = _top_operators(perfetto, dispatch, metrics.get("total_duration"), top)
        estimates.append(DispatchEstimate(name, cycles, frequency_mhz, metrics, top_operators))
    return estimates
