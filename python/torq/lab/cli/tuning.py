# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Compile candidate compiler-option sets and rank them by the compiler's
estimated cycles.

``tune`` never runs the model. Each candidate is compiled with compile-time
profiling enabled (``--torq-enable-profiling``), which populates per-op cycle
estimates in the debug info the pipeline already emits. The dispatches are
loaded with :class:`torq.lab.profiling.debug_info.DebugInfo` and the cycle
attributes are read directly, so no clock frequency, board or simulator run is
needed. Because nothing is executed, numerical correctness is *not* checked:
a candidate only has to compile to be eligible.
"""

import json
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from itertools import repeat
from operator import itemgetter
from pathlib import Path
from typing import Dict, List, Optional

from torq.lab import LabError
from torq.lab.pipeline.workflow import ModelPipeline, PipelineConfig

# Built-in candidate list used when the user does not pass --candidates. It is a
# normal candidates JSON shipped with the package, so a user can copy it, edit
# it, and pass it with --candidates to override. The baseline (no extra flags)
# is always added separately, so the file lists only the variations.
DEFAULT_CANDIDATES_PATH = Path(__file__).resolve().parent / "default_candidates.json"

# File that tune writes in <work-dir>/tune. tune deletes <work-dir>/tune at the start
# of the next run only when this file is there, so it never deletes a user directory.
BUILDS_MARKER = ".torq-lab-tune"


def _load_candidates(path: Path) -> List[dict]:
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise LabError(f"cannot read tuning candidates from {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("candidates"), list):
        raise LabError(f"{path} must contain a JSON object with a 'candidates' array")
    if not data["candidates"]:
        raise LabError(f"{path} must define at least one candidate")

    candidates = []
    names = {"baseline"}
    for index, item in enumerate(data["candidates"]):
        if not isinstance(item, dict):
            raise LabError(f"candidate {index + 1} in {path} must be an object")
        name = item.get("name")
        options = item.get("compiler_options", [])
        if not isinstance(name, str) or not name.strip():
            raise LabError(f"candidate {index + 1} in {path} needs a non-empty name")
        if "/" in name:
            raise LabError(f"candidate name '{name}' must not contain '/'")
        if name in names:
            raise LabError(f"duplicate or reserved candidate name '{name}'")
        if not isinstance(options, list) or any(
            not isinstance(option, str) or not option for option in options
        ):
            raise LabError(f"candidate '{name}' compiler_options must be an array of non-empty strings")
        names.add(name)
        candidates.append({"name": name, "compiler_options": options})
    return candidates


def candidate_list(candidates_path: Optional[Path]) -> List[dict]:
    """Return the baseline followed by the candidates of ``candidates_path``.

    When ``candidates_path`` is ``None``, the built-in
    :data:`DEFAULT_CANDIDATES_PATH` is used.
    """
    candidates_file = candidates_path if candidates_path is not None else DEFAULT_CANDIDATES_PATH
    return [{"name": "baseline", "compiler_options": []}, *_load_candidates(candidates_file)]


def _prepare_builds_dir(work_dir) -> None:
    """Make an empty ``<work-dir>/tune`` for the builds, with the marker of tune in it.

    The builds of an earlier run are deleted, because torq-compile does not delete
    old ``.mlirb`` files and they would be read with the new ones. A ``tune``
    directory without the marker was not made by tune, so it is not deleted.
    """
    builds_dir = Path(work_dir) / "tune"
    if builds_dir.exists():
        if not (builds_dir / BUILDS_MARKER).is_file():
            raise LabError(
                f"{builds_dir} was not made by torq-lab tune (no {BUILDS_MARKER} file); "
                "give another --work-dir, or delete it"
            )
        try:
            shutil.rmtree(builds_dir)
        except OSError as exc:
            raise LabError(f"cannot delete the builds of an earlier run in {builds_dir}: {exc}") from exc
    builds_dir.mkdir(parents=True)
    (builds_dir / BUILDS_MARKER).write_text(
        "Builds of torq-lab tune. tune deletes this directory at the start of its next run.\n"
    )


def candidate_work_dir(work_dir, index: int, name: str) -> Path:
    """Return the work dir of candidate ``index`` (0 is the baseline)."""
    return Path(work_dir) / "tune" / f"{index:02d}-{name}"


def _cycles_attr(operation, name: str) -> Optional[int]:
    """Return the integer cycle attribute ``name`` of ``operation``, or None."""
    if operation is None or name not in operation.attributes:
        return None
    return operation.attributes[name].value


def _dispatch_cycles(dispatch) -> int:
    """Return the estimated cycles of one dispatch: last end minus first start.

    This is the same span as ``dispatch.total_time_ns``, but it reads the
    compiler's cycle attributes directly, so no clock frequency is needed.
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


def _estimated_cycles(debug_dir) -> int:
    """Return the compiler's estimated latency (in cycles) from the debug info.

    The compiler writes one ``.mlirb`` file per executable, with the cycles of
    one call. The debug info does not record how many times the host calls each
    executable, so only a build with one executable is supported: the default,
    because the Torq pipeline puts the full model in one dispatch
    (``--torq-disable-dispatch-fusion`` gives more than one). The debug info
    must have been produced with ``--torq-enable-profiling`` (otherwise the
    cycle attributes are absent and the total is 0).

    The estimate models the NPU work: DMA, CDMA and slice programs. It does not
    model the other executors: the compile-time profiler gives host work 0
    cycles and each CSS program a fixed 8000 cycles. So a candidate that moves
    work between the NPU, the CSS and the host gets an estimate that cannot be
    compared with the other candidates.
    """
    try:
        from torq.lab.profiling.debug_info import DebugInfo
    except ImportError as exc:  # pragma: no cover - depends on the compiler bindings
        raise LabError(f"cannot load profiling support to read compile estimates: {exc}") from exc

    info = DebugInfo(str(debug_dir))
    dispatch_names = info.dispatch_names
    if not dispatch_names:
        raise LabError(f"no dispatch timing found in debug info at {debug_dir}")
    if len(dispatch_names) > 1:
        raise LabError(
            f"{debug_dir} has {len(dispatch_names)} executables; tune reads the cycles of one call "
            "per executable and does not know how many times the host calls each one, so it "
            "supports only builds with one dispatch (the default; --torq-disable-dispatch-fusion "
            "gives more than one)"
        )

    total = _dispatch_cycles(info.get_dispatch(dispatch_names[0]))
    if total <= 0:
        raise LabError(
            f"compile estimate is 0 cycles for {debug_dir}; was --torq-enable-profiling applied?"
        )
    return total


def _compile_candidate(
    base_config: PipelineConfig,
    source: Path,
    candidate: dict,
    index: int,
) -> dict:
    """Compile one candidate of ``source`` (the imported ``.mlir``) with profiling on.

    The estimate is read later by :func:`_read_estimate` in the calling thread,
    so this function only runs ``torq-compile`` and is safe to run in a worker
    thread. ``--torq-enable-profiling`` is injected only to populate the cycle estimates
    in the debug info; it is kept out of ``effective_compiler_options`` so the
    reported flags are the ones worth reusing. ``profile_compile`` stays off so
    the pipeline does not render the Perfetto trace/viewer (which the tuner does
    not need, and which needs a clock frequency).
    """
    effective = [*base_config.compiler_options, *candidate["compiler_options"]]
    config = PipelineConfig.from_dict(base_config.to_dict())
    config.model_path = source
    config.work_dir = candidate_work_dir(base_config.work_dir, index, candidate["name"])
    config.vmfb_path = None
    config.profile_compile = False
    config.profile_runtime = False
    config.compiler_options = [*effective, "--torq-enable-profiling"]
    pipe = ModelPipeline(config)
    result = {
        "name": candidate["name"],
        "compiler_options": list(candidate["compiler_options"]),
        "effective_compiler_options": effective,
        "work_dir": str(config.work_dir),
        "status": "error",
        "compiler_command": None,
        "compile_time_s": None,
        "estimated_cycles": None,
        "vs_baseline_percent": None,
        "debug_dir": None,
        "error": None,
    }
    try:
        compile_result = pipe.compile(check_io_shapes=False)
        result["compiler_command"] = compile_result.command
        result["compile_time_s"] = compile_result.elapsed
        result["debug_dir"] = str(compile_result.debug_dir) if compile_result.debug_dir else None
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
    return result


def _read_estimate(result: dict) -> None:
    """Read the estimated cycles of a compiled candidate into ``result``."""
    if result["error"] is not None:
        return
    try:
        result["estimated_cycles"] = _estimated_cycles(result["debug_dir"])
        result["status"] = "ok"
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"


def _add_vs_baseline(results: List[dict]) -> None:
    """Set the change of the estimate vs the baseline (the first result), in percent.

    The value stays ``None`` for a failed candidate, and for all candidates when the
    baseline failed.
    """
    baseline_cycles = results[0]["estimated_cycles"]
    if baseline_cycles is None:
        return
    for result in results:
        if result["estimated_cycles"] is not None:
            change = 100.0 * (result["estimated_cycles"] - baseline_cycles) / baseline_cycles
            result["vs_baseline_percent"] = round(change, 2)


def _resolve_jobs(jobs, build_count: int) -> int:
    """Return the number of candidates to compile at the same time.

    ``jobs`` is a number of 1 or more, or ``"auto"``: one build per CPU, but not
    more than the number of builds.
    """
    if jobs == "auto":
        return min(os.cpu_count() or 1, build_count)
    try:
        count = int(jobs)
    except (TypeError, ValueError):
        raise LabError(f"--jobs must be a number or 'auto', not '{jobs}'") from None
    if count < 1:
        raise LabError("--jobs must be 1 or more, or 'auto'")
    return count


def _compile_all(config: PipelineConfig, source: Path, candidates: List[dict], jobs: int) -> List[dict]:
    """Compile all candidates, ``jobs`` at a time, and return results in candidate order.

    Each candidate has its own work dir and the work is done in a
    ``torq-compile`` subprocess, so worker threads are sufficient. The debug
    info is read afterwards in this thread, one candidate at a time.
    """
    indexes = range(len(candidates))
    if jobs == 1:
        results = list(map(_compile_candidate, repeat(config), repeat(source), candidates, indexes))
    else:
        with ThreadPoolExecutor(max_workers=jobs) as pool:
            results = list(pool.map(_compile_candidate, repeat(config), repeat(source), candidates, indexes))
    for result in results:
        _read_estimate(result)
    return results


def tune(
    config: PipelineConfig,
    candidates_path: Optional[Path],
    report_path: Path,
    jobs="1",
) -> Dict:
    """Compile a baseline plus candidate flag sets and rank them by estimated cycles.

    ``candidates_path`` is a JSON file of candidate flag-sets; when ``None`` the
    built-in :data:`DEFAULT_CANDIDATES_PATH` JSON shipped with the package is
    used. The model is never executed: each candidate is compiled with
    compile-time profiling on and ranked by the compiler's estimated cycles.
    Numerical correctness is therefore not verified. ``jobs`` is the number of
    candidates compiled at the same time, or ``"auto"`` for one per CPU (see
    :func:`_resolve_jobs`).
    """
    model_path = Path(config.model_path)
    if model_path.suffix not in (".onnx", ".tflite", ".mlir"):
        raise LabError("tune requires an .onnx, .tflite, or .mlir source model")
    if not model_path.is_file():
        raise LabError(f"no such model: {model_path}")
    if report_path.resolve() == model_path.resolve():
        raise LabError("--output must not overwrite the model")
    if candidates_path is not None and report_path.resolve() == candidates_path.resolve():
        raise LabError("--output must not overwrite the candidate list")

    candidates = candidate_list(candidates_path)
    job_count = _resolve_jobs(jobs, len(candidates))
    # Import an ONNX/TFLite model and check its I/O shapes once: all the candidates
    # compile the same .mlir, and the check parses the full model with its weights.
    pipe = ModelPipeline(config)
    source = pipe.ensure_mlir()
    pipe.check_static_io_shapes(source)
    # Before any candidate starts (no thread runs yet).
    _prepare_builds_dir(config.work_dir)
    report = {
        "schema_version": 1,
        "command": "tune",
        "objective": "fewest estimated cycles (compiler profiling)",
        "selection_note": (
            "The model is never run: candidates are ranked purely by the compiler's "
            "estimated cycles from compile-time profiling. Numerical correctness is "
            "NOT verified, and the estimate can diverge from real hardware. Benchmark "
            "the recommended flags on the target before relying on them."
        ),
        "model": str(model_path),
        "chip": config.chip,
        "candidates_source": str(candidates_path if candidates_path is not None else DEFAULT_CANDIDATES_PATH),
        "jobs": job_count,
        "candidates": _compile_all(config, source, candidates, job_count),
        "recommended": None,
    }

    _add_vs_baseline(report["candidates"])
    successful = [item for item in report["candidates"] if item["status"] == "ok"]
    if successful:
        report["recommended"] = min(successful, key=itemgetter("estimated_cycles"))

    report["report_path"] = str(report_path)
    try:
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(report, indent=2) + "\n")
    except OSError as exc:
        raise LabError(f"cannot write tuning report to {report_path}: {exc}") from exc
    if not successful:
        # Show why the baseline failed: the other candidates usually fail for the same reason.
        baseline_error = report["candidates"][0]["error"].splitlines()[0]
        raise LabError(
            f"no tuning candidates compiled successfully (baseline: {baseline_error}); "
            f"details saved to {report_path}"
        )
    return report
