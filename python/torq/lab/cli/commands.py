# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Command dispatch and the installed ``torq-lab`` CLI ``main()``."""

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from torq.lab.pipeline import artifacts
from torq.lab.cli.output import Plan, StageTime, Summary, format_diagnosis, format_inspect, format_plan, format_summary
from torq.lab.cli.parser import PROG, _MODEL_SUFFIXES, _build_parser, _config_from_args, _opt, _remote_from_args
from torq.lab.cli.tuning import candidate_list, candidate_work_dir, tune
from torq.lab import LabError
from torq.lab.debug import diagnose
from torq.lab.pipeline.remote import RemoteTarget, validate_remote_options
from torq.lab.pipeline.workflow import ModelPipeline, PipelineConfig, load_config

logger = logging.getLogger("torq.lab.cli")

# Exit codes.
_OK = 0
_ERROR = 1
_COMPARISON_FAILED = 2
_USAGE_ERROR = 2  # usage errors follow argparse's exit code

# Suffixes whose compile step can fail in a way the debug diagnosis covers.
_COMPILE_SOURCE_SUFFIXES = (".onnx", ".tflite", ".mlir")


def _auto_debug(args, pipe) -> None:
    """Print the diagnosis of a failed compile step to stdout; never raises."""
    if _opt(args, "no_auto_debug", False):
        return
    if Path(pipe.config.model_path).suffix not in _COMPILE_SOURCE_SUFFIXES:
        return
    try:
        diagnosis = diagnose(pipe)
    except Exception as exc:
        logger.error("Auto-debug failed: %s", exc)
        return
    if _opt(args, "json", False):
        print(json.dumps(diagnosis.to_dict()))
    else:
        print(format_diagnosis(diagnosis))


def _hint(rest: str) -> str:
    """Format a copy-pasteable command hint, e.g. _hint('run model.vmfb')."""
    return f"{PROG} {rest}"


def _build_plan(command: str, config: PipelineConfig, remote: Optional[RemoteTarget]) -> Plan:
    validate_remote_options(config, remote, command)
    model_path = Path(config.model_path)
    import_output = Path(config.work_dir) / f"{model_path.stem}.mlir" if model_path.suffix in (".onnx", ".tflite") else None
    if model_path.suffix in (".onnx", ".tflite", ".mlir"):
        compile_output = Path(config.vmfb_path) if config.vmfb_path else Path(config.work_dir) / f"{model_path.stem}.vmfb"
    else:
        compile_output = None
    if config.input_npy:
        input_source = f"npy files: {[str(p) for p in config.input_npy]}"
    elif config.random_inputs:
        input_source = f"random (seed={config.input_seed if config.input_seed is not None else 1234})"
    else:
        input_source = "none"
    return Plan(
        command=command,
        model_path=model_path,
        import_output=import_output,
        compile_output=compile_output,
        execution_target=remote.description if remote else config.runtime_hw_type,
        input_source=input_source,
        artifacts_dir=Path(config.work_dir),
        touches_board=remote is not None,
    )


def _run_summary(
    pipe, command: str, compile_result, run_result, status: str,
    reference: Optional[str] = None, next_command: Optional[str] = None,
    profile_overview=None,
) -> Summary:
    config = pipe.config
    stages = []
    if compile_result is not None:
        stages.append(StageTime("compile", compile_result.elapsed))
    if run_result is not None and (
        run_result.wall_time is not None or pipe.remote is None or not pipe.remote.is_sr
    ):
        stages.append(StageTime("run", run_result.wall_time or 0.0))
    if config.input_npy:
        input_provenance = f"npy: {[str(p) for p in config.input_npy]}"
    elif config.random_inputs:
        input_provenance = f"random (seed={config.input_seed if config.input_seed is not None else 1234})"
    else:
        input_provenance = "none"
    quality = None
    if run_result is not None:
        quality, _ = _profile_quality(pipe, run_result)
    return Summary(
        command=command,
        status=status,
        stages=stages,
        target=pipe.remote.description if pipe.remote else config.runtime_hw_type,
        input_provenance=input_provenance,
        profile_quality=quality,
        reference=reference,
        next_command=next_command or _hint(f"inspect {pipe._vmfb_path()}"),
        profile_overview=profile_overview,
    )


def _emit_summary(args, summary: Summary) -> None:
    if _opt(args, "json", False):
        print(json.dumps(summary.to_dict()))
    else:
        logger.info(format_summary(summary))


def _status_for(comparison) -> str:
    if comparison is not None and not comparison.passed:
        return "comparison-failed"
    return "ok"


def _cmd_compile(args) -> int:
    config = _config_from_args(args)
    remote = _remote_from_args(args)
    if _opt(args, "print_plan", False):
        print(format_plan(_build_plan("compile", config, remote)))
        return _OK
    pipe = ModelPipeline(config, remote)
    try:
        compile_result = pipe.compile()
    except Exception as exc:
        pipe.write_manifest(status="error", diagnostics=str(exc))
        logger.error("Compile failed: %s", exc)
        _auto_debug(args, pipe)
        return _ERROR
    pipe.write_manifest(compile_result=compile_result)
    logger.info("Compiled: %s", compile_result.vmfb_path)
    _emit_summary(args, _run_summary(
        pipe, "compile", compile_result, None, "ok",
        next_command=_hint(f"run {compile_result.vmfb_path}"),
        profile_overview=pipe.profile_overview() if pipe.config.profile_compile else None,
    ))
    return _OK


def _cmd_debug(args) -> int:
    if not args.model and not args.config:
        # The documented debug exit codes are 0 clean, 1 diagnosed, 2 usage.
        logger.error("'model' is required unless --config is given")
        return _USAGE_ERROR
    config = _config_from_args(args)
    if _opt(args, "bisect", False) and Path(config.model_path).suffix != ".onnx":
        logger.error("bisect is ONNX-only: %s", config.model_path)
        return _USAGE_ERROR
    if config.timeout is None:
        # Bound diagnostic runs so hangs produce a timeout diagnosis.
        config.timeout = 600
    remote = _remote_from_args(args)
    if _opt(args, "print_plan", False):
        print(format_plan(_build_plan("debug", config, remote)))
        return _OK
    pipe = ModelPipeline(config, remote)
    diagnosis = diagnose(
        pipe,
        probe=_opt(args, "probe", False),
        bisect=_opt(args, "bisect", False),
    )
    if _opt(args, "json", False):
        print(json.dumps(diagnosis.to_dict()))
    else:
        logger.info(format_diagnosis(diagnosis))
    return _OK if diagnosis.cls == "ok" else _ERROR


def _cmd_run(args) -> int:
    config = _config_from_args(args)
    remote = _remote_from_args(args)
    if _opt(args, "print_plan", False):
        print(format_plan(_build_plan("run", config, remote)))
        return _OK
    pipe = ModelPipeline(config, remote)
    compile_result = None
    try:
        compile_result, vmfb = pipe.ensure_vmfb()
    except Exception as exc:
        pipe.write_manifest(compile_result=compile_result, status="error", diagnostics=str(exc))
        logger.error("Run failed: %s", exc)
        _auto_debug(args, pipe)
        return _ERROR
    if compile_result is not None:
        logger.info("Compiling %s -> %s", pipe.config.model_path, vmfb)
    try:
        run_result = pipe.run(vmfb)
    except Exception as exc:
        pipe.write_manifest(compile_result=compile_result, status="error", diagnostics=str(exc))
        logger.error("Run failed: %s", exc)
        return _ERROR
    manifest_path = pipe.write_manifest(compile_result=compile_result, run_result=run_result, status="ok")
    logger.info("Ran model; manifest: %s", manifest_path)
    _emit_summary(args, _run_summary(pipe, "run", compile_result, run_result, "ok"))
    return _OK


def _cmd_verify(args) -> int:
    # nargs="+" on --golden greedily swallows a trailing positional (e.g.
    # `verify --golden a.npy b.npy model.mlir` leaves args.model unset), so
    # detect that case and point at the corrected command rather than the
    # generic "model is required" error.
    golden = list(_opt(args, "golden", []) or [])
    if not args.model and not args.config and golden:
        swallowed = [g for g in golden if Path(g).suffix in _MODEL_SUFFIXES]
        if swallowed:
            model = swallowed[-1]
            rest = [g for g in golden if g != model]
            logger.error(
                "'model' is required; --golden swallowed the trailing positional. Try: %s",
                _hint(f"verify {model} --golden {' '.join(rest)}"),
            )
            return _ERROR

    config = _config_from_args(args)
    remote = _remote_from_args(args)
    if _opt(args, "print_plan", False):
        print(format_plan(_build_plan("verify", config, remote)))
        return _OK
    if not config.expected_output_npy and not config.reference and Path(config.model_path).suffix == ".onnx":
        config.reference = f"onnx:{Path(config.model_path)}"
    if not config.expected_output_npy and not config.reference:
        logger.error(
            "no reference to verify against: pass --golden PATH [PATH ...] or --reference onnx:PATH"
        )
        return _ERROR

    pipe = ModelPipeline(config, remote)
    compile_result = None
    try:
        compile_result, vmfb = pipe.ensure_vmfb()
    except Exception as exc:
        pipe.write_manifest(compile_result=compile_result, status="error", diagnostics=str(exc))
        logger.error("verify failed: %s", exc)
        _auto_debug(args, pipe)
        return _ERROR
    if compile_result is not None:
        logger.info("Compiling %s -> %s", pipe.config.model_path, vmfb)
    try:
        run_result = pipe.run(vmfb)
        comparison = pipe.verify_outputs(run_result)
    except Exception as exc:
        pipe.write_manifest(compile_result=compile_result, status="error", diagnostics=str(exc))
        logger.error("verify failed: %s", exc)
        return _ERROR
    status = _status_for(comparison)
    manifest_path = pipe.write_manifest(
        compile_result=compile_result, run_result=run_result, comparison=comparison, status=status
    )
    logger.info("Verified; manifest: %s", manifest_path)
    reference = ", ".join(str(p) for p in config.expected_output_npy) or config.reference
    _emit_summary(args, _run_summary(pipe, "verify", compile_result, run_result, status, reference=reference))
    return _OK if status == "ok" else _COMPARISON_FAILED


def _profile_quality(pipe, run_result):
    """Classify what a profiling run actually produced, from run_result's paths.

    Returns ``(quality, detail)``: ``("annotated", viewer_path)`` when an
    annotated report or viewer exists, ``("raw", reason)`` when only the host
    CSV exists (no debug info to annotate against, or the ``[profile]`` extra
    is missing), or ``(None, None)`` when neither was produced.
    """
    if run_result.annotated_profile or run_result.perfetto_viewer:
        return "annotated", str(run_result.perfetto_viewer or run_result.annotated_profile)
    if run_result.host_profile:
        if not pipe._has_debug_info():
            return "raw", "no debug info to annotate against"
        from torq.lab.profiling import annotate

        reason = "the [profile] extra is not installed" if annotate.pd is None else "annotation did not run"
        return "raw", reason
    return None, None


def _cmd_profile(args) -> int:
    config = _config_from_args(args)
    remote = _remote_from_args(args)
    if _opt(args, "print_plan", False):
        print(format_plan(_build_plan("profile", config, remote)))
        return _OK
    if config.profiles_dir is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        config.profiles_dir = Path(config.work_dir) / "profiles" / stamp

    pipe = ModelPipeline(config, remote)
    compile_result = None
    try:
        compile_result, run_result = pipe.profile()
    except Exception as exc:
        pipe.write_manifest(compile_result=compile_result, status="error", diagnostics=str(exc))
        logger.error("Profile failed: %s", exc)
        # profile() interleaves compile and run; the compile step is the
        # suspect only when it left no VMFB behind (a failed torq-compile
        # never leaves -o; a run failure implies the VMFB exists).
        if not pipe._vmfb_path().exists():
            _auto_debug(args, pipe)
        return _ERROR

    quality, detail = _profile_quality(pipe, run_result)
    if quality is None:
        diag = "profiling produced neither a host profile nor an annotated report"
        pipe.write_manifest(compile_result=compile_result, run_result=run_result, status="error", diagnostics=diag)
        logger.error(diag)
        return _ERROR

    manifest_path = pipe.write_manifest(compile_result=compile_result, run_result=run_result, status="ok")
    logger.info("Profiled (%s: %s); manifest: %s", quality, detail, manifest_path)
    _emit_summary(args, _run_summary(
        pipe, "profile", compile_result, run_result, "ok",
        profile_overview=pipe.profile_overview(run_result),
    ))
    return _OK


# Options of the shared groups that tune accepts but cannot use, with the reason.
_TUNE_UNUSED_OPTIONS = {
    "profile_compile": ("--profile-compile", "every build is already profiled to read the estimate"),
    "no_auto_debug": ("--no-auto-debug", "tune does not run the auto-debug"),
    "reuse_work_dir": ("--reuse-work-dir", "tune deletes the builds of an earlier run"),
}


def _vs_baseline_text(candidate: dict) -> str:
    """Return e.g. ``"-8.0% vs baseline, "`` for a candidate, or ``""`` for the baseline."""
    if candidate["name"] == "baseline" or candidate["vs_baseline_percent"] is None:
        return ""
    return f"{candidate['vs_baseline_percent']:+.1f}% vs baseline, "


def _cmd_tune(args) -> int:
    for name, (flag, reason) in _TUNE_UNUSED_OPTIONS.items():
        if _opt(args, name, False):
            logger.error("tune does not use %s: %s", flag, reason)
            return _USAGE_ERROR
    config = _config_from_args(args)
    if config.timeout is None:
        # Bound each build: an unusual flag set can make torq-compile hang.
        config.timeout = 600
    report_path = (
        Path(args.report_output)
        if args.report_output
        else Path(config.work_dir) / "tuning-report.json"
    )
    candidates_path = Path(args.candidates) if args.candidates else None
    if _opt(args, "print_plan", False):
        try:
            candidates = candidate_list(candidates_path)
        except LabError as exc:
            logger.error("%s", exc)
            return _ERROR
        print(_format_tune_plan(config, candidates, report_path))
        return _OK
    try:
        report = tune(config, candidates_path, report_path, args.jobs)
    except LabError as exc:
        logger.error("%s", exc)
        return _ERROR

    if _opt(args, "json", False):
        print(json.dumps(report))
    else:
        for candidate in report["candidates"]:
            if candidate["status"] == "ok":
                logger.info(
                    "%s: estimated cycles %d (%scompile %.3fs)",
                    candidate["name"],
                    candidate["estimated_cycles"],
                    _vs_baseline_text(candidate),
                    candidate["compile_time_s"],
                )
            else:
                # Only the first line: the full compiler diagnostics are in the report.
                logger.info("%s: %s (%s)", candidate["name"], candidate["status"], candidate["error"].splitlines()[0])
        recommendation = report["recommended"]
        logger.info(
            "Fewest estimated cycles: %s (%d; %scompile %.3fs)",
            recommendation["name"],
            recommendation["estimated_cycles"],
            _vs_baseline_text(recommendation),
            recommendation["compile_time_s"],
        )
        logger.info("Recommended compiler options: %s", recommendation["effective_compiler_options"])
        logger.info("Note: correctness is not verified; benchmark on the target before relying on these flags.")
        logger.info("Tuning report: %s", report_path)
    return _OK


def _format_tune_plan(config: PipelineConfig, candidates, report_path: Path) -> str:
    """Render what ``tune`` would compile, with no import or compile."""
    plan = _build_plan("tune", config, None)
    plan.compile_output = None
    plan.execution_target = "nothing (compile only)"
    lines = [format_plan(plan), f"  candidates ({len(candidates)}, each built with --torq-enable-profiling):"]
    for index, candidate in enumerate(candidates):
        work_dir = candidate_work_dir(config.work_dir, index, candidate["name"])
        options = " ".join([*config.compiler_options, *candidate["compiler_options"]]) or "(no extra flags)"
        lines.append(f"    {candidate['name']}: {options} -> {work_dir}")
    lines.append(f"  report: {report_path}")
    return "\n".join(lines)


def _cmd_inspect(args) -> int:
    model = _opt(args, "model")
    if not model and args.config:
        model = load_config([Path(c) for c in args.config]).get("model_path")
    if not model:
        raise SystemExit("error: 'model' is required unless --config supplies it")
    if not Path(model).exists():
        raise SystemExit(f"error: no such model or artifact: {model}")

    manifest_override = Path(_opt(args, "artifact")) if _opt(args, "artifact") else None
    source_override = Path(_opt(args, "source")) if _opt(args, "source") else None
    info = artifacts.describe(Path(model), manifest=manifest_override, source=source_override)
    if _opt(args, "function"):
        info.function = args.function
        info.provenance["function"] = "--function override"

    annotated_possible = bool(
        info.debug_dir and Path(info.debug_dir).is_dir() and any(Path(info.debug_dir).iterdir())
    )
    target = info.vmfb_path or Path(model)
    hints = [
        _hint(f"run {target}"),
        _hint(f"verify {target} --golden GOLDEN.npy"),
        _hint(f"profile {target}"),
    ]
    if _opt(args, "json", False):
        payload = info.to_manifest_dict()
        payload["annotated_profile_possible"] = annotated_possible
        payload["hints"] = hints
        print(json.dumps(payload))
    else:
        print(format_inspect(info, hints, annotated_possible))
    return _OK


def _cmd_burn(args) -> int:
    if _opt(args, "board_lease"):
        from torq.lab.burn.sr import burn_board

        return burn_board(args)
    if _opt(args, "sr_board_id"):
        raise LabError("--sr-board-id requires --board-lease for SR burn")
    if _opt(args, "zephyr_image"):
        raise LabError("--zephyr-image requires --board-lease for SR burn")
    from torq.lab.burn.tool import BurnTool

    logger.info("Starting board flashing workflow")

    # With --image-url, build version and profile come from the URL, so the CLI values are ignored
    image_url = _opt(args, "image_url")
    build_version = _opt(args, "astra_version") if not image_url else None
    profile = _opt(args, "profile") if not image_url else None
    image_base_url = _opt(args, "image_base_url") if not image_url else None
    force_flash = _opt(args, "force_flash", False)

    tool = BurnTool(
        config=None,  # Only from environment variable CONFIG_PATH
        build_version=build_version,
        profile=profile,
        image_url=image_url,
        image_base_url=image_base_url,
        board=None,  # Only from environment variable BOARD
        section=None,  # Only from environment variable SECTION
        force_flash=force_flash,
        output_dir=None,  # Only from environment variable OUTPUT_DIR
        tftp_root=None,  # Only from environment variable TFTP_ROOT
    )

    try:
        exit_code = tool.run()
        if exit_code == 0:
            logger.info("Board flashing completed successfully")
        else:
            logger.error(f"Board flashing failed with exit code {exit_code}")
        return exit_code
    except Exception as exc:
        logger.error(f"Unexpected error during board flashing: {exc}")
        return _ERROR


def main(argv=None) -> int:
    # Intercept delegated commands (gen_config, quantize, analyze, convert_static)
    # before building the parser to avoid importing onnxruntime/tensorflow at parse time.
    argv = list(sys.argv[1:] if argv is None else argv)

    if not argv:
        from torq.lab.cli.interactive import run_interactive
        return run_interactive()

    task = argv[0]
    if task == "gen_config":
        from torq.gen_config.cli import main as gen_config_main

        return gen_config_main(argv[1:])
    elif task == "quantize":
        from torq.lab.quantization.onnx.cli import main as quantize_main

        return quantize_main(argv[1:], prog="torq-lab quantize")
    elif task == "analyze":
        from torq.lab.quantization.onnx.cli import analyze_main

        return analyze_main(argv[1:])
    elif task == "convert_static":
        from torq.lab.model_tools.shape_conversion.tflite import main as convert_static_main

        return convert_static_main(argv[1:])
    elif task == "boards":
        from torq.lab.boards import main as boards_main

        return boards_main(argv[1:])
    elif task == "emulator":
        from torq.lab.emulator import main as emulator_main

        return emulator_main(argv[1:])

    parser = _build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        return args.handler(args)
    except LabError as exc:
        # Config loading and other pre-pipeline steps run outside a handler's
        # own try/except; surface their errors cleanly rather than as a traceback.
        logger.error("%s", exc)
        return _ERROR
