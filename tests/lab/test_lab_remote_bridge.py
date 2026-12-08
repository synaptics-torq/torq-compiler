# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Remote bridge contract tests using real subprocesses but no board or SSH server."""

import json
import logging
import os
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from torq.lab import LabError
from torq.lab.cli.commands import main
from torq.lab.cli.parser import _build_parser, _remote_from_args
from torq.lab.pipeline.io import MlirIoSpec, TensorType
from torq.lab.pipeline.remote import (
    AstraSRExecutor, LocalCommandRunner, RemoteCommandError, RemoteStageError,
    RemoteTarget, SSHCommandRunner, SrBridgeTargetConfig, SrPoolError,
)
from torq.lab.pipeline.workflow import ModelPipeline, PipelineConfig


_CLI = """
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

mode = os.environ.get("SR_FAKE_MODE")
if "--automation-version" in sys.argv:
    if mode == "legacy":
        sys.exit("unrecognized arguments: --automation-version")
    if mode == "probe-warning":
        print("probe warning on stderr", file=sys.stderr)
    print(json.dumps({"schema_version": 1, "default_function": "main", "max_outputs": 2,
                      "board_pool_version": 1, "data_transport_version": 1}))
    sys.exit(0)
p = argparse.ArgumentParser()
for flag in ("console-com", "jtag-cfg", "work-dir", "model",
             "output-dir", "result-json", "request-id", "lock-file", "timeout"):
    p.add_argument("--" + flag, required=True)
p.add_argument("--input", action="append", default=[])
p.add_argument("--pool-lease-stdin", action="store_true")
a = p.parse_args()
lease = json.load(sys.stdin)["lease"] if a.pool_lease_stdin else None
root = Path(a.work_dir)
if mode == "timeout":
    time.sleep(20)
if mode == "no-result":
    sys.exit(0)
if mode == "malformed":
    Path(a.result_json).write_text("{")
    sys.exit(0)
outputs = []
Path(a.output_dir).mkdir()
for i, source in enumerate(a.input):
    data = Path(source).read_bytes()
    path = Path(a.output_dir) / ("output_%d.bin" % i)
    path.write_bytes(data)
    outputs.append({"index": i, "path": str(path.relative_to(root)),
                    "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
result = {"schema_version": 1, "request_id": a.request_id, "status": "ok",
          "inputs": [{"index": i, "bytes": Path(s).stat().st_size} for i, s in enumerate(a.input)],
          "outputs": outputs}
if lease is not None:
    result["board_id"] = lease["board"]["board_id"]
    result["incarnation"] = lease["board"]["incarnation"]
    if mode == "wrong-board":
        result["board_id"] = "another-board"
    if mode == "disconnect":
        result.update(status="error", error_code="board_disconnected")
if mode == "stale":
    result["request_id"] = "previous-run"
elif mode == "wrong-status":
    result["status"] = "error"
elif mode == "missing":
    outputs.pop()
elif mode == "extra":
    outputs.append(outputs[0])
elif mode == "bad-size":
    outputs[0]["bytes"] += 1
elif mode == "bad-sha":
    outputs[0]["sha256"] = "0" * 64
elif mode == "bad-second-sha":
    outputs[-1]["sha256"] = "0" * 64
elif mode == "truncated":
    (root / outputs[0]["path"]).write_bytes(b"x")
elif mode == "escape":
    outputs[0]["path"] = "../outside.bin"
elif mode == "absolute":
    outputs[0]["path"] = str(root / outputs[0]["path"])
elif mode == "symlink":
    path = root / outputs[0]["path"]
    outside = root.parent / "outside.bin"
    outside.write_bytes(path.read_bytes())
    path.unlink()
    path.symlink_to(outside)
elif mode == "input-count":
    result["inputs"].pop()
elif mode == "input-size":
    result["inputs"][0]["bytes"] += 1
Path(a.result_json).write_text(json.dumps(result))
print("inference finished")
if mode in ("failure", "disconnect"):
    sys.exit("inference failed despite output files")
"""


@pytest.fixture
def bench(tmp_path):
    root = tmp_path / "assets root 'quoted'; not-a-command"
    (root / "hosttool").mkdir(parents=True)
    (root / "hosttool" / "rdk.cfg").write_text("# config")
    cli = tmp_path / "tool bin 'quoted'" / "torq-cli"
    cli.parent.mkdir(parents=True)
    cli.write_text(f"#!{sys.executable}\n{_CLI}")
    cli.chmod(0o755)
    config = SrBridgeTargetConfig(
        host_transport="local", assets_root=str(root),
        torq_cli=str(cli), python=sys.executable,
        console_com=3, jtag_cfg="rdk.cfg",
        workspace_root=str(tmp_path / "work spaces 'quoted'"),
        lock_file=str(tmp_path / "bench.lock"),
    )
    return RemoteTarget("localhost", sr=config)


def _case(tmp_path, target, count=1):
    model = tmp_path / "model.vmfb"
    model.write_bytes(b"SR VMFB")
    paths = []
    for idx in range(count):
        source = tmp_path / f"source{idx}" / "same-name.bin"
        source.parent.mkdir()
        np.array([idx + 1], dtype=np.float32).tofile(source)
        paths.append(source)
    outputs = [tmp_path / "outputs" / f"output_{i}.bin" for i in range(count)]
    specs = [TensorType([1], "f32") for _ in range(count)]
    return AstraSRExecutor(
        target, model, "main", paths, outputs, MlirIoSpec(specs, specs),
        artifacts_dir=tmp_path / "diagnostics",
    )


def test_local_multi_input_output_staging_and_cleanup(tmp_path, bench):
    executor = _case(tmp_path, bench, count=2)
    outcome = executor.run()
    assert [p.read_bytes() for p in executor.output_paths] == [p.read_bytes() for p in executor.input_paths]
    assert not Path(executor.workspace).exists()
    assert outcome.wall_time is None
    assert (executor.artifacts_dir / "cli.log").read_text() == "inference finished\n"
    assert outcome.execution["result"]["request_id"] == executor.request_id
    assert "--flash-zephyr" not in outcome.command
    assert "--function" not in outcome.command
    assert "--data-transport" not in outcome.command


@pytest.mark.parametrize("mode", ["ok", "wrong-board", "disconnect"])
def test_pooled_execution_uses_private_stdin_and_checks_board(tmp_path, bench, monkeypatch, mode):
    executor = _case(tmp_path, bench)
    executor.lease = {
        "token": "private-lease-token",
        "board": {"board_id": "board-a", "incarnation": "connection-a"},
    }
    checked = []
    executor.before_publish = lambda: checked.append("lease checked")
    monkeypatch.setenv("SR_FAKE_MODE", mode)
    if mode == "disconnect":
        with pytest.raises(SrPoolError) as error:
            executor.run()
        assert error.value.code == "board_disconnected"
    elif mode == "wrong-board":
        with pytest.raises(RemoteStageError, match="acquired board"):
            executor.run()
    else:
        outcome = executor.run()
        assert checked == ["lease checked"]
        assert outcome.execution["result"]["board_id"] == "board-a"
    assert executor.output_paths[0].exists() == (mode == "ok")
    assert "private-lease-token" not in (executor.artifacts_dir / "command.json").read_text()


def test_malformed_failure_result_does_not_hide_execution_error(tmp_path, bench, monkeypatch):
    executor = _case(tmp_path, bench)
    executor.lease = {
        "token": "private-lease-token",
        "board": {"board_id": "board-a", "incarnation": "connection-a"},
    }
    monkeypatch.setenv("SR_FAKE_MODE", "failure")
    fetch = AstraSRExecutor._fetch

    def malformed_result(self, relative, destination, size=-1):
        if relative == "result.json":
            destination.write_text("{")
        else:
            fetch(self, relative, destination, size)

    monkeypatch.setattr(AstraSRExecutor, "_fetch", malformed_result)
    with pytest.raises(RemoteStageError, match="inference failed despite output files"):
        executor.run()


def test_ssh_uses_explicit_transport_and_quotes_remote_argv(tmp_path, bench, monkeypatch):
    calls = []

    class SSH:
        def __init__(self, address, **kwargs):
            calls.append((address, kwargs))

        def run_cmd(self, command, *, combine_stderr=True, timeout=None):
            # Like ssh, the remote shell parses the joined argv; no pre-quoting by callers.
            proc = subprocess.run(["sh", "-c", shlex.join(command)], text=True, capture_output=True, check=True)
            return proc.stdout + (proc.stderr if combine_stderr else "")

        def copy_files(self, source, destination, *, board_dst, timeout):
            assert timeout == 300
            calls.append(board_dst)
            shutil.copyfile(source, destination)

    monkeypatch.setattr("torq.lab.pipeline.remote.SSHCommandRunner", SSH)
    target = RemoteTarget(
        "qa@bridge", port=2222, private_key="/keys/bridge",
        sr=SrBridgeTargetConfig.from_dict({**bench.sr.to_dict(), "host_transport": "ssh"}),
    )
    outcome = _case(tmp_path, target).run()
    assert outcome.execution["host_transport"] == "ssh"
    assert calls[0][0] == "qa@bridge"
    assert calls[0][1]["port"] == 2222
    assert calls[0][1]["private_key"] == "/keys/bridge"
    assert True in calls and False in calls


@pytest.mark.parametrize("mode,stage", [
    ("legacy", "preflight"), ("no-result", "pull-results"), ("malformed", "validate-results"),
    ("stale", "validate-results"),
    ("wrong-status", "validate-results"), ("missing", "validate-results"),
    ("extra", "validate-results"), ("bad-size", "validate-results"),
    ("bad-sha", "validate-results"), ("truncated", "pull-results"),
    ("escape", "pull-results"), ("absolute", "pull-results"), ("symlink", "pull-results"),
    ("input-count", "validate-results"), ("input-size", "validate-results"),
    ("failure", "execute"),
])
def test_invalid_results_never_replace_previous_outputs(tmp_path, bench, monkeypatch, mode, stage):
    executor = _case(tmp_path, bench)
    executor.output_paths[0].parent.mkdir()
    executor.output_paths[0].write_bytes(b"previous output")
    monkeypatch.setenv("SR_FAKE_MODE", mode)
    with pytest.raises(RemoteStageError) as error:
        executor.run()
    assert error.value.stage == stage
    assert executor.output_paths[0].read_bytes() == b"previous output"
    assert "workspace=" in str(error.value)
    if mode != "legacy":
        assert Path(executor.workspace).exists()
    if mode == "failure":
        assert "inference failed" in (executor.artifacts_dir / "cli.log").read_text()
        assert (executor.artifacts_dir / "result.json").exists()


def test_all_outputs_validated_before_publication(tmp_path, bench, monkeypatch):
    executor = _case(tmp_path, bench, count=2)
    monkeypatch.setenv("SR_FAKE_MODE", "bad-second-sha")
    with pytest.raises(RemoteStageError, match="SHA-256 mismatch"):
        executor.run()
    assert all(not path.exists() for path in executor.output_paths)


def test_output_publish_failure_rolls_back_all_destinations(tmp_path, bench, monkeypatch):
    executor = _case(tmp_path, bench, count=2)
    first, second = executor.output_paths
    first.parent.mkdir(parents=True)
    first.write_bytes(b"previous output")
    original_replace = os.replace
    failed = False

    def replace(source, destination):
        nonlocal failed
        if Path(destination) == second and not failed:
            failed = True
            raise OSError("injected replace failure")
        original_replace(source, destination)

    monkeypatch.setattr("torq.lab.pipeline.remote.os.replace", replace)
    with pytest.raises(RemoteStageError, match="injected replace failure"):
        executor.run()

    assert first.read_bytes() == b"previous output"
    assert not second.exists()


@pytest.mark.parametrize("spec", [TensorType([None], "f32"), TensorType([1], "i1")])
def test_unsupported_layout_rejected_before_connection(tmp_path, bench, spec):
    executor = _case(tmp_path, bench)
    executor.spec = MlirIoSpec([spec], [spec])
    with pytest.raises(RemoteStageError) as error:
        executor.run()
    assert error.value.stage == "validate"
    assert not Path(bench.sr.workspace_root).exists()


def test_function_must_match_cli_default_before_staging(tmp_path, bench):
    executor = _case(tmp_path, bench)
    executor.function = "unsupported_entry"
    with pytest.raises(RemoteStageError, match="requested default function"):
        executor.run()
    assert not Path(bench.sr.workspace_root).exists()


def test_output_count_must_not_exceed_cli_capability(tmp_path, bench):
    executor = _case(tmp_path, bench, count=3)
    with pytest.raises(RemoteStageError, match="output count"):
        executor.run()
    assert not Path(bench.sr.workspace_root).exists()


def test_config_manifest_roundtrip_and_explicit_ssh_overrides(tmp_path, bench):
    config_path = tmp_path / "config.json"
    remote = bench.to_dict()
    remote.update(address="qa@bridge", port=2222, private_key="/old/key")
    remote["sr"]["host_transport"] = "ssh"
    config_path.write_text(json.dumps({"config": {"remote": remote}}))
    args = _build_parser().parse_args([
        "run", "--config", str(config_path), "--remote", "other@bridge",
        "--remote-port", "2223", "--remote-key", "/new/key",
    ])
    target = _remote_from_args(args)
    assert target.address == "other@bridge"
    assert target.port == 2223
    assert target.private_key == "/new/key"
    assert RemoteTarget.from_manifest({"config": {"remote": target.to_dict()}}) == target
    args = _build_parser().parse_args(["run", "--config", str(config_path)])
    assert _remote_from_args(args).port == 2222


def test_remote_options_without_target_stay_local():
    args = _build_parser().parse_args(["run", "--remote-port", "2222", "--remote-key", "/key"])
    assert _remote_from_args(args) is None


@pytest.mark.parametrize("changes", [
    {"stage_runner": "/runner"},
    {"port": 2222}, {"address": "other-host"},
])
def test_incompatible_target_config_fails(bench, changes):
    with pytest.raises(LabError):
        RemoteTarget.from_dict({**bench.to_dict(), **changes})


@pytest.mark.parametrize("changes", [
    {"console_com": -1}, {"jtag_cfg": "../rdk.cfg"}, {"python": "python3"},
    {"workspace_root": "/"}, {"host_transport": "adb"}, {"unknown_setting": True},
    {"data_transport": "jtag"},
])
def test_malformed_sr_settings_fail(bench, changes):
    with pytest.raises(LabError):
        SrBridgeTargetConfig.from_dict({**bench.sr.to_dict(), **changes})


def _pipeline_config(tmp_path):
    model = tmp_path / "model.vmfb"
    model.write_bytes(b"VMFB")
    data = tmp_path / "input.npy"
    np.save(data, np.array([2.0], dtype=np.float32))
    return PipelineConfig(
        model, tmp_path / "run", input_specs=["1xf32"], output_specs=["1xf32"],
        input_npy=[data], expected_output_npy=[data],
    )


def test_pipeline_verify_and_manifest(tmp_path, bench):
    assert RemoteTarget.from_dict(bench.to_dict()) == bench
    config = _pipeline_config(tmp_path)
    pipe = ModelPipeline(config, bench)
    result = pipe.run()
    assert pipe.verify_outputs(result).passed
    assert result.host_profile is None
    assert result.wall_time is None
    manifest_path = pipe.write_manifest(run_result=result)
    manifest = json.loads(manifest_path.read_text())
    assert manifest["results"]["run"]["execution"]["backend"] == "sr-cli"
    assert manifest["results"]["run"]["wall_time_s"] is None
    assert RemoteTarget.from_manifest(manifest) == bench
    restored = ModelPipeline(PipelineConfig.from_manifest(manifest), RemoteTarget.from_manifest(manifest))
    rerun = restored.run()
    assert restored.verify_outputs(rerun).passed
    assert rerun.execution["request_id"] != result.execution["request_id"]


def test_pipeline_converted_io_uses_runtime_tensor_sizes(tmp_path, bench):
    config = _pipeline_config(tmp_path)
    config.convert_io_dtypes = ["all"]
    result = ModelPipeline(config, bench).run()
    assert result.outputs[0].dtype.name == "bfloat16"
    assert result.outputs[0].tolist() == [2.0]
    assert result.output_paths[0].stat().st_size == 2


@pytest.mark.parametrize("mismatch,expected", [(False, 0), (True, 2)])
def test_cli_verification_exit_codes(tmp_path, bench, capsys, mismatch, expected):
    config = _pipeline_config(tmp_path)
    if mismatch:
        golden = tmp_path / "wrong.npy"
        np.save(golden, np.array([100.0], dtype=np.float32))
        config.expected_output_npy = [golden]
    path = tmp_path / "case.json"
    path.write_text(json.dumps({**config.to_dict(), "remote": bench.to_dict()}))
    assert main(["verify", "--config", str(path), "--json"]) == expected
    summary = json.loads(capsys.readouterr().out)
    assert "sr-cli via local:localhost" == summary["target"]
    assert summary["stages"] == []


def test_cli_zero_exit_without_result_is_run_failure(tmp_path, bench, monkeypatch):
    config = _pipeline_config(tmp_path)
    path = tmp_path / "case.json"
    path.write_text(json.dumps({**config.to_dict(), "remote": bench.to_dict()}))
    monkeypatch.setenv("SR_FAKE_MODE", "no-result")
    assert main(["verify", "--config", str(path)]) == 1
    manifest = json.loads((config.work_dir / "manifest.json").read_text())
    assert manifest["status"] == "error"
    assert "pull-results" in manifest["results"]["diagnostics"]
    assert "run" not in manifest["results"]


def test_plan_is_hardware_free(tmp_path, bench, capsys):
    config = _pipeline_config(tmp_path)
    path = tmp_path / "case.json"
    path.write_text(json.dumps({**config.to_dict(), "remote": bench.to_dict()}))
    shutil.rmtree(bench.sr.assets_root)
    assert main(["verify", "--config", str(path), "--print-plan"]) == 0
    assert "sr-cli via local:localhost" in capsys.readouterr().out
    assert not Path(bench.sr.workspace_root).exists()


@pytest.mark.parametrize("changes", [
    {"profile_runtime": True}, {"runtime_options": ["--torq_profile=trace"]},
    {"run_tool": "/some/runner"}, {"runtime_hw_type": "astra_machina"},
    {"model_path": Path("source.onnx")},
])
def test_unsupported_pipeline_options_fail_early(tmp_path, bench, changes):
    config = _pipeline_config(tmp_path)
    for name, value in changes.items():
        setattr(config, name, value)
    with pytest.raises(LabError):
        ModelPipeline(config, bench)
    assert not Path(bench.sr.workspace_root).exists()


def test_input_shape_mismatch_fails_before_board_contact(tmp_path, bench):
    config = _pipeline_config(tmp_path)
    config.input_specs = ["1x1xf32"]
    with pytest.raises(LabError, match="shape"):
        ModelPipeline(config, bench).run()
    assert not Path(bench.sr.workspace_root).exists()


def test_sr_ssh_copies_are_bounded(monkeypatch):
    def timeout(*args, **kwargs):
        assert kwargs["timeout"] == 7
        raise subprocess.TimeoutExpired(args[0], 7)

    monkeypatch.setattr(subprocess, "check_output", timeout)
    runner = SSHCommandRunner("bridge")
    with pytest.raises(RemoteCommandError, match="timed out"):
        runner.copy_files("source", "/destination", board_dst=True, timeout=7)


def test_local_command_timeout_is_bounded(bench):
    start = time.monotonic()
    with pytest.raises(RemoteCommandError, match="Timed out"):
        LocalCommandRunner().run_cmd([sys.executable, "-c", "import time; time.sleep(20)"], timeout=1)
    assert time.monotonic() - start < 10


def test_probe_stderr_does_not_corrupt_local_capability_json(tmp_path, bench, monkeypatch, caplog):
    monkeypatch.setenv("SR_FAKE_MODE", "probe-warning")
    _case(tmp_path, bench).run()
    assert "probe warning on stderr" in caplog.text


def test_ssh_probe_keeps_json_separate_from_host_key_warnings(monkeypatch, caplog):
    def run(command, **kwargs):
        assert kwargs["stderr"] == subprocess.PIPE
        return subprocess.CompletedProcess(command, 0, '{"schema_version": 1}', "SSH host-key warning\n")

    monkeypatch.setattr(subprocess, "run", run)
    runner = SSHCommandRunner("bridge")
    result = runner.run_cmd(["cli --automation-version"], combine_stderr=False)
    assert json.loads(result)["schema_version"] == 1
    assert "SSH host-key warning" in caplog.text


@pytest.mark.parametrize("level", [logging.INFO, logging.DEBUG])
@pytest.mark.parametrize("combine_stderr", [False, True])
def test_ssh_command_and_copy_details_keep_sl_log_level(monkeypatch, caplog, level, combine_stderr):
    caplog.set_level(level)
    monkeypatch.setattr(subprocess, "check_output", lambda *args, **kwargs: "output")
    monkeypatch.setattr(
        subprocess, "run",
        lambda command, **kwargs: subprocess.CompletedProcess(command, 0, "output", ""),
    )
    runner = SSHCommandRunner("bridge")
    command = ["python -c 'print(\"internal helper\")'"]

    assert runner.run_cmd(command, combine_stderr=combine_stderr) == "output"
    runner.copy_files("model.vmfb", "/workspace/model.vmfb", board_dst=True)

    assert "internal helper" in caplog.text
    assert 'Copied "model.vmfb"' in caplog.text


def test_ssh_command_timeout_is_per_call(monkeypatch):
    observed = []
    monkeypatch.setattr(
        subprocess, "run",
        lambda command, **kwargs: observed.append(kwargs["timeout"]) or subprocess.CompletedProcess(command, 0, "output", ""),
    )
    runner = SSHCommandRunner("bridge", timeout=5)

    assert runner.run_cmd(["long-running-command"], timeout=45) == "output"
    assert runner.timeout == 5
    assert observed == [45]


def test_ssh_known_hosts_is_opt_in_for_sr(tmp_path):
    known_hosts = tmp_path / "known_hosts"
    known_hosts.write_text("bridge ssh-ed25519 AAAA\n")

    sl_runner = SSHCommandRunner("sl-board")
    sr_runner = SSHCommandRunner("sr-bridge", known_hosts=str(known_hosts))

    assert "StrictHostKeyChecking=no" in sl_runner.ssh_options
    assert f"UserKnownHostsFile={known_hosts}" in sr_runner.ssh_options
    assert "StrictHostKeyChecking=yes" in sr_runner.ssh_options


def test_execute_timeout_retains_workspace_and_diagnostics(tmp_path, bench, monkeypatch):
    executor = _case(tmp_path, bench)
    original = LocalCommandRunner.run_cmd

    def run(host, command, **kwargs):
        if "--request-id" in command:
            raise RemoteCommandError("inference", "Timed out: host operation may still be cleaning up")
        return original(host, command, **kwargs)

    monkeypatch.setattr(LocalCommandRunner, "run_cmd", run)
    with pytest.raises(RemoteStageError, match="Timed out"):
        executor.run()
    assert Path(executor.workspace).exists()
    assert "Timed out" in (executor.artifacts_dir / "cli.log").read_text()
    assert not executor.output_paths[0].exists()


def test_corrupt_upload_fails_before_inference(tmp_path, bench, monkeypatch):
    executor = _case(tmp_path, bench)
    original = LocalCommandRunner.copy_files

    def copy_files(host, source, destination, *, board_dst=False, timeout=None):
        original(host, source, destination, board_dst=board_dst, timeout=timeout)
        if board_dst and destination.endswith("input_0.bin"):
            Path(destination).write_bytes(b"oops")

    monkeypatch.setattr(LocalCommandRunner, "copy_files", copy_files)
    with pytest.raises(RemoteStageError, match="staged file SHA-256 mismatch") as error:
        executor.run()
    assert error.value.stage == "stage-model"
    assert not (executor.artifacts_dir / "command.json").exists()
