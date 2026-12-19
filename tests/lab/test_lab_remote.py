# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Remote execution tests using a fake transport (no hardware)."""

from pathlib import Path

import pytest

from torq.lab.pipeline.remote import AstraSLExecutor, RemoteStageError, RemoteTarget, parse_board_wall_time
from torq.lab.pipeline.workflow import ModelPipeline, PipelineConfig

TOSA_MLIR = """
module {
  func.func @main(%arg0: tensor<1x4xf32>) -> tensor<1x4xf32> {
    return %arg0 : tensor<1x4xf32>
  }
}
"""


class FakeRunner:
    """Records run_cmd/copy_files; returns a canned 'time' output; fakes pullback."""

    def __init__(self, time_output="real\t0m2.500s\nuser\t0m0.100s\n", pull_payload=b"\x00" * 16):
        self.calls = []
        self.copies = []
        self.time_output = time_output
        self.pull_payload = pull_payload

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def run_cmd(self, cmd):
        self.calls.append(cmd)
        if isinstance(cmd, str) and cmd.startswith("time {"):
            return self.time_output
        return ""

    def copy_files(self, src, dst, recursive=False, board_dst=False, verbose=False):
        self.copies.append((str(src), str(dst), recursive, board_dst))
        if not board_dst:  # pull: materialize the local destination
            p = Path(dst)
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(self.pull_payload)


def test_parse_board_wall_time():
    assert parse_board_wall_time("real\t0m2.500s\n") == 2.5
    assert parse_board_wall_time("real 1m3.000s") == 63.0
    assert parse_board_wall_time("no time here") is None
    assert parse_board_wall_time(None) is None


def test_rewrite_arg_with_remote_path():
    ex = AstraSLExecutor(RemoteTarget("host"), "/l/model.vmfb", "main", [], [], [])
    arg, local, remote = ex._rewrite_arg_with_remote_path("--input=1x4xf32=@/local/in.bin")
    assert arg == "--input=1x4xf32=@/tmp/model/in.bin"
    assert local == Path("/local/in.bin")
    assert str(remote) == "/tmp/model/in.bin"
    assert ex._rewrite_arg_with_remote_path("--flag") == ("--flag", None, None)


def test_rewrite_runtime_opts():
    ex = AstraSLExecutor(
        RemoteTarget("host"), "/l/model.vmfb", "main", [], [],
        ["--torq_profile_host=/l/host.csv", "--torq_dump_buffers_dir=/l/buf", "--plain=1"],
    )
    fake = FakeRunner()
    opts, out_files, out_dirs = ex._rewrite_runtime_opts(fake)
    assert "--torq_profile_host=/tmp/model/host.csv" in opts
    assert "--torq_dump_buffers_dir=/tmp/model/buf" in opts
    assert "--plain=1" in opts
    assert out_files == {"/tmp/model/host.csv": Path("/l/host.csv")}
    assert out_dirs == {"/tmp/model/buf": Path("/l/buf")}
    assert ["mkdir", "-p", "/tmp/model/buf"] in fake.calls


def test_remote_executor_run(tmp_path, monkeypatch):
    vmfb = tmp_path / "model.vmfb"
    vmfb.write_bytes(b"x")
    in_bin = tmp_path / "in.bin"
    in_bin.write_bytes(b"y")
    local_out = tmp_path / "out" / "outputs" / "output_0.bin"
    local_prof = tmp_path / "out" / "profiles" / "host_profile.csv"

    fake = FakeRunner()
    monkeypatch.setattr("torq.lab.pipeline.remote.remote_command_runner_factory", lambda *a, **k: fake)

    ex = AstraSLExecutor(
        RemoteTarget(address="user@host", port=2222),
        vmfb, "main",
        [f"--input=1x4xf32=@{in_bin}"],
        [f"--output=@{local_out}"],
        ["--torq_hw_type=astra_machina", f"--torq_profile_host={local_prof}"],
        timeout=15,
    )
    outcome = ex.run()

    assert outcome.wall_time == 2.5
    assert "--module=/tmp/model/model.vmfb" in outcome.command
    assert "--function=main" in outcome.command
    assert "--input=1x4xf32=@/tmp/model/in.bin" in outcome.command
    assert "--output=@/tmp/model/output_0.bin" in outcome.command
    assert "--torq_profile_host=/tmp/model/host_profile.csv" in outcome.command
    # vmfb + input staged to the board
    assert any(src == str(vmfb) and board for (src, _dst, _r, board) in fake.copies)
    assert any(src == str(in_bin) and board for (src, _dst, _r, board) in fake.copies)
    # outputs + profile pulled back locally
    assert local_out.exists()
    assert local_prof.exists()


@pytest.mark.parametrize("profile, emulated, execution", [
    (True, True, {"emulator": True}),
    (True, False, {}),
    # Only a profiling run checks: a plain run sends no extra command to the board
    (False, True, {}),
])
def test_remote_executor_tells_an_emulated_board(tmp_path, monkeypatch, profile, emulated, execution):
    from torq.lab.emulator import EMULATOR_VERSION_FILE

    vmfb = tmp_path / "model.vmfb"
    vmfb.write_bytes(b"x")

    class EmulatorRunner(FakeRunner):
        def run_cmd(self, cmd):
            output = super().run_cmd(cmd)
            if isinstance(cmd, str) and EMULATOR_VERSION_FILE in cmd and emulated:
                return "emulator\n"
            return output

    fake = EmulatorRunner()
    monkeypatch.setattr("torq.lab.pipeline.remote.remote_command_runner_factory", lambda *a, **k: fake)
    runtime_opts = [f"--torq_profile_host={tmp_path / 'host_profile.csv'}"] if profile else []
    ex = AstraSLExecutor(RemoteTarget(address="user@host"), vmfb, "main", [], [], runtime_opts)

    assert ex.run().execution == execution
    checks = [cmd for cmd in fake.calls if isinstance(cmd, str) and EMULATOR_VERSION_FILE in cmd]
    assert len(checks) == (1 if profile else 0)


def test_stage_model_failure_is_reported_by_stage(tmp_path, monkeypatch):
    vmfb = tmp_path / "model.vmfb"
    vmfb.write_bytes(b"x")

    class FailingRunner(FakeRunner):
        def copy_files(self, src, dst, recursive=False, board_dst=False, verbose=False):
            if board_dst and str(src) == str(vmfb):
                raise RuntimeError("scp: connection refused")
            return super().copy_files(src, dst, recursive=recursive, board_dst=board_dst, verbose=verbose)

    fake = FailingRunner()
    monkeypatch.setattr("torq.lab.pipeline.remote.remote_command_runner_factory", lambda *a, **k: fake)

    ex = AstraSLExecutor(RemoteTarget(address="user@host"), vmfb, "main", [], [], [])
    with pytest.raises(RemoteStageError) as excinfo:
        ex.run()
    assert excinfo.value.stage == "stage-model"
    assert "scp: connection refused" in str(excinfo.value)


def test_pipeline_run_remote(tmp_path, monkeypatch):
    model = tmp_path / "model.mlir"
    model.write_text(TOSA_MLIR)
    vmfb = tmp_path / "model.vmfb"
    vmfb.write_bytes(b"x")

    fake = FakeRunner()
    monkeypatch.setattr("torq.lab.pipeline.remote.remote_command_runner_factory", lambda *a, **k: fake)

    config = PipelineConfig(
        model_path=model, work_dir=tmp_path / "out",
        random_inputs=True, profile_runtime=True, runtime_hw_type="astra_machina",
    )
    result = ModelPipeline(config, remote=RemoteTarget(address="user@host")).run(vmfb)

    assert result.wall_time == 2.5
    assert len(result.outputs) == 1
    assert result.outputs[0].shape == (1, 4)
    assert result.host_profile is not None and result.host_profile.exists()
