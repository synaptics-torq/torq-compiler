import subprocess
from unittest.mock import Mock

import pytest

from torq.lab.pipeline import remote


@pytest.fixture
def ssh_runner():
    return remote.SSHCommandRunner("user@host", timeout=15, port=2222)


def test_factory_uses_adb_for_a_connected_serial(monkeypatch):
    monkeypatch.setattr(remote, "_is_known_adb_device", Mock(return_value=True))
    monkeypatch.setattr(remote.ADBCommandRunner, "_ensure_server", Mock())
    monkeypatch.setattr(remote.ADBCommandRunner, "_init_connection", Mock())

    runner = remote.remote_command_runner_factory("test-device", timeout=30)

    assert isinstance(runner, remote.ADBCommandRunner)
    assert runner._target == "test-device"


def test_ssh_result_returns_status_and_separate_streams(monkeypatch, ssh_runner):
    command = "printf output; printf diagnostic >&2"
    expected_args = [
        "ssh", "-T", "-p", "2222",
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "user@host", command,
    ]
    expected = subprocess.CompletedProcess(
        expected_args, 7, stdout="output", stderr="diagnostic",
    )
    run = Mock(return_value=expected)
    monkeypatch.setattr(remote.subprocess, "run", run)

    result = ssh_runner.run_cmd_result(command, timeout=30)

    assert result is not expected
    assert (result.returncode, result.stdout, result.stderr) == (
        7, "output", "diagnostic",
    )
    run.assert_called_once_with(
        expected_args, capture_output=True, text=True, timeout=30, check=False,
    )


def test_ssh_run_cmd_preserves_input_timeout_and_multiplex(monkeypatch, ssh_runner):
    ssh_runner.multiplex = True
    ssh_runner.ssh_socket = "socket"
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "output", "warning"))
    monkeypatch.setattr(remote.subprocess, "run", run)

    assert ssh_runner.run_cmd(
        ["echo", "hello world"], combine_stderr=False,
        input_text="input", timeout=30,
    ) == "output"
    args, kwargs = run.call_args
    assert args[0] == [
        "ssh", "-T", "-o", "ControlMaster=no", "-o", "ControlPath=socket",
        "-p", "2222", *ssh_runner.ssh_options, "user@host", "echo 'hello world'",
    ]
    assert kwargs == {
        "text": True, "stdout": subprocess.PIPE, "stderr": subprocess.PIPE,
        "timeout": 30, "check": True, "input": "input",
    }


def test_ssh_result_with_input_preserves_bytes_and_decodes_output(
    monkeypatch, ssh_runner,
):
    command = ["tar", "-xf", "-", "-C", "/remote path"]
    input_data = b"\x00\xffarchive"
    expected_args = [
        "ssh", "-T", "-p", "2222",
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "user@host", "tar -xf - -C '/remote path'",
    ]
    expected = subprocess.CompletedProcess(
        expected_args, 0, stdout=b"ok \xff", stderr=b"",
    )
    run = Mock(return_value=expected)
    monkeypatch.setattr(remote.subprocess, "run", run)

    result = ssh_runner.run_cmd_result_with_input(
        command, input_data, timeout=3600,
    )

    assert (result.returncode, result.stdout, result.stderr) == (0, "ok \ufffd", "")
    run.assert_called_once_with(
        expected_args, input=input_data, capture_output=True,
        timeout=3600, check=False,
    )


@pytest.mark.parametrize("error", [
    subprocess.TimeoutExpired(
        ["ssh", "user@host", "sleep 10"], 0.5,
        output=b"partial stdout", stderr=b"partial stderr",
    ),
    FileNotFoundError("ssh executable missing"),
])
def test_ssh_result_reports_timeout_and_launch_errors(
    monkeypatch, ssh_runner, error,
):
    monkeypatch.setattr(remote.subprocess, "run", Mock(side_effect=error))

    with pytest.raises(remote.RemoteCommandError) as caught:
        ssh_runner.run_cmd_result("sleep 10", timeout=0.5)

    assert caught.value.__cause__ is error
    if isinstance(error, subprocess.TimeoutExpired):
        assert "0.5s" in caught.value.output
        assert "partial stdout" in caught.value.output
        assert "partial stderr" in caught.value.output
    else:
        assert "ssh executable missing" in caught.value.output


@pytest.mark.parametrize("board_dst", [False, True])
def test_ssh_copy_returns_structured_result(monkeypatch, ssh_runner, board_dst):
    expected_args = [
        "scp", "-r",
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-P", "2222",
        "local dir" if board_dst else "user@host:/remote dir",
        "user@host:/remote dir" if board_dst else "local dir",
    ]
    expected = subprocess.CompletedProcess(
        expected_args, 9, stdout="progress", stderr="copy diagnostic",
    )
    run = Mock(return_value=expected)
    monkeypatch.setattr(remote.subprocess, "run", run)

    result = ssh_runner.copy_files(
        "local dir" if board_dst else "/remote dir",
        "/remote dir" if board_dst else "local dir",
        recursive=True, board_dst=board_dst, timeout=10800, check=False,
    )

    assert result is expected
    run.assert_called_once_with(
        expected_args, capture_output=True, text=True,
        timeout=10800, check=False,
    )


def test_ssh_copy_default_raises_and_success_returns_none(
    monkeypatch, ssh_runner,
):
    args = [
        "scp",
        "-o", "BatchMode=yes", "-o", "ConnectTimeout=15",
        "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null",
        "-P", "2222", "local", "user@host:/remote",
    ]
    monkeypatch.setattr(
        remote.subprocess,
        "run",
        Mock(side_effect=subprocess.CalledProcessError(
            4, args, output="copy failed", stderr="diagnostic",
        )),
    )

    with pytest.raises(remote.RemoteCommandError, match="copy failed") as caught:
        ssh_runner.copy_files("local", "/remote", board_dst=True)

    assert "diagnostic" in caught.value.output
    assert isinstance(caught.value.__cause__, subprocess.CalledProcessError)

    run = Mock(return_value=subprocess.CompletedProcess(args, 0))
    monkeypatch.setattr(remote.subprocess, "run", run)
    assert ssh_runner.copy_files("local", "/remote", board_dst=True) is None
    run.assert_called_once_with(
        args, capture_output=True, text=True, timeout=None, check=True,
    )


def test_ssh_copy_timeout_preserves_partial_output(monkeypatch, ssh_runner):
    error = subprocess.TimeoutExpired(
        ["scp", "local", "user@host:/remote"], 2,
        output=b"partial progress", stderr=b"partial diagnostic",
    )
    monkeypatch.setattr(remote.subprocess, "run", Mock(side_effect=error))

    with pytest.raises(remote.RemoteCommandError) as caught:
        ssh_runner.copy_files(
            "local", "/remote", board_dst=True, timeout=2, check=False,
        )

    assert caught.value.__cause__ is error
    assert "2s" in caught.value.output
    assert "partial progress" in caught.value.output
    assert "partial diagnostic" in caught.value.output


@pytest.mark.parametrize(("verbose", "expected_timeout"), [(False, None), (True, 15)])
def test_ssh_copy_preserves_default_timeouts(monkeypatch, ssh_runner, verbose, expected_timeout):
    run = Mock(return_value=subprocess.CompletedProcess([], 0, "", ""))
    monkeypatch.setattr(remote.subprocess, "run", run)

    assert ssh_runner.copy_files("local", "/remote", board_dst=True, verbose=verbose) is None

    assert run.call_args.kwargs["timeout"] == expected_timeout
