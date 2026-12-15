# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import io
import json
import os
import platform
import pty
import re
import select
import signal
import subprocess
import sys
import tarfile
import termios
import time
import types
import zipfile
from pathlib import Path
from urllib.request import HTTPRedirectHandler

import pytest

from torq.lab import _boot_stats, _download_artifact, emulator

from .test_lab_cli_contract import _run_lab

pytestmark = pytest.mark.skipif(platform.system() not in ("Linux", "Darwin"), reason="QEMU host platform")


@pytest.mark.parametrize(
    ("remote", "expected"),
    [
        ("git@github.com:example/checkout.git", "example/checkout"),
        ("https://git.example.com/example/checkout.git", "synaptics-torq/torq-compiler"),
        (None, "synaptics-torq/torq-compiler"),
    ],
)
def test_download_repo_uses_module_checkout(tmp_path, monkeypatch, remote, expected):
    module_dir = tmp_path / "module" / "python" / "torq" / "lab"
    module_dir.mkdir(parents=True)
    cwd = tmp_path / "caller"
    cwd.mkdir()
    subprocess.run(["git", "init", "-q", cwd], check=True)
    subprocess.run(["git", "remote", "add", "origin", "https://github.com/example/caller.git"], cwd=cwd, check=True)
    if remote:
        checkout = tmp_path / "module"
        subprocess.run(["git", "init", "-q", checkout], check=True)
        subprocess.run(["git", "remote", "add", "origin", remote], cwd=checkout, check=True)
    monkeypatch.chdir(cwd)
    monkeypatch.setenv("GITHUB_REPOSITORY", "example/environment")
    monkeypatch.setattr(emulator, "__file__", str(module_dir / "emulator.py"))

    repos = []
    monkeypatch.setattr(emulator, "_install", lambda args, **_: repos.append(args.repo))
    assert emulator.main(["install"]) == 0
    assert emulator.main(["image", "pull", "astra-sl", "--repo", "example/override"]) == 0
    assert repos == [expected, "example/override"]


@pytest.mark.parametrize(
    ("system", "artifact", "archive_name", "use_env_token"),
    [
        ("Linux", "qemu", "qemu-ubuntu-test.tar.gz", True),
        ("Darwin", "qemu-macos", "qemu-macos-test.tar.gz", False),
    ],
)
def test_install_qemu_from_run(tmp_path, monkeypatch, system, artifact, archive_name, use_env_token):
    qemu = tmp_path / "qemu-system-aarch64"
    qemu.write_text("#!/bin/sh\n")
    qemu.chmod(0o755)
    monkeypatch.setattr(emulator.platform, "system", lambda: system)

    tar_bytes = io.BytesIO()
    with tarfile.open(fileobj=tar_bytes, mode="w:gz") as archive:
        archive.add(qemu, arcname=f"qemu/bin/{qemu.name}")
    zip_bytes = io.BytesIO()
    with zipfile.ZipFile(zip_bytes, "w") as archive:
        archive.writestr(archive_name, tar_bytes.getvalue())

    actions_url = "https://api.github.com/repos/example/checkout/actions"

    def fake_urlopen(request):
        if request.full_url == f"{actions_url}/runs/123/artifacts?name={artifact}":
            assert request.get_header("Authorization") == "token test-token"
            body = json.dumps({"artifacts": [{"name": artifact, "id": 456, "expired": False}]})
        else:
            assert request.full_url == f"{actions_url}/artifacts/456/zip"
            assert request.get_header("Accept") == "application/vnd.github+json"
            assert request.get_header("Authorization") == "Bearer test-token"
            redirect = HTTPRedirectHandler().redirect_request(
                request, None, 302, "Found", {}, "https://artifacts.example/zip",
            )
            assert not redirect.has_header("Authorization")
            return io.BytesIO(zip_bytes.getvalue())
        response = io.BytesIO(body.encode())
        response.status = 200
        return response

    def gh_auth(command, **kwargs):
        assert not use_env_token, "gh must not be invoked when GITHUB_TOKEN is set"
        assert command == ["gh", "auth", "token", "--hostname", "github.com"]
        return "test-token\n"

    if use_env_token:
        monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    else:
        monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(subprocess, "check_output", gh_auth)
    monkeypatch.setattr(_download_artifact, "urlopen", fake_urlopen)
    destination = tmp_path / "install"
    assert emulator.main([
        "install", "--run", "123", "--repo", "example/checkout", "--output-dir", str(destination),
    ]) == 0
    installed = destination / "bin" / qemu.name
    assert os.access(installed, os.X_OK)
    assert installed.read_text() == qemu.read_text()


def test_install_run_requires_a_token(monkeypatch, capsys):
    def missing_gh(*args, **kwargs):
        raise FileNotFoundError("gh")

    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    monkeypatch.setattr(subprocess, "check_output", missing_gh)
    assert emulator.main(["install", "--run", "123", "--repo", "example/checkout"]) == 1
    assert "Set GITHUB_TOKEN or authenticate with `gh auth login`" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("terminal", "content_length", "expected"),
    [(True, True, "2.0 MiB / 2.0 MiB (100%)"), (True, False, "2.0 MiB"), (False, True, None)],
)
def test_artifact_download_progress(tmp_path, monkeypatch, capsys, terminal, content_length, expected):
    data = b"x" * (2 * 1024 * 1024)
    response = io.BytesIO(data)
    response.headers = {"Content-Length": str(len(data))} if content_length else {}
    monkeypatch.setattr(_download_artifact, "urlopen", lambda request: response)
    monkeypatch.setattr(sys.stderr, "isatty", lambda: terminal)

    path = _download_artifact.save_artifact("https://example.com/artifact", None, tmp_path, "artifact.zip")
    assert path.read_bytes() == data
    captured = capsys.readouterr()
    assert captured.out == ""
    if expected is not None:
        assert captured.err.endswith(f"\rDownloading artifact.zip: {expected}\n")
    else:
        assert captured.err == ""


@pytest.mark.parametrize("source", ["--archive", "--release"])
def test_install_run_cannot_be_combined_with_other_sources(source, capsys):
    with pytest.raises(SystemExit) as exc:
        emulator.main(["install", "--run", "123", source, "other"])
    assert exc.value.code == 2
    assert "cannot be combined" in capsys.readouterr().err


def test_install_pull_start_stop(tmp_path, monkeypatch):
    qemu = tmp_path / "qemu-system-aarch64"
    qemu.write_text(
        "#!/usr/bin/env python3\n"
        "import os, signal, socket, sys\n"
        "from pathlib import Path\n"
        "if os.environ.get('TEST_LEGACY_LAUNCHER'):\n"
        "    signal.pause()\n"
        "    sys.exit(0)\n"
        "address = Path(os.environ['QEMU_SERIAL_SOCKET'])\n"
        "os.chdir(address.parent)\n"
        "with socket.socket(socket.AF_UNIX) as server, open(os.environ['QEMU_SERIAL_LOG'], 'ab') as log:\n"
        "    server.bind(address.name)\n"
        "    server.listen(1)\n"
        "    print(os.environ['ADB_PORT'], os.environ['SSH_PORT'], flush=True)\n"
        "    while True:\n"
        "        connection, _ = server.accept()\n"
        "        with connection, connection.makefile('rb') as guest:\n"
        "            for line in guest:\n"
        "                response = b'guest received: ' + line.rstrip(b'\\n') + b'\\r\\n'\n"
        "                log.write(response)\n"
        "                log.flush()\n"
        "                connection.sendall(response)\n"
    )
    qemu.chmod(0o755)
    runner = "macos" if platform.system() == "Darwin" else "ubuntu"
    qemu_archive = tmp_path / f"qemu-{runner}-test.tar.gz"
    with tarfile.open(qemu_archive, "w:gz") as archive:
        archive.add(qemu, arcname=f"qemu/bin/{qemu.name}")
    qemu_zip = tmp_path / "qemu.zip"
    with zipfile.ZipFile(qemu_zip, "w") as archive:
        archive.write(qemu_archive, arcname=f"nested/{qemu_archive.name}")

    image = tmp_path / "image"
    rootfs = image / "astra_sl_image/eMMCimg/rootfs.subimg"
    rootfs.parent.mkdir(parents=True)
    for path in (rootfs, image / "linux", image / "initramfs.cpio.gz"):
        path.write_text("test")
    launcher = image / "run.sh"
    launcher.write_text('#!/bin/sh\nexec "$QEMU_BUILD_DIR/qemu-system-aarch64"\n')
    launcher.chmod(0o755)
    image_archive = tmp_path / "astra-image.tar.gz"
    with tarfile.open(image_archive, "w:gz") as archive:
        archive.add(image, arcname=".")

    adb = tmp_path / "adb"
    adb.write_text(
        '#!/bin/sh\n'
        'if [ "$TEST_ADB_OFFLINE" = 1 ]; then exit 0; fi\n'
        'if [ "$3" = shell ]; then echo "$1 $2 $4" >> "$QEMU_LOG_DIR/adb-shell.txt"; fi\n'
        'if [ "$3" = get-state ]; then\n'
        '    while [ ! -s "$QEMU_LOG_DIR/0.log" ] || [ ! -s "$QEMU_LOG_DIR/1.log" ]; do sleep 0.05; done\n'
        '    echo device\n'
        'fi\n'
        'exit 0\n'
    )
    adb.chmod(0o755)
    output = tmp_path / "github-output"
    log_dir = tmp_path / ("deep-" * 20) / "logs"
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    monkeypatch.setenv("PATH", f"{tmp_path}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("QEMU_LOG_DIR", str(log_dir))
    monkeypatch.delenv("QEMU_BUILD_DIR", raising=False)

    def run(*args):
        return _run_lab(["emulator", *map(str, args)])

    result = run("install", "--archive", qemu_zip)
    assert result.returncode == 0, result.stderr
    result = run("image", "pull", "astra-sl", "--archive", image_archive)
    assert result.returncode == 0, result.stderr
    start = (
        "start", "--num-instances", "2",
        "--adb-port-base", "6000", "--ssh-port-base", "3000",
        "--log-dir", log_dir, "--timeout", "3",
    )
    try:
        result = run(*start)
        assert result.returncode == 0, result.stderr
        assert result.stdout == "adb_devices=127.0.0.1:6000 127.0.0.1:6001\n"
        # each guest records the version of what emulates it, for the test result cache
        written = [line for line in (log_dir / "adb-shell.txt").read_text().splitlines()
                   if "/run/torq-emulator-version" in line]
        assert [line.split()[1] for line in written] == ["127.0.0.1:6000", "127.0.0.1:6001"]
        assert all(re.fullmatch(r"-s \S+ echo [0-9a-f]{64} > /run/torq-emulator-version", line)
                   for line in written)
        assert len({line.split()[3] for line in written}) == 1
        assert "Emulated board ready" in result.stderr
        assert not output.exists()
        assert (log_dir / "0.log").read_text() == "6000 3000\n"
        assert (log_dir / "1.log").read_text() == "6001 3001\n"
        result = run("status", "--log-dir", log_dir)
        assert result.returncode == 0, result.stderr
        rows = [line.split() for line in result.stdout.splitlines()[1:]]
        assert len(rows) == 2
        for index, row in enumerate(rows):
            assert row[:2] == [str(index), "running"]
            assert int(row[2]) > 1
            assert row[3:] == [f"127.0.0.1:{6000 + index}", f"127.0.0.1:{3000 + index}"]
        result = run("logs", "1", "--log-dir", log_dir)
        assert result.returncode == 0, result.stderr
        assert result.stdout == "6001 3001\n"

        result = run("serial", "1", "--log-dir", log_dir)
        assert result.returncode == 1
        assert "requires an interactive terminal" in result.stderr
        _check_serial_console(log_dir)
        assert "guest received: hello" in (log_dir / "1.log").read_text()
        assert "guest received: hello" not in (log_dir / "0.log").read_text()

        result = run(*start)
        assert result.returncode == 1
        assert "already running" in result.stderr

        # Older records still identify running processes, but have no port data.
        record = log_dir / "0.emulator-pid"
        record.write_text(json.dumps(json.loads(record.read_text())[:2]))
        result = run("status", "--log-dir", log_dir)
        assert result.returncode == 0, result.stderr
        assert result.stdout.splitlines()[1].split() == ["0", "running", rows[0][2], "unknown", "unknown"]
    finally:
        result = run("stop", "--log-dir", log_dir)
        assert result.returncode == 0, result.stderr

    assert not list(log_dir.glob("*.emulator-pid"))
    assert not list((log_dir / ".serial").glob("*.sock"))
    result = run("status", "--log-dir", log_dir)
    assert result.returncode == 0, result.stderr
    assert [line.split() for line in result.stdout.splitlines()[1:]] == [
        ["0", "stopped", "-", "-", "-"], ["1", "stopped", "-", "-", "-"],
    ]
    result = run("logs", "--log-dir", log_dir)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "6000 3000\n"
    assert run("stop", "--log-dir", log_dir).returncode == 0

    monkeypatch.setenv("TEST_ADB_OFFLINE", "1")
    monkeypatch.setenv("TEST_LEGACY_LAUNCHER", "1")
    try:
        result = run(*start[:-1], "1", "--image", "astra-sl")
        assert result.returncode == 1
        assert "Timed out waiting for ADB" in result.stderr
        assert result.stdout == ""
        assert not output.exists()
        result = run("serial", "--log-dir", log_dir)
        assert result.returncode == 1
        assert "use an image with a serial-capable run.sh and restart" in result.stderr
    finally:
        result = run("stop", "--log-dir", log_dir)
        assert result.returncode == 0, result.stderr
    assert not list(log_dir.glob("*.emulator-pid"))


def test_astra_launcher_configures_native_serial(tmp_path, monkeypatch):
    source = Path(__file__).resolve().parents[2] / "third_party/qemu/tests/astra_sl_linux/run.sh"
    if not source.is_file():
        pytest.skip("QEMU launcher submodule is not checked out")
    launcher = tmp_path / "run.sh"
    launcher.write_bytes(source.read_bytes())
    rootfs = tmp_path / "astra_sl_image/eMMCimg/rootfs.subimg"
    rootfs.parent.mkdir(parents=True)
    for path in (rootfs, tmp_path / "linux", tmp_path / "initramfs.cpio.gz"):
        path.write_text("test")
    fake_qemu = tmp_path / "qemu-system-aarch64"
    fake_qemu.write_text("#!/bin/sh\nprintf '%s\\n' \"$PWD\" \"$@\"\n")
    fake_qemu.chmod(0o755)
    monkeypatch.setenv("QEMU_BUILD_DIR", str(tmp_path))
    monkeypatch.delenv("QEMU_SERIAL_SOCKET", raising=False)
    monkeypatch.delenv("QEMU_SERIAL_LOG", raising=False)
    monkeypatch.delenv("TORQ_CACHE_EMULATION", raising=False)

    def run():
        return subprocess.check_output(["bash", launcher], text=True).splitlines()[1:]

    assert run()[-1] == "-nographic"
    log_dir = tmp_path / "logs,comma"
    log_dir.mkdir()
    monkeypatch.setenv("QEMU_SERIAL_SOCKET", str(log_dir / "0.sock"))
    monkeypatch.setenv("QEMU_SERIAL_LOG", str(log_dir / "0.log"))
    monkeypatch.setenv("TORQ_BACKEND", "aws-fpga")
    monkeypatch.setenv("TORQ_TIME_SCALE", "0.125")
    args = run()
    assert "torq.backend=aws-fpga" in args
    assert "torq.time-scale=0.125" in args
    assert "-nographic" not in args
    assert args[args.index("-serial") + 1] == "chardev:guestserial"
    assert args[args.index("-chardev") + 1] == (
        "socket,id=guestserial,path=0.sock,server=on,wait=off,"
        f"logfile={str(log_dir / '0.log').replace(',', ',,')},logappend=on"
    )
    assert "torq.cache-emulation=on" not in args
    monkeypatch.setenv("TORQ_CACHE_EMULATION", "1")
    args = run()
    assert args[args.index("torq.cache-emulation=on") - 1] == "-global"
    assert args[args.index("-accel") + 1] == "tcg"


def _check_serial_console(log_dir):
    argv = [sys.executable, "-m", "torq.lab", "emulator", "serial", "1", "--log-dir", str(log_dir)]
    # Attach a second time to verify that detaching leaves the guest running.
    for data in (b"hello", b"again"):
        master, slave = pty.openpty()
        try:
            original_terminal = termios.tcgetattr(slave)
            with subprocess.Popen(argv, stdin=slave, stdout=slave, stderr=slave) as process:
                try:
                    def expect(text):
                        output = b""
                        while text not in output:
                            assert select.select([master], [], [], 5)[0], output
                            output += os.read(master, 4096)

                    expect(b"Ctrl+] to detach.")
                    if data == b"hello":
                        busy = subprocess.run(argv, stdin=slave, capture_output=True, timeout=5)
                        assert busy.returncode == 1
                        assert b"A serial console is already attached to emulator 1" in busy.stderr
                    os.write(master, data + b"\n")
                    expect(b"guest received: " + data + b"\r\n")
                    os.write(master, b"\x1d")
                    assert process.wait(timeout=5) == 0
                    assert termios.tcgetattr(slave) == original_terminal
                finally:
                    if process.poll() is None:
                        process.kill()
        finally:
            os.close(slave)
            os.close(master)


def test_wait_for_guest_reports_attempts_without_adb_errors(tmp_path, monkeypatch, capsys):
    log = tmp_path / "0.log"
    log.write_text("")
    connect_attempts = 0

    def adb(*args, **kwargs):
        nonlocal connect_attempts
        if args[0] == "connect":
            connect_attempts += 1
            message = "failed to connect" if connect_attempts == 1 else "connected"
            return subprocess.CompletedProcess(args, 0, message)
        if args[-1] == "get-state":
            state = "offline" if connect_attempts == 1 else "device"
            return subprocess.CompletedProcess(args, 0, state)
        return subprocess.CompletedProcess(args, 0, "")

    monkeypatch.setattr(emulator, "_adb", adb)
    monkeypatch.setattr(emulator.time, "sleep", lambda _: None)
    process = type("Process", (), {"poll": lambda self: None})()

    emulator._wait_for_guest(process, "127.0.0.1:5555", log, emulator.time.monotonic() + 30)

    captured = capsys.readouterr()
    assert "Trying to connect to 127.0.0.1:5555 (attempt 1)..." in captured.err
    assert "Trying to connect to 127.0.0.1:5555 (attempt 2)..." in captured.err
    assert "failed to connect" not in captured.err
    assert "Emulated board ready" in captured.err


@pytest.mark.parametrize("freezes", [1, emulator._BOOT_RETRIES + 1])
def test_frozen_boot_starts_the_board_again(tmp_path, monkeypatch, capsys, freezes):
    image = tmp_path / "image"
    image.mkdir()
    launcher = image / "run.sh"
    # the first `freezes` boots freeze like systemd in CI, the next one reaches a service
    launcher.write_text(
        "#!/bin/sh\n"
        'echo boot >> "$TEST_BOOTS"\n'
        'if [ "$(wc -l < "$TEST_BOOTS")" -le "$TEST_FREEZES" ]; then\n'
        '    echo "[  301.433907] systemd[1]: Freezing execution."\n'
        "else\n"
        '    echo "[   12.500000] systemd[1]: Started Hostname Service."\n'
        "fi\n"
        "exec sleep 60\n"
    )
    launcher.chmod(0o755)
    boots = tmp_path / "boots.txt"
    env = {**os.environ, "ADB_PORT": "5555", "SSH_PORT": "2222",
           "TEST_BOOTS": str(boots), "TEST_FREEZES": str(freezes)}
    guest = emulator._Guest(0, image, env, tmp_path / "0.log", tmp_path / "0.emulator-pid", tmp_path / "0.sock")

    def adb(*args, **kwargs):
        if args[-1] == "cat /proc/uptime":
            return subprocess.CompletedProcess(args, 0, "31.25 120.50\n")
        state = "device" if "Started" in guest.log.read_text() else "offline"
        return subprocess.CompletedProcess(args, 0, state)

    monkeypatch.setattr(emulator, "_adb", adb)
    monkeypatch.setattr(emulator.time, "sleep", lambda _, sleep=time.sleep: sleep(0.02))
    notes = []
    stats = types.SimpleNamespace(note=notes.append)
    guest.launch()
    try:
        if freezes <= emulator._BOOT_RETRIES:
            emulator._wait_for_boot(guest, time.monotonic() + 30, stats)
        else:
            with pytest.raises(RuntimeError, match=f"froze {freezes} times"):
                emulator._wait_for_boot(guest, time.monotonic() + 30, stats)
    finally:
        guest.process.kill()
        guest.process.wait()

    started = min(freezes + 1, emulator._BOOT_RETRIES + 1)
    assert boots.read_text().count("boot") == started
    kept = sorted(tmp_path.glob("0.frozen-*.log"))
    assert [path.name for path in kept] == [f"0.frozen-{retry}.log" for retry in range(1, started)]
    assert all("Freezing execution" in path.read_text() for path in kept)
    err = capsys.readouterr().err
    assert "systemd froze during the boot of 127.0.0.1:5555" in err
    restart = f"Starting 127.0.0.1:5555 again, the log of its frozen boot is {kept[0]}"
    assert restart in err and notes[0] == restart
    assert json.loads(guest.record.read_text())[0] == guest.process.pid
    if freezes <= emulator._BOOT_RETRIES:
        assert "Started Hostname Service" in guest.log.read_text()
        assert re.fullmatch(r"127\.0\.0\.1:5555 booted in [0-9]+ s, guest uptime 31 s", notes[-1])
        assert notes[-1] in err
    else:
        assert len(notes) == emulator._BOOT_RETRIES


def test_boot_stats(tmp_path):
    log = tmp_path / "0.log"
    log.write_text("[    0.648081] EXT4-fs (vda): mounted\n[  192.977950] systemd[1]: Started\nWelcome\n")
    disk = tmp_path / "rootfs.subimg"
    disk.write_bytes(bytes(4 << 20))
    disk.read_bytes()
    # a file just written and read is in the page cache
    assert _boot_stats.cached(disk) == "4 of 4 MiB"
    stats = tmp_path / "boot-stats.log"
    with subprocess.Popen(["sleep", "30"]) as process:
        try:
            board = types.SimpleNamespace(index=0, process=process, log=log)
            # a long interval: the test takes the only sample
            sampler = _boot_stats.Sampler(stats, [board], disk, interval=3600)
            sampler.start()
            sampler.sample()
            sampler.note("127.0.0.1:5555 booted in 23 s, guest uptime 31 s")
            sampler.stop()
        finally:
            process.kill()

    lines = stats.read_text().splitlines()
    assert lines[0].startswith("# runner ")
    assert lines[1] == "# rootfs.subimg in the page cache at the start: 4 of 4 MiB"
    assert lines[2].split("\t") == list(_boot_stats.COLUMNS)
    row = dict(zip(_boot_stats.COLUMNS, lines[3].split("\t")))
    assert (row["board"], row["pid"], row["guest_s"]) == ("0", str(process.pid), "192.98")
    if Path("/proc/self/io").exists():
        assert float(row["qemu_cpu_s"]) >= 0 and float(row["qemu_rchar_mib"]) >= 0
    assert re.fullmatch(r"# at [0-9.]+ s: 127\.0\.0\.1:5555 booted in 23 s, guest uptime 31 s", lines[4])
    assert re.fullmatch(r"# at [0-9.]+ s: rootfs\.subimg in the page cache at the end: 4 of 4 MiB", lines[5])
    assert len(lines) == 6


def test_status_and_logs_without_instances(tmp_path):
    log_dir = tmp_path / "does-not-exist"
    result = _run_lab(["emulator", "status", "--log-dir", str(log_dir)])
    assert result.returncode == 0
    assert "No emulator instances found" in result.stdout
    assert not log_dir.exists()
    result = _run_lab(["emulator", "logs", "2", "--log-dir", str(log_dir)])
    assert result.returncode == 1
    assert "No log found for emulator 2" in result.stderr
    result = _run_lab(["emulator", "serial", "--log-dir", str(log_dir)])
    assert result.returncode == 1
    assert "Emulator 0 is not running" in result.stderr
    assert not log_dir.exists()


def test_logs_follow(tmp_path):
    log = tmp_path / "1.log"
    log.write_text("".join(f"line {index}\n" for index in range(12)))
    args = [sys.executable, "-m", "torq.lab", "emulator", "logs", "1", "-f", "--log-dir", str(tmp_path)]
    with subprocess.Popen(args, stdout=subprocess.PIPE, stderr=subprocess.PIPE) as proc:
        try:
            assert select.select([proc.stdout], [], [], 10)[0], "no initial tail output"
            assert proc.stdout.readline() == b"line 2\n"
            for index in range(3, 12):
                assert proc.stdout.readline() == f"line {index}\n".encode()
            with log.open("a") as stream:
                stream.write("new output\n")
            assert select.select([proc.stdout], [], [], 10)[0], "appended line was not followed"
            assert proc.stdout.readline() == b"new output\n"
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                raise
        assert proc.returncode == 130


def test_emulator_version(tmp_path, monkeypatch):
    qemu_bin = tmp_path / "qemu/bin"
    qemu_bin.mkdir(parents=True)
    (qemu_bin / "qemu-system-aarch64").write_text("qemu")
    image = tmp_path / "image"
    image.mkdir()
    (image / "linux").write_text("kernel")
    monkeypatch.delenv("TORQ_TIME_SCALE", raising=False)
    monkeypatch.delenv("TORQ_CACHE_EMULATION", raising=False)
    version = emulator._emulator_version(qemu_bin, image)
    assert version == emulator._emulator_version(qemu_bin, image)
    monkeypatch.setenv("TORQ_TIME_SCALE", "0.125")
    assert emulator._emulator_version(qemu_bin, image) != version
    monkeypatch.delenv("TORQ_TIME_SCALE")
    assert emulator._emulator_version(qemu_bin, image, {"TORQ_CACHE_EMULATION": "1"}) != version
    (image / "linux").write_text("other kernel")
    assert emulator._emulator_version(qemu_bin, image) != version

    # a directory that records the hash of its archive counts by it, not by its files
    versions = {emulator._emulator_version(qemu_bin, image)}
    for directory, changed in ((image, image / "linux"),
                               (qemu_bin.parent, qemu_bin / "qemu-system-aarch64")):
        (directory / emulator.ARCHIVE_HASH_FILE).write_text("a" * 64 + "\n")
        version = emulator._emulator_version(qemu_bin, image)
        changed.write_text("changed")
        assert emulator._emulator_version(qemu_bin, image) == version
        (directory / emulator.ARCHIVE_HASH_FILE).write_text("b" * 64 + "\n")
        versions |= {version, emulator._emulator_version(qemu_bin, image)}
    assert len(versions) == 5


@pytest.mark.parametrize("fast_sleep", [False, True])
def test_start_reads_the_disk_image_only_with_fast_sleep(tmp_path, monkeypatch, fast_sleep):
    """The disk image is read into the page cache before the boot only with --fast-sleep, and the
    emulator files are hashed while the boards boot, with the icount setting of the boards."""
    image = tmp_path / "image"
    rootfs = image / "astra_sl_image/eMMCimg/rootfs.subimg"
    rootfs.parent.mkdir(parents=True)
    for path in (rootfs, image / "linux", image / "initramfs.cpio.gz", image / "run.sh"):
        path.write_text("test")
    (image / "run.sh").chmod(0o755)
    qemu_bin = tmp_path / "qemu/bin"
    qemu_bin.mkdir(parents=True)
    (qemu_bin / "qemu-system-aarch64").write_text("qemu")
    (qemu_bin / "qemu-system-aarch64").chmod(0o755)
    log_dir = tmp_path / "logs"
    log_dir.mkdir()

    calls = []

    class Guest:
        def __init__(self, index, image, env, log, record, address):
            self.env, self.record, self.address = env, record, address
            self.device, self.process = f"127.0.0.1:{env['ADB_PORT']}", None

        def launch(self):
            calls.append(("launch", self.env["QEMU_ICOUNT"]))
            self.record.write_text("[]")
            self.process = types.SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(emulator, "_Guest", Guest)
    monkeypatch.setattr(emulator._boot_stats, "Sampler", lambda *args: types.SimpleNamespace(
        start=lambda: None, stop=lambda: None, note=lambda text: None))
    monkeypatch.setattr(emulator, "_read_file", lambda path: calls.append(("read", path.name)))
    monkeypatch.setattr(emulator, "_emulator_version",
                        lambda qemu_bin, image, environ: calls.append(("hash", environ["QEMU_ICOUNT"])) or "0" * 64)
    monkeypatch.setattr(emulator, "_wait_for_boot", lambda *args: None)
    monkeypatch.setattr(emulator, "_adb", lambda *args, **kwargs: subprocess.CompletedProcess(args, 0, ""))
    args = types.SimpleNamespace(image=str(image), qemu_bin_dir=qemu_bin, cache_emulation=False,
                                 num_instances=2, adb_port_base=6000, ssh_port_base=3000,
                                 fast_sleep=fast_sleep, timeout=5)
    emulator._start(args, log_dir)

    icount = "shift=0,sleep=off" if fast_sleep else "shift=0,sleep=on"
    read = [("read", "rootfs.subimg")] if fast_sleep else []
    assert calls == read + [("launch", icount), ("launch", icount), ("hash", icount)]


def test_start_cache_emulation_needs_a_capable_image(tmp_path):
    image = tmp_path / "image"
    rootfs = image / "astra_sl_image/eMMCimg/rootfs.subimg"
    rootfs.parent.mkdir(parents=True)
    for path in (rootfs, image / "linux", image / "initramfs.cpio.gz"):
        path.write_text("test")
    launcher = image / "run.sh"
    launcher.write_text('#!/bin/sh\nexec "$QEMU_BUILD_DIR/qemu-system-aarch64"\n')
    launcher.chmod(0o755)
    result = _run_lab(["emulator", "start", "--image", str(image), "--cache-emulation",
                       "--log-dir", str(tmp_path / "logs")])
    assert result.returncode == 1
    assert "doesn't support --cache-emulation" in result.stderr


def test_start_without_cached_image(tmp_path, monkeypatch):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))
    result = _run_lab(["emulator", "start", "--log-dir", str(tmp_path / "logs")])
    assert result.returncode == 1
    assert "No cached astra-sl image" in result.stderr
    assert "torq-lab emulator image pull astra-sl" in result.stderr


def test_start_requires_positive_instance_count():
    result = _run_lab(["emulator", "start", "--num-instances", "0"])
    assert result.returncode == 2
    assert "expected a positive integer" in result.stderr
