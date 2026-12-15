# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Install and run the Astra SL QEMU emulator."""

import argparse
import dataclasses
import fcntl
import hashlib
import json
import os
import platform
import re
import signal
import stat
import subprocess
import sys
import tarfile
import tempfile
import time
import zipfile
from collections import deque
from pathlib import Path

from torq.lab import _boot_stats, _download_artifact, _emulator_serial


_IMAGE = "astra-sl"
_QEMU = "qemu-system-aarch64"
_DEFAULT_REPO = _download_artifact.DEFAULT_REPO
_REPO_PATTERN = _download_artifact.REPO_PATTERN
_ROOTFS = "astra_sl_image/eMMCimg/rootfs.subimg"
_IMAGE_FILES = ("run.sh", "linux", "initramfs.cpio.gz", _ROOTFS)
# the guest file that records what emulates the board (see _emulator_version)
EMULATOR_VERSION_FILE = "/run/torq-emulator-version"
# the SHA-256 of the archive that the QEMU files (next to their bin directory) or the image files
# were extracted from, which stands for them in the emulator version: the CI test images write it
# (the hash Forge records for the archive), so that start doesn't hash the 5 GB disk image. Delete
# it when changing the files.
ARCHIVE_HASH_FILE = "archive.sha256"
# the settings of the image's run.sh that change what the board computes or measures
_RUN_SETTINGS = ("TORQ_BACKEND", "TORQ_TIME_SCALE", "QEMU_ICOUNT", "QEMU_RAM_SIZE", "TORQ_CACHE_EMULATION")
# systemd's last message when it gives up booting, e.g. when its generators take more than 90 s of
# guest time: with --fast-sleep, guest time runs ahead while the guest waits for its disk
_FROZEN_BOOT = "Freezing execution"
# how many times a board whose boot froze is started again
_BOOT_RETRIES = 2


def _cache_dir():
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "torq" / "emulator"


def _qemu_dir():
    return _cache_dir() / "qemu" / f"{platform.machine()}-{platform.system()}"


def _image_dir():
    return _cache_dir() / "images" / _IMAGE


def _strip_top_level(member, destination):
    # Apply the safety filter to the original path as well as the stripped path.
    member = tarfile.data_filter(member, destination)
    if member is None:
        return None
    name = member.name.removeprefix("./").partition("/")[2]
    if not name:
        return None
    if member.islnk():
        member = member.replace(linkname=member.linkname.removeprefix("./").partition("/")[2])
    return tarfile.data_filter(member.replace(name=name), destination)


def _check_image(directory):
    for name in _IMAGE_FILES:
        path = directory / name
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Required image file is missing or empty: {path}")
    if not os.access(directory / "run.sh", os.X_OK):
        raise RuntimeError(f"Image launcher is not executable: {directory / 'run.sh'}")


def _check_qemu(bin_dir):
    binary = bin_dir / _QEMU
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError(f"QEMU executable is missing or not executable: {binary}. Did you run torq-lab emulator install?")


def _remove_quarantine(directory):
    for path in directory.rglob("*"):
        if not path.is_file() or path.is_symlink():
            continue
        if subprocess.run(
            ["xattr", "-p", "com.apple.quarantine", path],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode == 0:
            path.chmod(path.stat().st_mode | stat.S_IWUSR)
            subprocess.run(["xattr", "-d", "com.apple.quarantine", path], check=True)


def _install(args, *, qemu):
    system = platform.system()
    if qemu:
        runner = {"Linux": "ubuntu", "Darwin": "macos"}.get(system)
        if runner is None:
            raise RuntimeError(f"No prebuilt QEMU for {system}")
        pattern = f"qemu-{runner}-*.tar.gz"
        artifact = "qemu-macos" if system == "Darwin" else "qemu"
    else:
        pattern = f"astra-sl-image-{args.build_id or '*'}.tar.gz"
        artifact = "astra-sl-image"
    destination = args.output_dir or (_qemu_dir() if qemu else _image_dir())
    destination = destination.expanduser().resolve()

    with tempfile.TemporaryDirectory() as temp_dir:
        staging = Path(temp_dir)
        if args.archive is not None:
            archive = _download_artifact.archive_from_bundle(args.archive.expanduser(), staging, pattern)
        elif args.run:
            bundle = _download_artifact.download_run_artifact(args.repo, args.run, artifact, staging)
            archive = _download_artifact.archive_from_bundle(bundle, staging, pattern)
        else:
            print(f"Downloading {pattern} from {args.repo} ({args.release})...")
            token = _download_artifact.get_token(args.repo)
            name, url = _download_artifact.get_artifact_url(
                args.repo, token, args.release, pattern, glob=True,
            )
            _download_artifact.save_artifact(url, token, staging, name)
            archive = staging / name

        destination.mkdir(parents=True, exist_ok=True)
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(destination, filter=_strip_top_level if qemu else "data")
        if qemu:
            _check_qemu(destination / "bin")
        else:
            if system == "Darwin":
                _remove_quarantine(destination)
    print(f"{'QEMU' if qemu else 'Astra SL image'} installed at {destination}")


def _process_started_at(pid):
    result = subprocess.run(
        ["ps", "-p", str(pid), "-o", "stat=", "-o", "lstart="],
        capture_output=True, text=True, env={**os.environ, "LC_ALL": "C"},
    )
    if result.returncode == 1 and not result.stderr:
        return None
    result.check_returncode()
    state, _, started_at = result.stdout.strip().partition(" ")
    return started_at.strip() if state and not state.startswith("Z") else None


def _read_process_record(record):
    try:
        pid, started_at, *ports = json.loads(record.read_text())
        if type(pid) is not int or pid <= 1 or not isinstance(started_at, str) or not started_at:
            raise ValueError
        if not ports:  # Records written before status was introduced.
            ports = [None, None]
        elif len(ports) != 2 or any(type(port) is not int or not 1 <= port <= 65535 for port in ports):
            raise ValueError
    except (ValueError, TypeError) as exc:
        raise RuntimeError(f"Invalid emulator process record: {record}") from exc
    return pid, started_at, ports[0], ports[1]


def _process_is_running(pid, started_at):
    try:
        return os.getsid(pid) == pid and _process_started_at(pid) == started_at
    except ProcessLookupError:
        return False


def _managed_process(record):
    pid, started_at, _, _ = _read_process_record(record)
    if _process_is_running(pid, started_at):
        return pid
    record.unlink()
    return None


def _adb(*args, timeout, capture=False):
    try:
        return subprocess.run(
            ["adb", *args], timeout=timeout, text=True,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE if capture else subprocess.DEVNULL,
            stderr=subprocess.STDOUT,
        )
    except subprocess.TimeoutExpired:
        return subprocess.CompletedProcess(args, 1, "timed out" if capture else None)


def _files_hash(files):
    """The SHA-256 of the names and contents of those of files that exist."""
    digest = hashlib.sha256()
    for path in files:
        if not path.is_file():
            continue
        digest.update(path.name.encode() + b"\0")
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1 << 20), b""):
                digest.update(block)
    return digest.hexdigest()


def _part_version(directory, files):
    """
    The version of the emulator files of directory: the hash of the archive they were extracted
    from, when directory records it in ARCHIVE_HASH_FILE, else the hash of the files.
    """
    recorded = directory / ARCHIVE_HASH_FILE
    if recorded.is_file():
        return "archive " + recorded.read_text().strip()
    return "files " + _files_hash(files)


def _emulator_version(qemu_bin, image, environ=os.environ):
    """
    A hash of what emulates the boards: the QEMU executables and the libraries next to them, the
    image files (or the hashes of their archives, see ARCHIVE_HASH_FILE) and the run.sh settings.
    Test results computed on a board can be shared between sessions whose boards have the same
    version (and the same runner and driver on them).
    """
    qemu_files = [qemu_bin / _QEMU, qemu_bin / "torq-device-model-server"]
    lib = qemu_bin.parent / "lib"
    if lib.is_dir():
        qemu_files += sorted(path for path in lib.rglob("*") if path.is_file())
    image_files = [image / name for name in (*_IMAGE_FILES, "kernel_cmdline.txt")]
    digest = hashlib.sha256()
    for part in (_part_version(qemu_bin.parent, qemu_files), _part_version(image, image_files)):
        digest.update(part.encode() + b"\0")
    for name in _RUN_SETTINGS:
        digest.update(f"{name}={environ.get(name, '')}\0".encode())
    return digest.hexdigest()


def _read_file(path):
    """Reads a file, which puts it in the host page cache."""
    with path.open("rb") as stream:
        while stream.read(1 << 20):
            pass


class _FrozenBoot(RuntimeError):
    pass


@dataclasses.dataclass
class _Guest:
    """An emulated board: what starts it (the image's run.sh with env) and its QEMU process."""

    index: int
    image: Path
    env: dict
    log: Path
    record: Path
    address: Path
    process: subprocess.Popen = None
    started: float = 0.0

    @property
    def device(self):
        return f"127.0.0.1:{self.env['ADB_PORT']}"

    def launch(self):
        """Starts the board with an empty serial log, and records its process for stop and status."""
        self.address.unlink(missing_ok=True)
        # QEMU opens the same log separately for the serial chardev.
        self.log.write_bytes(b"")
        self.started = time.monotonic()
        with self.log.open("ab") as stream:
            self.process = subprocess.Popen(
                [self.image / "run.sh"], env=self.env, stdin=subprocess.DEVNULL,
                stdout=stream, stderr=subprocess.STDOUT, start_new_session=True,
            )
        started_at = _process_started_at(self.process.pid)
        if started_at is not None:
            # Status can read records during startup, without taking the lifecycle lock.
            pending = self.record.with_name(f".{self.record.name}.tmp")
            ports = int(self.env["ADB_PORT"]), int(self.env["SSH_PORT"])
            try:
                pending.write_text(json.dumps((self.process.pid, started_at, *ports)))
                pending.replace(self.record)
            finally:
                pending.unlink(missing_ok=True)

    def relaunch(self, frozen_log):
        """Stops QEMU, keeps its serial log as frozen_log and starts the board again."""
        self.process.terminate()
        try:
            self.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self.process.kill()
            self.process.wait()
        # without a record, a new QEMU that couldn't be recorded is stopped with the others
        self.record.unlink(missing_ok=True)
        self.log.replace(frozen_log)
        self.launch()


def _print_log_tail(log):
    with log.open(errors="replace") as stream:
        sys.stderr.writelines(deque(stream, maxlen=100))


def _guest_uptime(device):
    """The guest's uptime in seconds (its /proc/uptime), or None."""
    result = _adb("-s", device, "shell", "cat /proc/uptime", timeout=10, capture=True)
    try:
        return float(result.stdout.split()[0]) if result.returncode == 0 else None
    except (ValueError, IndexError):
        return None


def _wait_for_boot(guest, deadline, stats):
    """
    Waits for a board to be ready. A board whose boot froze is started again, at most
    _BOOT_RETRIES times; the serial log of each frozen boot is kept as <index>.frozen-<retry>.log.
    Restarts and boot times also go to stats (a _boot_stats.Sampler).
    """
    for retry in range(_BOOT_RETRIES + 1):
        if retry:
            frozen_log = guest.log.with_name(f"{guest.index}.frozen-{retry}.log")
            message = f"Starting {guest.device} again, the log of its frozen boot is {frozen_log}"
            print(message, file=sys.stderr, flush=True)
            stats.note(message)
            guest.relaunch(frozen_log)
        try:
            _wait_for_guest(guest.process, guest.device, guest.log, deadline)
            break
        except _FrozenBoot as error:
            print(error, file=sys.stderr, flush=True)
    else:
        _print_log_tail(guest.log)
        raise RuntimeError(f"The boot of {guest.device} froze {_BOOT_RETRIES + 1} times (see {guest.log})")
    uptime = _guest_uptime(guest.device)
    message = (f"{guest.device} booted in {time.monotonic() - guest.started:.0f} s, guest uptime "
               f"{'unknown' if uptime is None else f'{uptime:.0f} s'}")
    print(message, file=sys.stderr, flush=True)
    stats.note(message)


def _wait_for_guest(process, device, log, deadline):
    print(f"Waiting for QEMU emulator for {device} to be ready...", file=sys.stderr, flush=True)
    attempt = 0
    while time.monotonic() < deadline:
        if process.poll() is not None:
            reason = "QEMU exited before the board was ready"
            break
        with log.open(errors="replace") as stream:
            lines = stream.readlines()
        if any(_FROZEN_BOOT in line for line in lines):
            raise _FrozenBoot(f"systemd froze during the boot of {device}")
        net_failed = any("can't insert" in line and "virtio_net.ko" in line for line in lines)
        if net_failed:
            reason = "virtio_net failed to load; ADB is unreachable"
            break

        def adb(*args, timeout):
            return _adb(*args, timeout=max(0.01, min(timeout, deadline - time.monotonic())), capture=True)

        attempt += 1
        print(f"Trying to connect to {device} (attempt {attempt})...", file=sys.stderr, flush=True)
        adb("connect", device, timeout=15)
        # short waits: the boards boot in parallel, and each second a ready board waits for its
        # next attempt delays the tests (attempts were 20 s apart, with a 10 s wait and 10 s timeout)
        state = adb("-s", device, "get-state", timeout=5)
        if state.returncode == 0 and state.stdout.strip() == "device":
            if adb("-s", device, "shell", "true", timeout=30).returncode == 0:
                print(f"Emulated board ready at {device}; QEMU and guest serial logs: {log}", file=sys.stderr, flush=True)
                return
        adb("disconnect", device, timeout=10)
        time.sleep(max(0, min(1, deadline - time.monotonic())))
    else:
        reason = "Timed out waiting for ADB"

    _print_log_tail(log)
    raise RuntimeError(f"{reason} for {device} (see {log})")


def _start(args, log_dir):
    image = (_image_dir() if args.image == _IMAGE else Path(args.image)).expanduser().resolve()
    qemu_bin = args.qemu_bin_dir.expanduser().resolve()
    if args.image == _IMAGE and not image.exists():
        raise RuntimeError(f"No cached {_IMAGE} image at {image}; run `torq-lab emulator image pull {_IMAGE}` first")
    _check_image(image)
    # the run.sh settings of every board, which the emulator version includes
    settings = {"QEMU_ICOUNT": "shift=0,sleep=off" if args.fast_sleep else "shift=0,sleep=on"}
    if args.cache_emulation:
        # an older run.sh would silently ignore the setting
        if "TORQ_CACHE_EMULATION" not in (image / "run.sh").read_text(errors="replace"):
            raise RuntimeError(f"The run.sh of {image} doesn't support --cache-emulation; "
                               f"pull a newer image with `torq-lab emulator image pull {_IMAGE}`")
        settings["TORQ_CACHE_EMULATION"] = "1"
    _check_qemu(qemu_bin)
    adb_ports = range(args.adb_port_base, args.adb_port_base + args.num_instances)
    ssh_ports = range(args.ssh_port_base, args.ssh_port_base + args.num_instances)
    if max(adb_ports[-1], ssh_ports[-1]) > 65535:
        raise RuntimeError("ADB and SSH port ranges must fit in 1-65535")
    if max(adb_ports[0], ssh_ports[0]) <= min(adb_ports[-1], ssh_ports[-1]):
        raise RuntimeError("ADB and SSH port ranges must not overlap")
    for record in sorted(log_dir.glob("*.emulator-pid")):
        if _managed_process(record) is not None:
            raise RuntimeError(f"Emulators are already running in {log_dir}; stop them first")
    if _adb("start-server", timeout=30).returncode:
        raise RuntimeError("ADB server failed to start")

    guests = []
    stats = _boot_stats.Sampler(log_dir / "boot-stats.log", guests, image / _ROOTFS)
    stats.start()
    try:
        if args.fast_sleep:
            # with --fast-sleep, disk reads during the boot make guest time race ahead, and systemd
            # freezes the boot when its generators take over 90 s of it: the boot must find the
            # disk image in the host page cache
            read_start = time.monotonic()
            _read_file(image / _ROOTFS)
            stats.note(f"read the disk image in {time.monotonic() - read_start:.0f} s")
        for index, (adb_port, ssh_port) in enumerate(zip(adb_ports, ssh_ports)):
            env = {
                **os.environ, "QEMU_BUILD_DIR": str(qemu_bin),
                "ADB_PORT": str(adb_port), "SSH_PORT": str(ssh_port),
            }
            env.update(settings)
            log = log_dir / f"{index}.log"
            address = _emulator_serial.socket_path(log_dir, index, create=True)
            env.update(QEMU_SERIAL_SOCKET=str(address.absolute()), QEMU_SERIAL_LOG=str(log.absolute()))
            guest = _Guest(index, image, env, log, log_dir / f"{index}.emulator-pid", address)
            guests.append(guest)
            guest.launch()

        # while the boards boot
        hash_start = time.monotonic()
        version = _emulator_version(qemu_bin, image, {**os.environ, **settings})
        stats.note(f"hashed the emulator files in {time.monotonic() - hash_start:.0f} s")
        deadline = time.monotonic() + args.timeout
        for guest in guests:
            _wait_for_boot(guest, deadline, stats)
        for guest in guests:
            if not guest.record.is_file() or guest.process.poll() is not None:
                raise RuntimeError(f"QEMU exited during startup (see {guest.log})")
    finally:
        stats.stop()
        # Keep live processes registered for an explicit stop, including after
        # startup failure (the CI stop step runs even if startup fails).
        for guest in guests:
            if guest.process is None:
                continue
            if guest.process.poll() is not None:
                guest.record.unlink(missing_ok=True)
                guest.address.unlink(missing_ok=True)
            elif not guest.record.is_file():
                guest.process.terminate()
                guest.address.unlink(missing_ok=True)

    for guest in guests:
        written = _adb("-s", guest.device, "shell", f"echo {version} > {EMULATOR_VERSION_FILE}",
                       timeout=30, capture=True)
        if written.returncode:
            raise RuntimeError(f"Cannot write the emulator version to {guest.device}: {written.stdout}")
    print("adb_devices=" + " ".join(guest.device for guest in guests))


def _stop(log_dir):
    records = sorted(log_dir.glob("*.emulator-pid"))
    stopped = records
    for record in records:
        if (pid := _managed_process(record)) is not None:
            try:
                os.kill(pid, signal.SIGTERM)
            except ProcessLookupError:
                record.unlink(missing_ok=True)
    deadline = time.monotonic() + 10
    while records:
        records = [record for record in records if record.exists() and _managed_process(record) is not None]
        if not records:
            break
        if time.monotonic() >= deadline:
            raise RuntimeError(f"Emulators did not stop in {log_dir}")
        time.sleep(0.1)
    for record in stopped:
        try:
            _emulator_serial.socket_path(log_dir, record.stem).unlink(missing_ok=True)
        except FileNotFoundError:
            pass


def _status(log_dir):
    instances = {
        int(path.stem)
        for pattern in ("*.log", "*.emulator-pid")
        for path in log_dir.glob(pattern)
        if re.fullmatch(r"0|[1-9][0-9]*", path.stem)
    }
    if not instances:
        print(f"No emulator instances found in {log_dir}")
        return
    print(f"{'INSTANCE':<9} {'STATUS':<9} {'PID':<8} {'ADB':<22} SSH")
    for index in sorted(instances):
        record = log_dir / f"{index}.emulator-pid"
        try:
            pid, started_at, adb_port, ssh_port = _read_process_record(record)
            running = _process_is_running(pid, started_at)
        except FileNotFoundError:
            running = False
        if running:
            adb = f"127.0.0.1:{adb_port}" if adb_port is not None else "unknown"
            ssh = f"127.0.0.1:{ssh_port}" if ssh_port is not None else "unknown"
            print(f"{index:<9} {'running':<9} {pid:<8} {adb:<22} {ssh}")
        else:
            print(f"{index:<9} {'stopped':<9} {'-':<8} {'-':<22} -")


def _logs(log_dir, instance, follow):
    log = (log_dir / f"{instance}.log").absolute()
    if not log.is_file():
        raise RuntimeError(f"No log found for emulator {instance}: {log}")
    options = ["-f"] if follow else ["-n", "+1"]
    subprocess.run(["tail", *options, log], check=True)


def _serial(log_dir, instance):
    record = log_dir / f"{instance}.emulator-pid"
    try:
        pid, started_at, _, _ = _read_process_record(record)
    except FileNotFoundError:
        raise RuntimeError(f"Emulator {instance} is not running in {log_dir}") from None
    if not _process_is_running(pid, started_at):
        raise RuntimeError(f"Emulator {instance} is not running in {log_dir}")
    try:
        address = _emulator_serial.socket_path(log_dir, instance)
    except FileNotFoundError as exc:
        raise _emulator_serial.unavailable(instance) from exc
    _emulator_serial.attach(address, instance)


def _instance_id(value):
    if not re.fullmatch(r"[0-9]+", value):
        raise argparse.ArgumentTypeError("expected a nonnegative instance ID")
    return int(value)


def _positive_int(value):
    if not re.fullmatch(r"[0-9]+", value) or int(value) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def _build_id(value):
    if not re.fullmatch(r"[0-9]{12}", value):
        raise argparse.ArgumentTypeError("expected a 12-digit Astra build ID")
    return value


def _default_repo():
    return _download_artifact.default_repo(Path(__file__).resolve().parent)


def _add_archive_options(parser, *, qemu):
    parser.add_argument("--archive", type=Path, help="Local .tar.gz or CI artifact .zip")
    parser.add_argument("--output-dir", type=Path, help="Override the default cache destination")
    parser.add_argument(
        "--repo",
        help=f"GitHub owner/repo (default: the module's GitHub origin, or {_DEFAULT_REPO})",
    )
    parser.add_argument("--release", help="GitHub release tag (default: snapshot)")
    parser.add_argument("--run", type=_positive_int, help="GitHub Actions run ID (uses GITHUB_TOKEN or gh auth)")
    if not qemu:
        parser.add_argument("--build-id", type=_build_id, help="Select a particular Astra SL build")


def main(argv=None):
    parser = argparse.ArgumentParser(prog="torq-lab emulator", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    start = commands.add_parser("start", help="Start emulated boards and wait for ADB")
    start.add_argument("--image", default=_IMAGE, help=f"Image name or extracted directory (default: cached {_IMAGE})")
    start.add_argument(
        "--num-instances", type=_positive_int, default=os.environ.get("QEMU_COUNT", "1"),
        help="Number of guests (default: QEMU_COUNT or 1)",
    )
    start.add_argument(
        "--adb-port-base", type=_positive_int, default=os.environ.get("ADB_PORT_BASE", "5555"),
        help="First host ADB port (default: ADB_PORT_BASE or 5555)",
    )
    start.add_argument(
        "--ssh-port-base", type=_positive_int, default=os.environ.get("SSH_PORT_BASE", "2222"),
        help="First host SSH port (default: SSH_PORT_BASE or 2222)",
    )
    start.add_argument(
        "--qemu-bin-dir", type=Path, default=os.environ.get("QEMU_BUILD_DIR") or _qemu_dir() / "bin",
        help="Directory containing qemu-system-aarch64 (default: QEMU_BUILD_DIR or the cached installation)",
    )
    start.add_argument(
        "--fast-sleep", action="store_true", default=False,
        help="Run QEMU with -icount shift=0,sleep=off so idle CPUs jump to timers (default: sleep=on); "
             "guest time then runs ahead of the host, and an idle board keeps a host CPU busy",
    )
    start.add_argument(
        "--cache-emulation", action="store_true", default=False,
        help="Emulate a CPU data cache that keeps what the NPU writes stale until the guest invalidates it, "
             "to find missing cache maintenance (sets TORQ_CACHE_EMULATION=1 for the image's run.sh)",
    )
    start.add_argument("--timeout", type=_positive_int, default=600, help="ADB readiness timeout in seconds (default: 600)")
    stop = commands.add_parser("stop", help="Stop emulators recorded in the log directory")
    status = commands.add_parser("status", help="Show emulator process status and forwarded ports")
    logs = commands.add_parser("logs", help="Show the QEMU and guest console log for an instance")
    logs.add_argument("instance", nargs="?", type=_instance_id, default=0, help="Instance ID (default: 0)")
    logs.add_argument("-f", "--follow", action="store_true", help="Show the last 10 lines and follow new output")
    serial = commands.add_parser("serial", help="Attach to the live guest serial console")
    serial.add_argument("instance", nargs="?", type=_instance_id, default=0, help="Instance ID (default: 0)")
    for command in (start, stop, status, logs, serial):
        command.add_argument(
            "--log-dir", type=Path,
            default=os.environ.get("QEMU_LOG_DIR") or Path.home() / ".cache" / "qemu_logs",
            help="Directory for logs and process state (default: QEMU_LOG_DIR or ~/.cache/qemu_logs)",
        )
    install = commands.add_parser("install", help="Install the host QEMU binaries")
    _add_archive_options(install, qemu=True)
    image = commands.add_parser("image", help="Manage guest images")
    image_commands = image.add_subparsers(dest="image_command", required=True)
    pull = image_commands.add_parser("pull", help="Download and extract a guest image")
    pull.add_argument("name", choices=[_IMAGE])
    _add_archive_options(pull, qemu=False)

    args = parser.parse_args(argv)
    try:
        if args.command in ("install", "image"):
            qemu = args.command == "install"
            run = args.run
            if args.repo is not None and not _REPO_PATTERN.fullmatch(args.repo):
                parser.error("--repo must be a GitHub owner/repo")
            if args.archive is not None and (args.release or run):
                parser.error("--archive cannot be combined with --release or --run")
            if not qemu and args.archive is not None and args.build_id:
                parser.error("--archive cannot be combined with --build-id")
            if args.release and run:
                parser.error("--release cannot be combined with --run")
            args.release = args.release or "snapshot"
            if args.repo is None and args.archive is None:
                args.repo = _default_repo()
            _install(args, qemu=qemu)
        else:
            log_dir = args.log_dir.expanduser()
            if args.command == "status":
                _status(log_dir)
            elif args.command == "logs":
                _logs(log_dir, args.instance, args.follow)
            elif args.command == "serial":
                _serial(log_dir, args.instance)
            else:
                if args.command == "stop" and not log_dir.exists():
                    return 0
                log_dir.mkdir(parents=True, exist_ok=True)
                with (log_dir / ".emulator.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    if args.command == "start":
                        _start(args, log_dir)
                    else:
                        _stop(log_dir)
    except (OSError, RuntimeError, subprocess.SubprocessError, tarfile.TarError, zipfile.BadZipFile) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        return 130
    return 0
