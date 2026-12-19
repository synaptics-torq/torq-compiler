# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""Direct and Linux-bridge execution: staging, transport, and result collection.

The transport runners (SSH/ADB) are an implementation detail of remote pipeline
execution; the staging, path-rewriting, and pullback mechanics wrap them. The
test-rig runner lives in ``torq.testing.remote_testing.RemoteTestRunner``.
"""

import hashlib
import json
import logging
import math
import os
import platform
import re
import shlex
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from contextlib import contextmanager
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path, PurePosixPath
from typing import List, Literal, Optional, overload
from uuid import uuid4

from torq.lab import LabError
from torq.lab.pipeline import io

logger = logging.getLogger("torq.lab.remote")


@dataclass(frozen=True)
class SrBridgeTargetConfig:
    """Linux bridge configuration for a separately provisioned torq-cli wheel."""

    host_transport: str
    assets_root: str
    torq_cli: str
    python: str
    console_com: int
    jtag_cfg: str
    workspace_root: str
    lock_file: str = "/var/lock/torq-lab-sr.lock"

    def __post_init__(self):
        if self.host_transport not in ("local", "ssh"):
            raise LabError("remote.sr.host_transport must be local or ssh")
        for name in ("assets_root", "torq_cli", "python", "workspace_root", "lock_file"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.startswith("/") or "\0" in value:
                raise LabError(f"remote.sr.{name} must be an absolute Linux path")
            if ".." in PurePosixPath(value).parts:
                raise LabError(f"remote.sr.{name} must not contain '..'")
        if PurePosixPath(self.workspace_root) == PurePosixPath("/"):
            raise LabError("remote.sr.workspace_root must not be the filesystem root")
        value = self.jtag_cfg
        if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", value):
            raise LabError("remote.sr.jtag_cfg must be a simple configuration filename")
        if type(self.console_com) is not int or self.console_com < 0:
            raise LabError("remote.sr.console_com must be a nonnegative ttyUSB index")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SrBridgeTargetConfig":
        if not isinstance(data, dict):
            raise LabError("remote.sr must be an object")
        names = {f.name for f in fields(cls)}
        required = names - {"lock_file"}
        if set(data) - names or required - set(data):
            raise LabError(
                f"invalid remote.sr fields: missing={sorted(required - set(data))}, "
                f"unknown={sorted(set(data) - names)}"
            )
        return cls(**data)


@dataclass
class RemoteTarget:
    """A board reached directly over SSH/ADB, or through an SR Linux bridge.

    ``address`` accepts the same forms as the transport factory: ``adb`` (first
    device), an ADB serial, ``user@host``, or a bare hostname/IP for SSH.
    """

    address: str
    port: int = 22
    private_key: Optional[str] = None
    remote_runner_path: Optional[str] = None
    stage_runner: Optional[str] = None
    sr: Optional[SrBridgeTargetConfig] = None
    lease_file: Optional[str] = None

    def __post_init__(self):
        if self.sr is not None:
            if not isinstance(self.sr, SrBridgeTargetConfig):
                raise LabError("remote.sr must be a valid SR bridge configuration")
            if not isinstance(self.address, str) or not self.address or self.address.startswith("-"):
                raise LabError("SR requires a valid Linux bridge address")
            if type(self.port) is not int or not 1 <= self.port <= 65535:
                raise LabError("SR SSH port must be between 1 and 65535")
            if self.stage_runner or self.remote_runner_path:
                raise LabError("SR does not support staging or selecting torq-run-module")
            if self.sr.host_transport == "local" and (
                self.address != "localhost" or self.port != 22 or self.private_key
            ):
                raise LabError("local SR execution requires address=localhost and no SSH options")
        if self.lease_file and self.sr is None:
            raise LabError("a board lease requires remote.sr bridge configuration")

    @property
    def description(self) -> str:
        if self.sr is not None:
            return f"sr-cli via {self.sr.host_transport}:{self.address}"
        return f"remote:{self.address}"

    @property
    def is_sr(self) -> bool:
        """Return whether this run uses the SR Linux bridge, selected by its config."""
        return self.sr is not None

    def to_dict(self) -> dict:
        """Serialize to a JSON-friendly dict."""
        result = {
            "address": self.address,
            "port": self.port,
            "private_key": self.private_key,
            "remote_runner_path": self.remote_runner_path,
            "stage_runner": self.stage_runner,
        }
        if self.sr is not None:
            result.update(sr=self.sr.to_dict())
        if self.lease_file is not None:
            result.update(lease_file=self.lease_file)
        return result

    @classmethod
    def from_dict(cls, d: dict) -> "RemoteTarget":
        if not isinstance(d, dict) or not d.get("address"):
            raise LabError("remote configuration requires an address")
        sr = None
        if d.get("sr") is not None:
            sr = SrBridgeTargetConfig.from_dict(d["sr"])
        return cls(
            address=d["address"],
            port=d.get("port", 22),
            private_key=d.get("private_key"),
            remote_runner_path=d.get("remote_runner_path"),
            stage_runner=d.get("stage_runner"),
            sr=sr,
            lease_file=d.get("lease_file"),
        )

    @classmethod
    def from_manifest(cls, manifest: dict) -> Optional["RemoteTarget"]:
        """Reconstruct the remote target from a manifest's config section, if any."""
        section = manifest.get("config", manifest)
        remote = section.get("remote")
        return cls.from_dict(remote) if remote else None


def _is_known_adb_device(device_id: str) -> bool:
    """Return True if *device_id* appears in the current `adb devices` list."""
    result = ADBCommandRunner.list_devices()
    for line in result.stdout.strip().splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device" and parts[0] == device_id:
            return True
    return False


def _is_adb_address(addr: str) -> bool:
    """Return True if *addr* is the auto-detect keyword or a known ADB device."""
    if addr.lower() == "adb":
        return True
    try:
        return _is_known_adb_device(addr)
    except RemoteCommandError as exc:
        logging.getLogger(__name__).debug(
            "Could not check whether %s is an ADB device; treating it as SSH: %s",
            addr, exc,
        )
        return False


class RemoteCommandError(Exception):

    def __init__(self, cmd: str, output: str, *, stdout: str | None = None):
        self.cmd = cmd
        self.output = output
        self.stdout = stdout
        super().__init__(f"Error running remote command \"{cmd}\":\n\t{output}")


class RemoteCommandRunner(ABC):

    def __init__(self, board_addr: str, timeout: int = 5, logger: logging.Logger | None = None):
        self.board_addr = board_addr
        self.timeout = timeout
        self._logger = logger or logging.getLogger(__class__.__name__)

    @abstractmethod
    def run_cmd(self, cmd: str | list[str]) -> str | None:
        """Run a shell script string or an argv list of unquoted arguments."""
        ...

    @abstractmethod
    def run_cmd_result(
        self,
        cmd: str | list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Return the command's exit code and separate stdout/stderr."""
        ...

    @abstractmethod
    def run_cmd_result_with_input(
        self,
        cmd: str | list[str],
        input_data: bytes,
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run a command with raw bytes on stdin and return its result."""
        ...

    @staticmethod
    def _command_script(cmd: str | list[str]) -> str:
        return cmd if isinstance(cmd, str) else shlex.join(cmd)

    @overload
    def copy_files(
        self, src: str, dst: str, recursive: bool = False,
        board_dst: bool = False, verbose: bool = False, *,
        timeout: float | None = None, check: Literal[True] = True,
    ) -> None: ...

    @overload
    def copy_files(
        self, src: str, dst: str, recursive: bool = False,
        board_dst: bool = False, verbose: bool = False, *,
        timeout: float | None = None, check: Literal[False],
    ) -> subprocess.CompletedProcess[str]: ...

    @abstractmethod
    def copy_files(
        self, src: str, dst: str, recursive: bool = False,
        board_dst: bool = False, verbose: bool = False, *,
        timeout: float | None = None, check: bool = True,
    ) -> subprocess.CompletedProcess[str] | None:
        """Copy files, raising on failure unless ``check=False``."""
        ...

    @abstractmethod
    def _cleanup(self) -> None: ...

    def _format_cmd(self, cmd: str | list[str] | tuple[str, ...]) -> str:
        if isinstance(cmd, (list, tuple)):
            return " ".join(cmd)
        return str(cmd)

    def _format_output(self, output: str | bytes | None, timeout: float | None = None) -> str:
        if output is None:
            return f"Command timed out after {timeout}s" if timeout is not None else ""
        if isinstance(output, bytes):
            return output.decode(errors="replace")
        return output

    def close(self) -> None:
        self._cleanup()

    def __enter__(self) -> "RemoteCommandRunner":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._cleanup()
        return False


class SSHCommandRunner(RemoteCommandRunner):

    def __init__(
        self,
        board_ip: str,
        timeout: int = 5,
        multiplex: bool = False,
        keep_alive: int = 10,
        logger: logging.Logger | None = None,
        port: int = 22,
        private_key: str | None = None,
        known_hosts: str | None = None,
    ):
        super().__init__(board_ip, timeout, logger=logger)
        self.multiplex = bool(multiplex)
        self.keep_alive = int(keep_alive)
        self.ssh_options = [
            "-o", "BatchMode=yes",
            "-o", f"ConnectTimeout={max(1, math.ceil(self.timeout))}",
        ]
        if known_hosts:
            self.ssh_options += [
                "-o", "StrictHostKeyChecking=yes",
                "-o", f"UserKnownHostsFile={known_hosts}",
            ]
        else:
            self.ssh_options += [
                "-o", "StrictHostKeyChecking=no",
                "-o", "UserKnownHostsFile=/dev/null",
            ]

        if private_key:
            self.ssh_options += ["-i", private_key]

        self.ssh_socket = None
        self.port = port
        if self.multiplex:
            socket_name = f"ssh_mux_{board_ip.replace('.', '_')}_{os.getpid()}_{str(uuid4())}"
            # n MacOs use /tmp since gettempdir() path is too long
            tempdir = "/tmp" if platform.system() == "Darwin" else tempfile.gettempdir()
            self.ssh_socket = os.path.join(tempdir, socket_name)
            self._init_connection()

    def _init_connection(self) -> None:
        if not self.multiplex or not self.ssh_socket:
            return
        subprocess.Popen([
            "ssh", "-MNf",
            "-o", "ControlMaster=yes",
            "-o", f"ControlPath={self.ssh_socket}",
            "-o", f"ControlPersist={self.keep_alive}s",
            "-p", str(self.port),
            self.board_addr
        ] + self.ssh_options,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL)
        # Wait for the multiplex socket to be created so that subsequent
        # commands can reuse the connection rather than racing the master.
        for _ in range(100):
            if os.path.exists(self.ssh_socket):
                return
            time.sleep(0.05)

    def _cleanup(self) -> None:
        if not self.multiplex or not self.ssh_socket:
            return
        try:
            subprocess.run(
                [
                    "ssh", "-O", "exit",
                    "-o", f"ControlPath={self.ssh_socket}",
                    "-p", str(self.port)
                ] + self.ssh_options + [
                    self.board_addr,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
                text=True,
                timeout=self.timeout,
            )
        except subprocess.TimeoutExpired:
            pass
        try:
            if os.path.exists(self.ssh_socket):
                os.remove(self.ssh_socket)
        except OSError:
            pass

    def check_multiplex(self):
        if self.multiplex:
            cmd = [
                "ssh", "-O", "check",
                "-o", f"ControlPath={self.ssh_socket}",
                "-p", str(self.port),
                self.board_addr
            ]
            try:
                out = subprocess.check_output(cmd, text=True, stderr=subprocess.STDOUT, timeout=self.timeout)
                self._logger.warning("Multiplex connection is active: %s", out.strip())
            except subprocess.CalledProcessError as e:
                self._logger.warning("Multiplex connection is not active: %s", (e.output or "").strip())
            except Exception as e:
                self._logger.warning("Multiplex check failed: %s", e)
        else:
            self._logger.warning("Multiplex connection is not enabled.")

    def _ssh_cmd(self, cmd: str | list[str]) -> list[str]:
        script = self._command_script(cmd)
        if self.multiplex:
            return [
                "ssh", "-T",
                "-o", "ControlMaster=no",
                "-o", f"ControlPath={self.ssh_socket}",
                "-p", str(self.port),
            ] + self.ssh_options + [self.board_addr, script]
        return [
            "ssh", "-T",
            "-p", str(self.port),
        ] + self.ssh_options + [self.board_addr, script]

    def run_cmd(
        self, cmd: str | list[str], *, combine_stderr: bool = True,
        input_text: str | None = None, timeout: int | None = None,
    ) -> str | None:
        script = self._command_script(cmd)
        command_timeout = timeout if timeout is not None else self.timeout
        try:
            full_cmd = self._ssh_cmd(cmd)
            proc = subprocess.run(
                full_cmd, text=True, stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT if combine_stderr else subprocess.PIPE,
                timeout=command_timeout, check=True, input=input_text,
            )
            result = proc.stdout
            if not combine_stderr and proc.stderr:
                self._logger.warning("%s", proc.stderr.rstrip())
            if not self.multiplex:
                self._logger.info(
                    "Successfully executed command \"%s\" on %s",
                    script, self.board_addr
                )
            return result
        except subprocess.TimeoutExpired as e:
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                self._format_output(e.output, command_timeout),
            ) from e
        except subprocess.CalledProcessError as e:
            self.check_multiplex()
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                self._format_output(e.stdout) + self._format_output(e.stderr),
                stdout=self._format_output(e.stdout),
            ) from e

    def _run_ssh_cmd_result(
        self,
        cmd: str | list[str],
        *,
        input_data: bytes | None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        full_cmd = self._ssh_cmd(cmd)
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            if input_data is None:
                result = subprocess.run(
                    full_cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
                stdout, stderr = result.stdout, result.stderr
            else:
                result = subprocess.run(
                    full_cmd,
                    input=input_data,
                    capture_output=True,
                    timeout=effective_timeout,
                    check=False,
                )
                stdout = self._format_output(result.stdout)
                stderr = self._format_output(result.stderr)
        except subprocess.TimeoutExpired as exc:
            raise RemoteCommandError(
                self._format_cmd(full_cmd),
                f"Command timed out after {effective_timeout}s\n"
                f"stdout:\n{self._format_output(exc.output)}\n"
                f"stderr:\n{self._format_output(exc.stderr)}",
            ) from exc
        except OSError as exc:
            raise RemoteCommandError(self._format_cmd(full_cmd), str(exc)) from exc
        self._logger.info(
            'Executed command "%s" on SSH host %s (return code %s)',
            full_cmd[-1], self.board_addr, result.returncode,
        )
        return subprocess.CompletedProcess(
            result.args, result.returncode, stdout, stderr,
        )

    def run_cmd_result(
        self,
        cmd: str | list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Return SSH command status and separate stdout/stderr.

        Non-zero exit codes are returned, not raised. Timeouts and process
        launch failures raise RemoteCommandError.
        """
        return self._run_ssh_cmd_result(cmd, input_data=None, timeout=timeout)

    def run_cmd_result_with_input(
        self,
        cmd: str | list[str],
        input_data: bytes,
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run an SSH command with raw bytes sent to its stdin."""
        return self._run_ssh_cmd_result(
            cmd, input_data=input_data, timeout=timeout,
        )

    @overload
    def copy_files(
        self, src: str, dst: str, recursive: bool = False,
        board_dst: bool = False, verbose: bool = False, *,
        timeout: float | None = None, check: Literal[True] = True,
    ) -> None: ...

    @overload
    def copy_files(
        self, src: str, dst: str, recursive: bool = False,
        board_dst: bool = False, verbose: bool = False, *,
        timeout: float | None = None, check: Literal[False],
    ) -> subprocess.CompletedProcess[str]: ...

    def copy_files(
        self,
        src: str,
        dst: str,
        recursive: bool = False,
        board_dst: bool = False,
        verbose: bool = False,
        *,
        timeout: float | None = None,
        check: bool = True,
    ) -> subprocess.CompletedProcess[str] | None:
        """Copy files through SCP, optionally returning a structured result.

        With ``check=False``, the exit code and separate output streams are
        returned. An omitted timeout preserves the historical SCP behavior:
        quiet copies have no timeout, while verbose copies use the runner
        timeout. A per-call timeout overrides that behavior.
        """
        cmd = ["scp"]
        if recursive:
            cmd.append("-r")
        if board_dst:
            dst = f"{self.board_addr}:{dst}"
        else:
            src = f"{self.board_addr}:{src}"
        if self.multiplex:
            cmd.extend([
                "-o", "ControlMaster=no",
                "-o", f"ControlPath={self.ssh_socket}",
                "-P", str(self.port),
                src,
                dst
            ])
        else:
            cmd.extend(self.ssh_options + [
                "-P", str(self.port),
                src,
                dst
            ])
        effective_timeout = (
            timeout if timeout is not None
            else (self.timeout if verbose else None)
        )
        try:
            if verbose and check:
                subprocess.run(
                    cmd, text=True, timeout=effective_timeout, check=True,
                )
                result = None
            else:
                completed = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=check,
                )
                result = completed if not check else None
            if result is None or result.returncode == 0:
                self._logger.info("Copied \"%s\" to \"%s\"", src, dst)
            else:
                self._logger.error(
                    'Failed copying "%s" to "%s" (return code %s): %s',
                    src, dst, result.returncode, result.stderr,
                )
            return result
        except subprocess.CalledProcessError as e:
            self.check_multiplex()
            output = self._format_output(e.stdout or e.output)
            if e.stderr:
                output += f"\nstderr:\n{self._format_output(e.stderr)}"
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                output,
            ) from e
        except subprocess.TimeoutExpired as e:
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                f"Command timed out after {effective_timeout}s\n"
                f"stdout:\n{self._format_output(e.output)}\n"
                f"stderr:\n{self._format_output(e.stderr)}",
            ) from e
        except OSError as e:
            raise RemoteCommandError(self._format_cmd(cmd), str(e)) from e


class ADBCommandRunner(RemoteCommandRunner):
    """
    Run commands on a remote device using ADB instead of SSH.
    Notes:
      - Requires `adb` in PATH.
    """

    def __init__(
        self,
        target_device: str = "",
        timeout: int = 15,
        logger: logging.Logger | None = None
    ):
        super().__init__("", timeout, logger=logger)


        # The target passed to `adb -s`.
        self._target = (target_device or "").strip() or None

        # Initialize connection
        self._ensure_server()
        self._init_connection()

    def _adb_cmd_prefix(self) -> list[str]:
        prefix = ["adb"]
        host = os.environ.get("ADB_SERVER_HOST")
        port = os.environ.get("ADB_SERVER_PORT")
        if host:
            prefix += ["-H", host]
        if port:
            prefix += ["-P", port]
        if self._target:
            prefix += ["-s", self._target]
        return prefix

    @staticmethod
    def list_devices(
        *,
        timeout: float = 10,
        env_script: str | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """List host-visible ADB devices without waiting for any device.

        ``env_script`` may name a shell script that configures the host ADB
        environment before listing devices. Non-zero exits are returned;
        timeouts and process-launch failures raise ``RemoteCommandError``.
        """
        if env_script is not None:
            command = (
                f"set -e; source {shlex.quote(env_script)}; adb devices"
            )
            full_cmd = ["bash", "-lc", command]
        else:
            adb_cmd = ["adb"]
            host = os.environ.get("ADB_SERVER_HOST")
            port = os.environ.get("ADB_SERVER_PORT")
            if host:
                adb_cmd += ["-H", host]
            if port:
                adb_cmd += ["-P", port]
            full_cmd = [*adb_cmd, "devices"]

        try:
            return subprocess.run(
                full_cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            stdout = exc.stdout or ""
            stderr = exc.stderr or ""
            if isinstance(stdout, bytes):
                stdout = stdout.decode(errors="replace")
            if isinstance(stderr, bytes):
                stderr = stderr.decode(errors="replace")
            raise RemoteCommandError(
                shlex.join(full_cmd),
                f"Command timed out after {timeout}s\n"
                f"stdout:\n{stdout}\nstderr:\n{stderr}",
            ) from exc
        except OSError as exc:
            raise RemoteCommandError(shlex.join(full_cmd), str(exc)) from exc

    def _ensure_server(self) -> None:
        """Start the ADB server if not running."""
        try:
            subprocess.run(
                ["adb", "start-server"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                self._format_output("Timed out starting ADB server", self.timeout),
            ) from e

    def _init_connection(self) -> None:
        try:
            # Wait for the specific device to be ready.
            subprocess.run(
                [*self._adb_cmd_prefix(), "wait-for-device"],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=self.timeout,
                check=False,
            )
        except subprocess.TimeoutExpired as e:
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                self._format_output("Timed out waiting for ADB device", self.timeout),
            ) from e

    def _cleanup(self) -> None:
        pass

    def _shell_cmd(self, cmd: str | list[str]) -> list[str]:
        return [*self._adb_cmd_prefix(), "shell", self._command_script(cmd)]

    def _run_cmd_result(
        self,
        cmd: str | list[str],
        *,
        input_data: bytes | None,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        full_cmd = self._shell_cmd(cmd)
        effective_timeout = self.timeout if timeout is None else timeout
        try:
            if input_data is None:
                result = subprocess.run(
                    full_cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
                stdout, stderr = result.stdout, result.stderr
            else:
                result = subprocess.run(
                    full_cmd,
                    input=input_data,
                    capture_output=True,
                    timeout=effective_timeout,
                    check=False,
                )
                stdout = self._format_output(result.stdout)
                stderr = self._format_output(result.stderr)
        except subprocess.TimeoutExpired as e:
            raise RemoteCommandError(
                self._format_cmd(full_cmd),
                f"Command timed out after {effective_timeout}s\n"
                f"stdout:\n{self._format_output(e.output)}\n"
                f"stderr:\n{self._format_output(e.stderr)}",
            ) from e
        except OSError as e:
            raise RemoteCommandError(self._format_cmd(full_cmd), str(e)) from e
        self._logger.info(
            'Executed command "%s" on ADB device %s (return code %s)',
            full_cmd[-1], self._target, result.returncode,
        )
        return subprocess.CompletedProcess(
            result.args, result.returncode, stdout, stderr,
        )

    def run_cmd_result(
        self,
        cmd: str | list[str],
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Return ADB/shell exit status and separate stdout/stderr.

        Strings are shell scripts passed unchanged; lists are argv serialized
        with shlex.join(), with no pre-quoting required.
        None uses the instance timeout; a number overrides only this call.
        Non-zero exit codes are returned, not raised. Timeouts and process
        launch failures raise RemoteCommandError.
        """
        return self._run_cmd_result(cmd, input_data=None, timeout=timeout)

    def run_cmd_result_with_input(
        self,
        cmd: str | list[str],
        input_data: bytes,
        *,
        timeout: float | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run an ADB shell command with raw bytes sent to its stdin.

        Use this for streaming payloads to commands such as ``tar -xf -``;
        unlike ``copy_files()``, it does not require the payload to be stored
        as a file. The command, result, timeout, and error contracts match
        ``run_cmd_result()``: input bytes are passed unchanged, output streams
        are decoded as text, non-zero exits are returned, and timeouts or
        process-launch failures raise ``RemoteCommandError``. For example:

        ``runner.run_cmd_result_with_input(
            ["tar", "-xf", "-", "-C", remote_dir], archive_bytes,
            timeout=3600,
        )``
        """
        return self._run_cmd_result(cmd, input_data=input_data, timeout=timeout)

    def run_cmd(self, cmd: str | list[str]) -> str | None:
        """
        Execute a shell command on the device via `adb shell`.
        String scripts are passed unchanged. Lists are argv serialized with
        shlex.join(); use strings for pipelines, loops, and redirections.
        Returns stdout as a string.
        """
        full_cmd = self._shell_cmd(cmd)
        cmd = full_cmd[-1]
        print("[ADB]", cmd)

        try:
            result = subprocess.check_output(
                full_cmd,
                text=True,
                stderr=subprocess.STDOUT,
                timeout=self.timeout,
            )
            self._logger.info(
                'Successfully executed command "%s" on %s',
                cmd, self.board_addr
            )
            return result
        except subprocess.TimeoutExpired as e:
            print("Command timed out:")
            print(e.output)
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                self._format_output(e.output, self.timeout),
            ) from e
        except subprocess.CalledProcessError as e:
            print("Command failed:")
            print(e.output)
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                self._format_output(e.stdout),
            ) from e

    @overload
    def copy_files(self, src: str, dst: str, recursive: bool = False, board_dst: bool = False, verbose: bool = False, *, timeout: float | None = None, check: Literal[True] = True) -> None: ...

    @overload
    def copy_files(self, src: str, dst: str, recursive: bool = False, board_dst: bool = False, verbose: bool = False, *, timeout: float | None = None, check: Literal[False]) -> subprocess.CompletedProcess[str]: ...

    def copy_files(
        self, src: str, dst: str, recursive: bool = False,
        board_dst: bool = False, verbose: bool = False, *,
        timeout: float | None = None, check: bool = True,
    ) -> subprocess.CompletedProcess[str] | None:
        """
        Copy files using ADB:
          - board_dst=True  -> push  (local src -> device dst)
          - board_dst=False -> pull  (device src -> local dst)

        By default, return None and raise RemoteCommandError on non-zero exits.
        With check=False, return exit status and separate stdout/stderr instead.
        None uses the instance timeout; a number overrides only this call.
        """
        if board_dst:
            # local -> device
            cmd = [*self._adb_cmd_prefix(), "push", src, dst]
        else:
            # device -> local
            cmd = [*self._adb_cmd_prefix(), "pull", src, dst]

        effective_timeout = self.timeout if timeout is None else timeout
        try:
            if check:
                subprocess.check_output(
                    cmd,
                    text=True,
                    stderr=subprocess.STDOUT,
                    timeout=effective_timeout,
                )
                result = None
            else:
                result = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=effective_timeout,
                    check=False,
                )
            direction = "to device" if board_dst else "from device"
            if result is None or result.returncode == 0:
                self._logger.info('Copied "%s" %s "%s"', src, direction, dst)
            else:
                self._logger.error(
                    'Failed copying "%s" %s "%s" (return code %s): %s',
                    src, direction, dst, result.returncode, result.stderr,
                )
            return result
        except subprocess.TimeoutExpired as e:
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                f"Command timed out after {effective_timeout}s\n"
                f"stdout:\n{self._format_output(e.output)}\n"
                f"stderr:\n{self._format_output(e.stderr)}",
            ) from e
        except subprocess.CalledProcessError as e:
            raise RemoteCommandError(
                self._format_cmd(e.cmd),
                self._format_output(e.stdout),
            ) from e
        except OSError as e:
            raise RemoteCommandError(self._format_cmd(cmd), str(e)) from e


def _get_first_adb_device() -> str | None:
    """Return the first connected ADB device ID, or None if none found."""
    result = ADBCommandRunner.list_devices()
    for line in result.stdout.strip().splitlines()[1:]:
        parts = line.strip().split()
        if len(parts) >= 2 and parts[1] == "device":
            return parts[0]
    return None


def remote_command_runner_factory(
    board_address: str,
    timeout: int = 15,
    logger: logging.Logger | None = None,
    *,
    ssh_multiplex: bool = True,
    ssh_keep_alive: int = 10,
    ssh_port: int = 22,
    ssh_private_key: str | None = None
) -> RemoteCommandRunner:
    # "adb" means auto-detect the first connected ADB device.
    if board_address.lower() == "adb":
        first_device = _get_first_adb_device()
        if not first_device:
            raise ValueError("No ADB device detected. Connect a device and run 'adb devices'.")
        return ADBCommandRunner(target_device=first_device, timeout=timeout, logger=logger)

    # ADB device IDs (e.g. sl2619, sl2619-dev-board-NNN, SL16x0).
    if _is_adb_address(board_address):
        return ADBCommandRunner(
            target_device=board_address,
            timeout=timeout,
            logger=logger
        )

    # Everything else (user@ip or bare hostnames like sl2619-dev-board-80) is SSH.
    return SSHCommandRunner(
        board_ip=board_address,
        timeout=timeout, logger=logger,
        multiplex=ssh_multiplex,
        keep_alive=ssh_keep_alive,
        port=ssh_port,
        private_key=ssh_private_key
    )


# The named stages a remote run can fail at, in the order they occur.
_STAGES = ("connect", "stage-runner", "stage-model", "execute", "pull-results")


class RemoteStageError(LabError):
    """A named remote-execution stage failed, wrapping the underlying transport error."""

    def __init__(self, stage: str, detail: str):
        self.stage = stage
        self.detail = detail
        super().__init__(f"remote run failed at stage '{stage}': {detail}")

# Runtime options whose value is a local path that must be staged or pulled back.
_PATH_OPTIONS = {
    "--torq_desc_data_dir": "input_dir",
    "--torq_dump_mem_data_dir": "output_dir",
    "--torq_dump_io_data_dir": "output_dir",
    "--torq_dump_buffers_dir": "output_dir",
    "--torq_profile": "output_file",
    "--torq_profile_host": "output_file",
}


def parse_board_wall_time(output: Optional[str]) -> Optional[float]:
    """Parse seconds from the shell ``time`` builtin output (``real  0m1.234s``)."""
    if not output:
        return None
    m = re.search(r"^real\s+(\d+)m([\d.]+)s", output, re.MULTILINE)
    if m:
        return int(m.group(1)) * 60.0 + float(m.group(2))
    return None


@dataclass
class RemoteRunOutcome:
    command: List[str]
    wall_time: Optional[float] = None
    output: str = ""
    pulled_files: List[Path] = field(default_factory=list)
    execution: dict = field(default_factory=dict)


class RemoteExecutor(ABC):
    """Runs a compiled module on a remote board and returns its outcome."""

    @abstractmethod
    def run(self) -> RemoteRunOutcome:
        """Execute the module on the board."""


class AstraSLExecutor(RemoteExecutor):
    """Run a compiled module on a remote board over SSH or ADB."""

    def __init__(
        self,
        target: RemoteTarget,
        vmfb_path,
        function_name: str,
        input_args: List[str],
        output_args: List[str],
        runtime_opts: List[str],
        *,
        remote_dir_name: Optional[str] = None,
        timeout: Optional[int] = None,
        logger: Optional[logging.Logger] = None,
        keep_remote_dir: bool = True,
    ):
        self.target = target
        self.vmfb_path = Path(vmfb_path)
        self.function_name = function_name
        self.input_args = list(input_args)
        self.output_args = list(output_args)
        self.runtime_opts = list(runtime_opts)
        self.timeout = timeout
        self._logger = logger or logging.getLogger("torq.lab.remote")
        self.keep_remote_dir = keep_remote_dir
        name = remote_dir_name or self.vmfb_path.stem
        self.remote_root = PurePosixPath("/tmp") / name

    @contextmanager
    def _stage(self, name: str):
        """Wrap a block of remote calls, reporting a transport failure as this named stage."""
        assert name in _STAGES, f"unknown remote stage {name!r}, expected one of {_STAGES}"
        try:
            yield
        except RemoteStageError:
            raise
        except Exception as exc:
            raise RemoteStageError(name, str(exc)) from exc

    def _preflight_text(self, runner) -> str:
        runner_source = self.target.stage_runner or self.target.remote_runner_path or "PATH"
        return (
            f"preflight: target={self.target.address}:{self.target.port} "
            f"transport={type(runner).__name__} runner={runner_source} "
            f"vmfb={self.vmfb_path} inputs={len(self.input_args)} "
            f"remote_dir={self.remote_root}"
        )

    def _rewrite_arg_with_remote_path(self, arg: str):
        if "@" not in arg:
            return arg, None, None
        prefix, path_str = arg.split("@", 1)
        local_path = Path(path_str.strip())
        remote_path = self.remote_root / local_path.name
        return f"{prefix}@{remote_path}", local_path, remote_path

    def _rewrite_runtime_opts(self, runner):
        output_files = {}
        output_dirs = {}
        remote_opts = []
        for opt in self.runtime_opts:
            rewritten = False
            for prefix, kind in _PATH_OPTIONS.items():
                if not opt.startswith(prefix + "="):
                    continue
                local_path = Path(opt.split("=", 1)[1].strip())
                remote_path = self.remote_root / local_path.name
                if kind == "input_dir":
                    runner.copy_files(str(local_path), str(self.remote_root), recursive=True, board_dst=True)
                elif kind == "output_dir":
                    runner.run_cmd(["mkdir", "-p", str(remote_path)])
                    output_dirs[str(remote_path)] = local_path
                elif kind == "output_file":
                    output_files[str(remote_path)] = local_path
                remote_opts.append(f"{prefix}={remote_path}")
                rewritten = True
                break
            if not rewritten:
                remote_opts.append(opt)
        return remote_opts, output_files, output_dirs

    def _build_invoke(self, runner) -> tuple:
        """Return (invocation-prefix, runner_path) after optionally staging the runner."""
        runner_path = self.target.remote_runner_path
        if self.target.stage_runner:
            runner_path = runner_path or str(self.remote_root / "torq-run-module")
            runner.run_cmd(["mkdir", "-p", str(PurePosixPath(runner_path).parent)])
            runner.copy_files(str(self.target.stage_runner), runner_path, board_dst=True)
            runner.run_cmd(["chmod", "+x", runner_path])
        if runner_path:
            return [runner_path], runner_path
        # Discover the runner via PATH after sourcing the board test environment.
        return [
            "IREE_RUN_MODULE=torq-run-module ; "
            "if [ -f /usr/local/bin/setup-test-environment ] ; "
            'then source /usr/local/bin/setup-test-environment ; fi ; "$IREE_RUN_MODULE"'
        ], None

    def _is_emulator(self, runner) -> bool:
        """Whether the board is emulated: ``torq-lab emulator start`` writes its version file into
        the guest. Only a profiling run checks, for its summary: the times of an emulated NPU are
        not NPU times."""
        if not any(opt.startswith("--torq_profile_host=") for opt in self.runtime_opts):
            return False
        from torq.lab.emulator import EMULATOR_VERSION_FILE

        output = runner.run_cmd(f"if [ -f {EMULATOR_VERSION_FILE} ]; then echo emulator; fi")
        return (output or "").strip() == "emulator"

    def run(self) -> RemoteRunOutcome:
        """Run the staged VMFB on the board, reporting a failure by named stage.

        A transport failure at any point is re-raised as a :class:`RemoteStageError`
        naming which of ``connect``/``stage-runner``/``stage-model``/``execute``/
        ``pull-results`` it happened at, instead of surfacing the raw
        scp/ssh/adb command as the primary diagnostic (that command is still in
        ``.detail`` for follow-up debugging). A compact preflight is logged
        before anything is transferred.
        """
        remote_root = str(self.remote_root)
        remote_model = str(self.remote_root / self.vmfb_path.name)

        with self._stage("connect"):
            runner = remote_command_runner_factory(
                self.target.address,
                int(self.timeout or 15),
                ssh_multiplex=True,
                ssh_port=self.target.port,
                ssh_private_key=self.target.private_key,
            )

        self._logger.info(self._preflight_text(runner))

        pulled: List[Path] = []
        with runner as r:
            with self._stage("connect"):
                r.run_cmd(["mkdir", "-p", remote_root])
                emulator = self._is_emulator(r)

            with self._stage("stage-runner"):
                invoke, runner_path = self._build_invoke(r)

            with self._stage("stage-model"):
                self._logger.info("Staging model to board: %s -> %s", self.vmfb_path, remote_root)
                r.copy_files(str(self.vmfb_path), remote_root, board_dst=True)

                remote_input_args: List[str] = []
                staged = set()
                for arg in self.input_args:
                    remote_arg, local_path, _ = self._rewrite_arg_with_remote_path(arg)
                    if local_path is not None and local_path not in staged:
                        r.copy_files(str(local_path), remote_root, board_dst=True)
                        staged.add(local_path)
                    remote_input_args.append(remote_arg)

                remote_opts, output_files, output_dirs = self._rewrite_runtime_opts(r)
                remote_output_args: List[str] = []
                for arg in self.output_args:
                    remote_arg, local_path, remote_path = self._rewrite_arg_with_remote_path(arg)
                    if local_path is not None and remote_path is not None:
                        output_files[str(remote_path)] = local_path
                    remote_output_args.append(remote_arg)

            with self._stage("execute"):
                cmd = [
                    *invoke,
                    f"--module={remote_model}",
                    f"--function={self.function_name}",
                    *remote_opts,
                    *remote_output_args,
                    *remote_input_args,
                ]
                # Measure wall time on the board itself, excluding SSH transport.
                script = (
                    shlex.join(cmd) if runner_path
                    else f"{invoke[0]} {shlex.join(cmd[1:])}"
                )
                timed_cmd = f"time {{ {script} ; }}"
                self._logger.info("Running remote: %s", script)
                output = r.run_cmd(timed_cmd)
                wall_time = parse_board_wall_time(output)

            with self._stage("pull-results"):
                for remote_path, local_path in output_files.items():
                    Path(local_path).parent.mkdir(parents=True, exist_ok=True)
                    r.copy_files(remote_path, str(local_path), board_dst=False)
                    pulled.append(Path(local_path))
                for remote_dir, local_dir in output_dirs.items():
                    Path(local_dir).parent.mkdir(parents=True, exist_ok=True)
                    r.copy_files(remote_dir, str(Path(local_dir).parent), recursive=True, board_dst=False)
                    pulled.append(Path(local_dir))

            if not self.keep_remote_dir:
                try:
                    r.run_cmd(["rm", "-rf", remote_root])
                except Exception as exc:
                    self._logger.warning("Could not remove remote scratch dir %s: %s", remote_root, exc)

        return RemoteRunOutcome(command=cmd, wall_time=wall_time, output=output or "", pulled_files=pulled,
                                execution={"emulator": True} if emulator else {})


def validate_remote_options(config, target: RemoteTarget | None, command: str = "run") -> None:
    """Validate unsupported modes without touching files, tools or hardware."""
    if target is None or not target.is_sr:
        return
    if command not in ("run", "verify"):
        raise LabError("SR supports run/verify only; profiling and compilation are not supported")
    if Path(config.model_path).suffix != ".vmfb":
        raise LabError("SR run/verify requires a precompiled SR-compatible .vmfb")
    if config.profile_runtime or config.runtime_options or config.run_tool:
        raise LabError("SR does not support runtime profiling, torq-run-module options or run_tool")
    if config.runtime_hw_type != "sim":
        raise LabError("SR is selected by remote.sr, not runtime_hw_type; omit --runtime-hw-type")


# Runs with the bridge's Python in both modes; never interprets paths as shell/Tcl.
_HOST_FILES = """
import shutil
import sys
from pathlib import Path

action, root, name = sys.argv[1:4]
root = Path(root)
if action == "check" and root.is_symlink():
    raise ValueError("SR workspace must not be a symlink")
root = root.resolve()
path = root / name
if action == "preflight":
    if not (root / "hosttool" / name).is_file():
        raise ValueError("torq-cli JTAG configuration not found in hosttool/")
elif action in ("create", "remove"):
    import re
    if not re.fullmatch(r"sr-[0-9a-f]{32}", name) or path.parent != root:
        raise ValueError("Invalid owned SR workspace")
    if action == "create":
        root.mkdir(parents=True, exist_ok=True)
        path.mkdir()
    else:
        if path.is_symlink() or path.resolve().parent != root:
            raise ValueError("Refusing to remove unowned SR workspace")
        shutil.rmtree(path)
elif action == "check":
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("Result path escapes SR workspace")
    resolved = path.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ValueError("Result path escapes SR workspace or is not a file")
    size, limit = int(sys.argv[4]), int(sys.argv[5])
    actual = resolved.stat().st_size
    if (size >= 0 and actual != size) or actual > limit:
        raise ValueError("Unexpected SR result file size")
    if len(sys.argv) > 6:
        import hashlib
        digest = hashlib.sha256()
        with resolved.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != sys.argv[6]:
            raise ValueError("SR staged file SHA-256 mismatch")
else:
    raise ValueError("Unknown SR workspace operation")
"""


class SrPoolError(LabError):
    def __init__(self, code: str, message: str):
        self.code = code
        super().__init__(message)


def validate_sr_pool(data: dict) -> dict:
    if (
        type(data.get("schema_version")) is not int or data["schema_version"] != 1
        or not isinstance(data.get("hosts"), list) or not data["hosts"]
    ):
        raise LabError("board pool requires schema_version=1 and a nonempty hosts list")
    if set(data) - {"schema_version", "hosts", "profile"}:
        raise LabError("unknown board pool configuration fields")
    profile = data.get("profile", {})
    if not isinstance(profile, dict) or set(profile) - {"vid", "pid", "console_interface"}:
        raise LabError("invalid board pool USB profile")
    profile = {"vid": "0403", "pid": "6011", "console_interface": 3, **profile}
    for key in ("vid", "pid"):
        value = profile[key]
        if not isinstance(value, str) or len(value) != 4 or any(c not in "0123456789abcdefABCDEF" for c in value):
            raise LabError(f"profile.{key} must be a four-digit USB hexadecimal ID")
        profile[key] = value.lower()
    if type(profile["console_interface"]) is not int or not 0 <= profile["console_interface"] <= 255:
        raise LabError("profile.console_interface must be a USB interface number")
    hosts = []
    addresses = set()
    for raw in data["hosts"]:
        if not isinstance(raw, dict) or set(raw) - {"address", "port", "private_key", "sr"}:
            raise LabError("each pool host requires address and sr bridge configuration")
        settings = raw.get("sr")
        if not isinstance(settings, dict):
            raise LabError("each pool host requires sr bridge configuration")
        target = RemoteTarget.from_dict({
            **raw, "sr": {"console_com": 0, **settings},
        })
        endpoint = (target.address, target.port)
        if endpoint in addresses:
            raise LabError("duplicate host endpoint in board pool")
        addresses.add(endpoint)
        hosts.append({
            "address": target.address, "port": target.port, "private_key": target.private_key,
            "sr": target.sr.to_dict(),
        })
    return {"schema_version": 1, "hosts": hosts, "profile": profile}


class LocalCommandRunner:
    """Runs SR bridge commands on this Linux host, with the SSHCommandRunner interface."""

    def run_cmd(
        self, argv: list[str], *, timeout: float, combine_stderr: bool = True,
        input_text: str | None = None,
    ) -> str:
        with subprocess.Popen(
            argv, stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT if combine_stderr else subprocess.PIPE,
            text=True, start_new_session=True,
            stdin=subprocess.PIPE if input_text is not None else None,
        ) as process:
            try:
                output, error = process.communicate(input=input_text, timeout=timeout)
            except (subprocess.TimeoutExpired, KeyboardInterrupt) as exc:
                try:
                    os.killpg(process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass  # The process may exit between the timeout and signal.
                try:
                    output, error = process.communicate(timeout=10)
                except subprocess.TimeoutExpired:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
                    output, error = process.communicate()
                if isinstance(exc, KeyboardInterrupt):
                    raise
                raise RemoteCommandError(
                    shlex.join(argv), f"Timed out after {timeout}s\n{output}{error or ''}",
                ) from exc
            if process.returncode:
                raise RemoteCommandError(
                    shlex.join(argv), f"exit {process.returncode}\n{output}{error or ''}",
                    stdout=output,
                )
            if error:
                logger.warning("%s", error.rstrip())
            return output

    def copy_files(
        self, src: str, dst: str, *, board_dst: bool = False, timeout: float | None = None,
    ) -> None:
        shutil.copyfile(src, dst)

    def close(self) -> None:
        pass


SrCommandRunner = SSHCommandRunner | LocalCommandRunner


def _make_sr_runner(target: RemoteTarget, timeout: float) -> SrCommandRunner:
    config = target.sr
    if config.host_transport == "ssh":
        known_hosts = os.environ.get("TORQ_ASTRA_SR_KNOWN_HOSTS")
        if known_hosts and not Path(known_hosts).is_file():
            raise LabError(f"SR known-hosts file does not exist: {known_hosts}")
        # SR helper commands are routine; only warnings and errors are shown
        sr_logger = logging.getLogger("torq.lab.remote.sr")
        sr_logger.setLevel(logging.WARNING)
        return SSHCommandRunner(
            target.address, timeout=min(timeout, 60), multiplex=False, keep_alive=60,
            port=target.port, private_key=target.private_key,
            known_hosts=known_hosts, logger=sr_logger,
        )
    if not sys.platform.startswith("linux"):
        raise LabError("local SR execution requires Linux")
    return LocalCommandRunner()


def _digest(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _tensor_bytes(spec: io.TensorType) -> int:
    if any(type(dim) is not int or dim < 0 for dim in spec.shape):
        raise LabError("SR requires static nonnegative tensor dimensions")
    if spec.fmt == "i1" or sys.byteorder != "little":
        raise LabError("SR requires byte-addressable little-endian tensor data")
    return math.prod(spec.shape) * io.get_dtype(spec.fmt).itemsize


class AstraSRExecutor(RemoteExecutor):
    """Run a compiled module through torq-cli on a local or SSH Linux host."""

    def __init__(
        self, target: RemoteTarget, vmfb_path: Path, function: str,
        input_paths: list[Path], output_paths: list[Path], spec: io.MlirIoSpec | None,
        *, artifacts_dir: Path, timeout: int | None = None,
        lease: dict | None = None,
        runner: SrCommandRunner | None = None,
    ):
        self.target = target
        if target.sr is None:
            raise LabError("missing SR configuration")
        self.config = target.sr
        self.vmfb = Path(vmfb_path)
        self.function = function
        self.input_paths = [Path(p) for p in input_paths]
        self.output_paths = [Path(p) for p in output_paths]
        self.spec = spec
        self.timeout = timeout if timeout is not None else 300
        self.lease = lease
        self.runner = runner
        self.before_publish = None
        self.request_id = uuid4().hex
        self.workspace_name = f"sr-{self.request_id}"
        self.workspace = str(PurePosixPath(self.config.workspace_root) / self.workspace_name)
        self.artifacts_dir = Path(artifacts_dir) / self.workspace_name

    @contextmanager
    def _stage(self, stage: str):
        try:
            yield
        except Exception as exc:
            raise RemoteStageError(
                stage, f"{self.target.description} request={self.request_id} "
                f"workspace={self.workspace} artifacts={self.artifacts_dir}: {exc}",
            ) from exc

    def _validate(self) -> tuple[list[int], list[int]]:
        if type(self.timeout) is not int or self.timeout <= 0:
            raise LabError("SR timeout must be a positive number of seconds")
        if not self.vmfb.is_file() or self.vmfb.suffix != ".vmfb" or not self.vmfb.stat().st_size:
            raise LabError("SR requires an existing nonempty, SR-compatible .vmfb")
        if self.spec is None or not self.spec.outputs:
            raise LabError("SR requires static input and output tensor specs")
        if len(self.input_paths) != len(self.spec.inputs) or len(self.output_paths) != len(self.spec.outputs):
            raise LabError("SR input/output counts do not match tensor specs")
        if len(set(self.output_paths)) != len(self.output_paths):
            raise LabError("SR output paths must be unique")
        inputs = [_tensor_bytes(s) for s in self.spec.inputs]
        outputs = [_tensor_bytes(s) for s in self.spec.outputs]
        for path, size in zip(self.input_paths, inputs):
            if not path.is_file() or path.stat().st_size != size:
                raise LabError(f"SR input {path} must contain exactly {size} bytes")
        return inputs, outputs

    def _cmd(
        self, argv: list[str], *, combine_stderr: bool = True, timeout: float | None = None,
        input_text: str | None = None,
    ) -> str:
        options = {"input_text": input_text} if input_text is not None else {}
        return self.runner.run_cmd(
            argv, combine_stderr=combine_stderr,
            timeout=timeout or min(self.timeout, 60), **options,
        ) or ""

    def _files(self, action: str, root: str, name: str, *args: str) -> None:
        self._cmd([self.config.python, "-c", _HOST_FILES, action, root, name, *args])

    def _copy(self, source: str, destination: str, *, to_host: bool) -> None:
        self.runner.copy_files(source, destination, board_dst=to_host, timeout=self.timeout)

    def _fetch(self, relative: str, destination: Path, size: int = -1) -> None:
        path = PurePosixPath(relative)
        if path.is_absolute() or ".." in path.parts or not path.parts:
            raise LabError("result path escapes SR workspace")
        self._files("check", self.workspace, relative, str(size), str(size if size >= 0 else 1024 * 1024))
        self._copy(str(PurePosixPath(self.workspace) / path), str(destination), to_host=False)

    def _result(self, result: dict, input_sizes: list[int], output_sizes: list[int]) -> list[dict]:
        if (
            not isinstance(result, dict) or type(result.get("schema_version")) is not int
            or result["schema_version"] != 1 or result.get("request_id") != self.request_id
            or result.get("status") != "ok"
        ):
            raise LabError("invalid SR result version, request ID or status")
        for kind, sizes in (("inputs", input_sizes), ("outputs", output_sizes)):
            entries = result.get(kind)
            if not isinstance(entries, list) or len(entries) != len(sizes):
                raise LabError(f"SR result {kind} count does not match tensor specs")
            for idx, (entry, size) in enumerate(zip(entries, sizes)):
                if (
                    not isinstance(entry, dict) or type(entry.get("index")) is not int
                    or entry["index"] != idx or type(entry.get("bytes")) is not int
                    or entry["bytes"] != size
                ):
                    raise LabError(f"SR result {kind}[{idx}] index or byte count mismatch")
        for entry in result["outputs"]:
            if (
                not isinstance(entry.get("path"), str)
                or not isinstance(entry.get("sha256"), str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["sha256"])
            ):
                raise LabError("SR result output requires a path and SHA-256 digest")
        if len({e["path"] for e in result["outputs"]}) != len(output_sizes):
            raise LabError("SR result contains duplicate output paths")
        return result["outputs"]

    def _publish_outputs(self, pending: list[Path]) -> None:
        backups = {}
        published = []
        current = None
        try:
            for source, destination in zip(pending, self.output_paths):
                current = destination
                destination.parent.mkdir(parents=True, exist_ok=True)
                backup = None
                if destination.exists():
                    descriptor, backup_name = tempfile.mkstemp(
                        prefix=f".{destination.name}.backup-", dir=destination.parent,
                    )
                    os.close(descriptor)
                    os.unlink(backup_name)
                    backup = Path(backup_name)
                    os.replace(destination, backup)
                backups[destination] = backup
                os.replace(source, destination)
                published.append(destination)
        except OSError as publish_error:
            rollback_errors = []
            if current is not None and current not in published:
                backup = backups.get(current)
                if backup is not None and backup.exists():
                    try:
                        os.replace(backup, current)
                    except OSError as exc:
                        rollback_errors.append(str(exc))
            for destination in reversed(published):
                try:
                    destination.unlink(missing_ok=True)
                    backup = backups[destination]
                    if backup is not None and backup.exists():
                        os.replace(backup, destination)
                except OSError as exc:
                    rollback_errors.append(str(exc))
            if rollback_errors:
                raise LabError(
                    f"SR output publication failed ({publish_error}); rollback also failed: "
                    + "; ".join(rollback_errors)
                ) from publish_error
            raise
        for backup in backups.values():
            if backup is not None:
                try:
                    backup.unlink(missing_ok=True)
                except OSError as exc:
                    logger.warning("Could not remove SR output backup %s: %s", backup, exc)

    def run(self) -> RemoteRunOutcome:
        with self._stage("validate"):
            input_sizes, output_sizes = self._validate()
            self.artifacts_dir.mkdir(parents=True, exist_ok=False)
        with self._stage("connect"):
            self.runner = self.runner or _make_sr_runner(self.target, self.timeout)
        cli = ["env", f"TORQ_CLI_ROOT={self.config.assets_root}", self.config.torq_cli]
        with self._stage("preflight"):
            try:
                capabilities = json.loads(self._cmd([*cli, "--automation-version"], combine_stderr=False))
            except (RemoteCommandError, ValueError) as exc:
                raise LabError(f"torq-cli automation contract v1 is required; update the bridge CLI: {exc}") from exc
            if (
                not isinstance(capabilities, dict)
                or type(capabilities.get("schema_version")) is not int
                or capabilities["schema_version"] != 1
                or capabilities.get("default_function") != self.function
                or type(capabilities.get("max_outputs")) is not int
                or capabilities["max_outputs"] < len(output_sizes)
            ):
                raise LabError(
                    "torq-cli automation contract v1 with the requested default function "
                    "and output count is required; update the bridge CLI"
                )
            if self.lease is not None and capabilities.get("board_pool_version") != 1:
                raise LabError("torq-cli board-pool protocol v1 is required; update the bridge CLI")
            if capabilities.get("data_transport_version") != 1:
                raise LabError("torq-cli USB CDC-only transfer v1 is required; update the bridge CLI")
            self._files("preflight", self.config.assets_root, self.config.jtag_cfg)
        with self._stage("stage-model"):
            self._files("create", self.config.workspace_root, self.workspace_name)
            staged = [(self.vmfb, "model.vmfb")] + [
                (path, f"input_{idx}.bin") for idx, path in enumerate(self.input_paths)
            ]
            provenance = []
            for path, name in staged:
                size, digest = path.stat().st_size, _digest(path)
                self._copy(str(path.resolve()), f"{self.workspace}/{name}", to_host=True)
                self._files("check", self.workspace, name, str(size), str(size), digest)
                provenance.append({"path": name, "bytes": size, "sha256": digest})
            (self.artifacts_dir / "staged.json").write_text(json.dumps(provenance, indent=2))

        command = [
            *cli, "--console-com", str(self.config.console_com),
            "--jtag-cfg", self.config.jtag_cfg, "--work-dir", self.workspace,
            "--model", f"{self.workspace}/model.vmfb",
            "--output-dir", f"{self.workspace}/outputs",
            "--result-json", f"{self.workspace}/result.json", "--request-id", self.request_id,
            "--lock-file", self.config.lock_file, "--timeout", str(self.timeout),
        ]
        for idx in range(len(self.input_paths)):
            command.extend(["--input", f"{self.workspace}/input_{idx}.bin"])
        if self.lease is not None:
            command.append("--pool-lease-stdin")
        (self.artifacts_dir / "command.json").write_text(json.dumps(command, indent=2))
        logger.info("Running SR request %s on %s workspace=%s", self.request_id, self.target.description, self.workspace)
        try:
            with self._stage("execute"):
                options = {"input_text": json.dumps({"lease": self.lease})} if self.lease else {}
                output = self._cmd(command, timeout=self.timeout + 10, **options)
        except RemoteStageError as exc:
            (self.artifacts_dir / "cli.log").write_text(str(exc))
            try:
                self._fetch("result.json", self.artifacts_dir / "result.json")
            except (OSError, LabError, RemoteCommandError) as fetch_error:
                logger.warning("Could not retrieve SR failure result: %s", fetch_error)
            if self.lease is not None:
                failure_path = self.artifacts_dir / "result.json"
                if failure_path.exists():
                    try:
                        failure = json.loads(failure_path.read_text())
                    except (OSError, ValueError) as result_error:
                        logger.warning("Ignoring unreadable SR failure result: %s", result_error)
                    else:
                        if (
                            isinstance(failure, dict)
                            and failure.get("request_id") == self.request_id
                            and failure.get("board_id") == self.lease["board"]["board_id"]
                            and failure.get("error_code") == "board_disconnected"
                        ):

                            raise SrPoolError("board_disconnected", str(exc)) from exc
            raise
        (self.artifacts_dir / "cli.log").write_text(output)
        with self._stage("pull-results"):
            self._fetch("result.json", self.artifacts_dir / "result.json")
        with self._stage("validate-results"):
            result = json.loads((self.artifacts_dir / "result.json").read_text())
            entries = self._result(result, input_sizes, output_sizes)
            if self.lease is not None and (
                result.get("board_id") != self.lease["board"]["board_id"]
                or result.get("incarnation") != self.lease["board"]["incarnation"]
            ):
                raise LabError("SR result does not match the acquired board/connection")
        with tempfile.TemporaryDirectory(prefix="sr-results-", dir=self.artifacts_dir) as temporary:
            pending = []
            for idx, entry in enumerate(entries):
                path = Path(temporary) / f"output_{idx}.bin"
                with self._stage("pull-results"):
                    self._fetch(entry["path"], path, output_sizes[idx])
                with self._stage("validate-results"):
                    if path.stat().st_size != output_sizes[idx] or _digest(path) != entry["sha256"]:
                        raise LabError(f"SR output {idx} byte count or SHA-256 mismatch")
                pending.append(path)
            with self._stage("pull-results"):
                if self.before_publish is not None:
                    self.before_publish()
                self._publish_outputs(pending)
        try:
            self._files("remove", self.config.workspace_root, self.workspace_name)
        except (OSError, RemoteCommandError) as exc:
            logger.warning("Could not remove SR workspace %s: %s", self.workspace, exc)
        return RemoteRunOutcome(
            command=command, output=output, pulled_files=self.output_paths,
            execution={
                "backend": "sr-cli",
                "bridge": self.target.address,
                "host_transport": self.config.host_transport, "request_id": self.request_id,
                "workspace": self.workspace, "artifacts_dir": str(self.artifacts_dir),
                "result": result,
            },
        )


def get_executor(
    target: RemoteTarget, vmfb_path, function: str, *, timeout: int | None = None,
    input_args: list[str] = (), output_args: list[str] = (), runtime_opts: list[str] = (),
    input_paths: list[Path] = (), output_paths: list[Path] = (), spec: io.MlirIoSpec | None = None,
    artifacts_dir: Path | None = None, lease: dict | None = None,
    runner: SrCommandRunner | None = None,
) -> RemoteExecutor:
    """Return the executor for ``target``: SR uses the path/spec arguments, SL the CLI argument lists."""
    if target.is_sr:
        if artifacts_dir is None:
            raise LabError("SR execution requires an artifacts directory")
        return AstraSRExecutor(
            target, vmfb_path, function, list(input_paths), list(output_paths), spec,
            artifacts_dir=artifacts_dir, timeout=timeout, lease=lease, runner=runner,
        )
    return AstraSLExecutor(
        target, vmfb_path, function, list(input_args), list(output_args), list(runtime_opts), timeout=timeout,
    )
