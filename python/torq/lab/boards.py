"""Manage Jenkins, local ADB, and SR board allocation for Torq workflows.

Jenkins and ADB backends use the ``BoardsControl`` interface. ``SrBoardsControl``
is the ``sr-cli`` backend: it leases boards from pools attached to Linux hosts, one lease per
use, so it has its own interface instead of the control-file one.

The Jenkins CLI stores allocation state in a JSON control file so long-running
flows can be split across commands:

- `acquire`: create a new allocation or attach to an existing Jenkins build.
- `wait`: poll Jenkins until the allocated boards publish their IP addresses.
- `connect`: SSH to one of the allocated boards.
- `release`: mark the Jenkins input step as complete and clean up local state.
- `list-queue`: show queued, running, and completed builds for the board job.

Environment:
- `JENKINS_USER`: Jenkins username used for API requests.
- `JENKINS_API_TOKEN`: Jenkins API token paired with `JENKINS_USER`.
"""

import base64
from email import parser
import uuid
import subprocess
import tempfile
import argparse
import logging
import math
import os
import shlex
import time
import json
import shutil
import sys
import fcntl
import tarfile
from abc import ABC, abstractmethod
from contextlib import contextmanager

from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urlparse
from urllib.request import HTTPRedirectHandler, Request, build_opener

from torq.lab import LabError, _download_artifact
from torq.lab.pipeline.remote import (
    RemoteCommandError, RemoteCommandRunner, RemoteTarget, SrPoolError, validate_sr_pool,
    _make_sr_runner, remote_command_runner_factory,
)


BOARD_USER = "root"

# seconds between two looks for a free board, when all are in use (a look is a lock of the control
# file: cheap, and a freed board doesn't stay idle)
BOARD_POLL_INTERVAL = 0.5


class _JenkinsRedirectHandler(HTTPRedirectHandler):
    def __init__(self, allow_redirects):
        self.allow_redirects = allow_redirects

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        if not self.allow_redirects:
            return None
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            source, target = urlparse(req.full_url), urlparse(newurl)
            if (source.scheme, source.netloc) == (target.scheme, target.netloc):
                authorization = req.get_header("Authorization")
                if authorization:
                    redirected.add_unredirected_header("Authorization", authorization)
        return redirected


def _jenkins_request(method, url, *, auth, data=None, params=None, allow_redirects=True):
    if params:
        url += ("&" if "?" in url else "?") + urlencode(params)
    body = urlencode(data).encode("utf-8") if data is not None else None
    request = Request(url, data=body, method=method)
    credentials = base64.b64encode(f"{auth[0]}:{auth[1]}".encode("latin-1")).decode("ascii")
    request.add_unredirected_header("Authorization", f"Basic {credentials}")
    opener = build_opener(_JenkinsRedirectHandler(allow_redirects))
    try:
        response = opener.open(request)
    except HTTPError as exc:
        # Callers handle HTTP statuses, including intentional non-followed redirects.
        response = exc
    except URLError as exc:
        raise RuntimeError(f"Failed to reach {url}: {exc.reason}") from exc
    with response:
        text = response.read().decode(response.headers.get_content_charset() or "utf-8", errors="replace")
        return response.status, response.headers, text


class BuildFailedException(Exception):
    pass


class BoardsControl(ABC):

    backend_name = "unknown"

    def __init__(self, control_file: str | None):
        self.control_file = control_file

    def _read_control_data_locked(self, file_obj):
        file_obj.seek(0)
        raw = file_obj.read().strip()
        if not raw:
            return {}
        return json.loads(raw)

    def _write_control_data_locked(self, file_obj, data):
        file_obj.seek(0)
        file_obj.truncate()
        json.dump(data, file_obj)
        file_obj.flush()
        os.fsync(file_obj.fileno())

    def _require_control_file(self):
        if not self.control_file:
            raise Exception("A control file is required for this operation")

    def _initialize_control_data(self, data):
        data["backend"] = self.backend_name
        return data

    @property
    def remote_runner_path(self):
        """
        Returns the path where the torq-run-module binary is expected to be on the board, this is where the setup_board method will copy it to.
        """

        return "/tmp/torq-run-module"

    def get_remote_address(self, board_user, board_id):
        if board_user:
            return f"{board_user}@{board_id}"
        return board_id

    def get_any_board(self):
        """
        Get the IP of an available board and mark it locked, wait until a board is available if all are locked.

        This works even if multiple programs are using the same control file
        """

        self.wait_boards_ready()

        waiting = False
        while True:
            with open(self.control_file, "a+") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                data = self._read_control_data_locked(f)

                if not data.get("board_ips"):
                    raise Exception("Boards are not ready yet: missing board IPs in control file")

                for i, (ip, locked) in enumerate(zip(data["board_ips"], data["board_locks"])):
                    if not locked:
                        data["board_locks"][i] = True
                        self._write_control_data_locked(f, data)
                        return data.get("board_user", BOARD_USER), ip, data.get("board_private_key_path")

            if not waiting:
                print("All boards are currently in use, waiting for a board to be available...")
                waiting = True
            time.sleep(BOARD_POLL_INTERVAL)

    def get_board(self, address):
        """
        Get mark the specified board as locked, wait until a board is available if it is already locked.

        This works even if multiple programs are using the same control file
        """

        self.wait_boards_ready()

        waiting = False
        while True:
            with open(self.control_file, "a+") as f:
                fcntl.flock(f, fcntl.LOCK_EX)
                data = self._read_control_data_locked(f)

                if not data.get("board_ips"):
                    raise Exception("Boards are not ready yet: missing board IPs in control file")

                for i, (ip, locked) in enumerate(zip(data["board_ips"], data["board_locks"])):
                    if address == ip and not locked:
                        data["board_locks"][i] = True
                        self._write_control_data_locked(f, data)
                        return data.get("board_user", BOARD_USER), ip, data.get("board_private_key_path")

            if not waiting:
                print("Board is currently in use, waiting for a board to be available...")
                waiting = True
            time.sleep(BOARD_POLL_INTERVAL)

    def board(self, address=None):
        """
        Context manager that acquires a board on entry and releases it on exit.

        Usage::

            with control.board() as (user, ip, private_key):
                # use the board at `ip` and `user` with the given `private_key` for SSH access
        """
        from contextlib import contextmanager

        @contextmanager
        def _board_ctx():
            if address is not None:
                user, ip, private_key = self.get_board(address)
            else:
                user, ip, private_key = self.get_any_board()

            try:
                yield user, ip, private_key
            finally:
                self.put_board(ip)

        return _board_ctx()

    def put_board(self, ip):
        """
        Mark a previously acquired board as available again.
        """

        with open(self.control_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            data = self._read_control_data_locked(f)

            try:
                idx = data["board_ips"].index(ip)
            except ValueError:
                raise Exception(f"Board IP {ip} not found in control file")

            if not data["board_locks"][idx]:
                raise Exception(f"Board IP {ip} is not currently locked")

            data["board_locks"][idx] = False
            self._write_control_data_locked(f, data)

    @staticmethod
    def _validate_setup_inputs(
        local_runner_path,
        local_ko_path,
        local_runtime_wheel_path,
        remote_venv_path,
    ):
        if local_runtime_wheel_path is None and remote_venv_path is not None:
            raise ValueError("remote_venv_path requires local_runtime_wheel_path")
        if local_runtime_wheel_path is not None and (
            not remote_venv_path or not str(remote_venv_path).strip()
        ):
            raise ValueError("remote_venv_path is required when installing a runtime wheel")
        if not any((local_runner_path, local_ko_path, local_runtime_wheel_path)):
            raise ValueError("At least one runtime runner, kernel module, or runtime wheel is required")
        if local_runner_path is not None and not Path(local_runner_path).is_file():
            raise FileNotFoundError(f"Local runner binary not found at {local_runner_path}")
        if local_ko_path is not None and not Path(local_ko_path).is_file():
            raise FileNotFoundError(f"Local kernel module not found at {local_ko_path}")
        if local_runtime_wheel_path is not None:
            wheel = Path(local_runtime_wheel_path)
            if not wheel.is_file() or not wheel.stat().st_size:
                raise FileNotFoundError(
                    f"Local runtime wheel is missing or empty at {local_runtime_wheel_path}"
                )

    @staticmethod
    def _setup_command(runner, command, command_results, continue_on_error):
        if command_results is None:
            runner.run_cmd(command)
            return

        result = runner.run_cmd_result(command)
        command_results.append(result)
        if result.returncode and not continue_on_error:
            command = result.args if isinstance(result.args, str) else shlex.join(result.args)
            raise RemoteCommandError(
                command,
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )

    @staticmethod
    def _setup_copy(
        runner,
        local_path,
        remote_path,
        command_results,
        continue_on_error,
    ):
        if command_results is None:
            runner.copy_files(
                str(local_path), remote_path, board_dst=True, verbose=True,
            )
            return

        result = runner.copy_files(
            str(local_path),
            remote_path,
            board_dst=True,
            verbose=True,
            check=False,
        )
        command_results.append(result)
        if result.returncode and not continue_on_error:
            command = result.args if isinstance(result.args, str) else shlex.join(result.args)
            raise RemoteCommandError(
                command,
                f"stdout:\n{result.stdout}\nstderr:\n{result.stderr}",
            )

    @staticmethod
    def _install_kernel_module(
        runner,
        local_ko_path,
        remote_ko_path="/tmp/syna_npu.ko",
        command_results=None,
        continue_on_error=False,
    ):
        print(f"Copying kernel module from {local_ko_path}...")
        BoardsControl._setup_command(
            runner, "rmmod syna_npu 2>/dev/null || true",
            command_results, continue_on_error,
        )
        BoardsControl._setup_copy(
            runner, local_ko_path, remote_ko_path,
            command_results, continue_on_error,
        )
        BoardsControl._setup_command(
            runner, f"insmod {shlex.quote(remote_ko_path)}",
            command_results, continue_on_error,
        )
        BoardsControl._setup_command(
            runner, "grep -qE '^syna_npu[[:space:]]' /proc/modules",
            command_results, continue_on_error,
        )

    @staticmethod
    def _install_runtime_wheel(
        runner,
        local_runtime_wheel_path,
        remote_venv_path,
        command_results=None,
        continue_on_error=False,
    ):
        wheel_name = Path(local_runtime_wheel_path).name
        remote_wheel_path = f"/tmp/{wheel_name}"
        remote_python = f"{str(remote_venv_path).rstrip('/')}/bin/python"
        python_command = shlex.quote(remote_python)
        wheel_command = shlex.quote(remote_wheel_path)

        print(f"Copying torq-runtime wheel from {local_runtime_wheel_path}...")
        BoardsControl._setup_copy(
            runner,
            local_runtime_wheel_path,
            remote_wheel_path,
            command_results,
            continue_on_error,
        )
        BoardsControl._setup_command(
            runner,
            f"{python_command} -m pip install --force-reinstall --no-deps "
            f"{wheel_command}",
            command_results,
            continue_on_error,
        )
        BoardsControl._setup_command(
            runner,
            f"{python_command} -m pip show torq-runtime",
            command_results,
            continue_on_error,
        )
        import_check = 'import torq.runtime; print("torq.runtime import OK")'
        BoardsControl._setup_command(
            runner,
            f"{python_command} -c {shlex.quote(import_check)}",
            command_results,
            continue_on_error,
        )

    def setup_board(
        self,
        ip,
        local_runner_path=None,
        local_ko_path=None,
        *,
        local_runtime_wheel_path=None,
        remote_venv_path=None,
        remote_ko_path="/tmp/syna_npu.ko",
        runner: RemoteCommandRunner | None = None,
        command_results: list[subprocess.CompletedProcess[str]] | None = None,
        continue_on_error: bool = False,
    ):
        """
        Install supplied runtime artifacts on one board.

        ``local_runner_path`` stages the runtime runner, ``local_ko_path``
        replaces the kernel module, and ``local_runtime_wheel_path`` installs
        a torq-runtime wheel into ``remote_venv_path``. ``remote_ko_path``
        selects where the kernel module is staged. With no supplied runner,
        the board is locked during setup and its software is returned when
        available.

        If ``runner`` is supplied, the caller owns the board lease and runner
        lifecycle; this method does not acquire another lock or close the
        runner. When ``command_results`` is supplied, it receives the
        structured result of each setup command and transfer. In this mode
        the method returns ``None``. ``continue_on_error`` only applies when
        command results are being collected.
        """

        print(f"Setting up board at {ip}...")
        self._validate_setup_inputs(
            local_runner_path,
            local_ko_path,
            local_runtime_wheel_path,
            remote_venv_path,
        )

        if runner is not None:
            self._setup_board_artifacts(
                runner,
                local_runner_path,
                local_ko_path,
                local_runtime_wheel_path,
                remote_venv_path,
                remote_ko_path,
                command_results,
                continue_on_error,
            )
            return None

        with self.board(ip) as (board_user, board_ip, private_key_path):
            with remote_command_runner_factory(
                self.get_remote_address(board_user, board_ip),
                timeout=5 * 60,
                ssh_multiplex=True,
                ssh_port=22,
                ssh_private_key=private_key_path,
            ) as r:

                print("Checking board is alive...")
                self._setup_command(
                    r, "echo hello", command_results, continue_on_error,
                )

                self._setup_board_artifacts(
                    r,
                    local_runner_path,
                    local_ko_path,
                    local_runtime_wheel_path,
                    remote_venv_path,
                    remote_ko_path,
                    command_results,
                    continue_on_error,
                )

                software = self._read_board_software(r)

        print(f"Board at {board_ip} setup completed")
        return software

    def _setup_board_artifacts(
        self,
        runner,
        local_runner_path,
        local_ko_path,
        local_runtime_wheel_path,
        remote_venv_path,
        remote_ko_path,
        command_results,
        continue_on_error,
    ):
        if local_runner_path is not None:
            print(f"Copying torq-run-module from {local_runner_path}...")
            self._setup_copy(
                runner,
                local_runner_path,
                self.remote_runner_path,
                command_results,
                continue_on_error,
            )

        if local_ko_path is not None:
            self._install_kernel_module(
                runner,
                local_ko_path,
                remote_ko_path,
                command_results,
                continue_on_error,
            )
        else:
            print("No kernel module path provided, skipping kernel module installation")

        if local_runtime_wheel_path is not None:
            self._install_runtime_wheel(
                runner,
                local_runtime_wheel_path,
                remote_venv_path,
                command_results,
                continue_on_error,
            )
        else:
            print("No runtime wheel path provided, skipping wheel installation")

    def _read_board_software(self, runner):
        """
        What runs the tests on the board of *runner*: the emulator version that `torq-lab emulator
        start` wrote into the guest, the checksum of the runner and the build id of the loaded
        driver. None if the board isn't emulated or they can't be read.
        """
        from torq.lab.emulator import EMULATOR_VERSION_FILE

        try:
            return runner.run_cmd(f"cat {EMULATOR_VERSION_FILE} && md5sum {self.remote_runner_path} "
                                  f"/sys/module/syna_npu/notes/.note.gnu.build-id")
        except Exception as error:
            print(f"Cannot read the board software: {error}")
            return None

    def list_boards(self) -> list[str]:
        """
        Return the list of board IPs from the control file, or an empty list if the boards are not ready yet.
        """
        with open(self.control_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            data = self._read_control_data_locked(f)
            return data.get("board_ips", [])

    def setup_boards(
        self,
        local_runner_path=None,
        local_ko_path=None,
        *,
        local_runtime_wheel_path=None,
        remote_venv_path=None,
    ):
        """
        Install supplied runtime artifacts on all boards and record common
        board software information (see ``board_software``).
        """

        self._validate_setup_inputs(
            local_runner_path,
            local_ko_path,
            local_runtime_wheel_path,
            remote_venv_path,
        )
        self.wait_boards_ready()

        if local_runtime_wheel_path is None:
            found = {
                self.setup_board(ip, local_runner_path, local_ko_path)
                for ip in self.list_boards()
            }
        else:
            found = {
                self.setup_board(
                    ip,
                    local_runner_path,
                    local_ko_path,
                    local_runtime_wheel_path=local_runtime_wheel_path,
                    remote_venv_path=remote_venv_path,
                )
                for ip in self.list_boards()
            }
        software = found.pop() if len(found) == 1 else None
        if software is None:
            print("The board software is unknown or differs between boards: runs on these boards "
                  "are not shared through the test cache")

        with open(self.control_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            data = self._read_control_data_locked(f)
            data["board_software"] = software
            self._write_control_data_locked(f, data)

    def board_software(self):
        """
        What runs the tests on the boards, the same on every board (see _read_board_software), as
        setup_boards found it, when no test was running yet. None if it is unknown, differs between
        boards, or the boards weren't set up with setup_boards.
        """
        with open(self.control_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            return self._read_control_data_locked(f).get("board_software")

    def list_inventory(self):
        raise NotImplementedError(f"list is not supported for the {self.backend_name} backend")

    def renew_reservation(self, wait=False):
        raise NotImplementedError(f"renew is not supported for the {self.backend_name} backend")

    @abstractmethod
    def wait_boards_ready(self):
        pass

    @abstractmethod
    def is_active(self):
        pass

    @abstractmethod
    def release_boards(self, general_result="pass", reason="Boards no longer needed"):
        pass

    @abstractmethod
    def connect_to_board(self, board_user, board_id, private_key_path=None, verbose=False):
        pass


class JenkinsBoardsControl(BoardsControl):

    backend_name = "jenkins"

    def __init__(self, control_file: str):
        super().__init__(control_file)
        self.jenkins_url = os.environ.get("JENKINS_URL", "").rstrip("/")
        self.jenkins_job = os.environ.get("JENKINS_JOB", "")
        self.user = os.environ.get("JENKINS_USER", "")
        self.token = os.environ.get("JENKINS_API_TOKEN", "")

        if not self.jenkins_url or not self.user or not self.token:
            raise Exception("Missing Jenkins credentials in environment variables, please set JENKINS_URL, JENKINS_USER, and JENKINS_API_TOKEN")


    def load_keypair(self, private_key_path):
        """
        Load an existing SSH key pair from the given private key path. The public key is expected to be in the same directory with the same name but with .pub extension.
        """        

        with open(self.control_file, "a+") as f:

            fcntl.flock(f, fcntl.LOCK_EX)

            data = self._initialize_control_data(self._read_control_data_locked(f))

            if data.get("board_private_key_path") is not None:
                raise Exception(f"Control file already contains a private key path {data['board_private_key_path']}, cannot load new key pair")

            public_key_path = f"{private_key_path}.pub"

            if not os.path.exists(private_key_path):
                raise Exception(f"Private key not found at {private_key_path}")

            if not os.path.exists(public_key_path):
                raise Exception(f"Public key not found at {public_key_path}")

            with open(public_key_path, "r") as kf:
                board_public_key = kf.read()

            data["board_public_key"] = board_public_key
            data["board_private_key_path"] = private_key_path

            self._write_control_data_locked(f, data)

    def create_keypair(self):
        """
        Create an SSH key pair to be used for board creation and access. The public key will be sent to the Jenkins job that 
        creates the board, and the private key can be used to SSH into the board once it is created.
        """

        with open(self.control_file, "a+") as f:
            
            fcntl.flock(f, fcntl.LOCK_EX)

            data = self._initialize_control_data(self._read_control_data_locked(f))

            if data.get("board_private_key_path") is not None:
                raise Exception(f"Control file already contains a private key path {data['board_private_key_path']}, cannot create new key pair")

            board_tmp_key_path = tempfile.mkdtemp(prefix="key")

            board_private_key_path = f"{board_tmp_key_path}/id_ed25519"
            board_public_key_path = f"{board_tmp_key_path}/id_ed25519.pub"

            with open(os.devnull, "w") as devnull:
                subprocess.run(["ssh-keygen", "-t", "ed25519", "-f",  board_private_key_path, "-N", ""], stdout=devnull, stderr=devnull, check=True)
                
            with open(board_public_key_path, "r") as kf:
                board_public_key = kf.read()

            data["board_public_key"] = board_public_key
            data["board_private_key_path"] = board_private_key_path
            data["board_tmp_key_path"] = board_tmp_key_path
            
            self._write_control_data_locked(f, data)


    def create_boards(self, build_version, force=False, location=None):
        """
        Requests Jenkins to create a board with the given public key. The board creation will be queued.
        """

        if location is None:
            location = os.environ.get("TORQ_BENCH_LOCATION", "SJ")

        with open(self.control_file, "a+") as f:

            fcntl.flock(f, fcntl.LOCK_EX)

            data = self._initialize_control_data(self._read_control_data_locked(f))

            if data.get("board_public_key") is None:
                raise Exception("Missing board public key in control file, cannot create board")
            
            if data.get("queue_item_url") is not None:
                raise Exception(f"Control file already contains a queue item URL {data['queue_item_url']}, cannot create new board")
            
            if data.get("build_item_url") is not None:
                raise Exception(f"Control file already contains a build item URL {data['build_item_url']}, cannot create new board")

            trigger_url = f"{self.jenkins_url}/job/{self.jenkins_job}/buildWithParameters"

            data["board_uuid"] = uuid.uuid4().hex

            payload = {
                "UUID": data["board_uuid"],
                "PublicKey": data["board_public_key"],
                "ForceUpdate": str(force).lower(),
                "BuildVersion": build_version,
                "Location": location
                }

            status, headers, text = _jenkins_request("POST", trigger_url, data=payload, auth=(self.user, self.token))

            if status != 201:
                raise Exception(f"Failed to trigger board creation, status code: {status}, response: {text}")
        
            data["queue_item_url"] = headers["Location"]
            if not data["queue_item_url"]:
                raise RuntimeError("Board creation response is missing the queue Location header")

            print(f"Board creation triggered successfully, queue item URL: {data['queue_item_url']}")

            self._write_control_data_locked(f, data)


    def use_existing_build(self, board_build_id: int):

        with open(self.control_file, "a+") as f:

            fcntl.flock(f, fcntl.LOCK_EX)

            data = self._initialize_control_data(self._read_control_data_locked(f))

            if data.get("queue_item_url") is not None:
                raise Exception(f"Control file already contains a queue item URL {data['queue_item_url']}, cannot use existing build")
            
            if data.get("build_item_url") is not None:
                raise Exception(f"Control file already contains a build item URL {data['build_item_url']}, cannot use existing build")
            
            data["build_item_url"] = f"{self.jenkins_url}/job/{self.jenkins_job}/{board_build_id}/"
            
            self._write_control_data_locked(f, data)
    

    def _fetch_data(self, url):
        """
        Fetch some JSON data from Jenkins
        """
        status, _, text = _jenkins_request("GET", url, auth=(self.user, self.token))

        if status != 200:
            raise Exception(f"Failed to get data from {url}, status code: {status}, response: {text}")

        return json.loads(text)


    def _fetch_queue_item_status(self, queue_item_url):  
        """
        Fetch the status of a queue item from Jenkins.
        Queue items represent tasks that have been triggered but not yet started executing.
        """      
        return self._fetch_data(f"{queue_item_url}api/json")


    def _fetch_build_item_status(self, build_item_url):            
        """
        Fetch the status of a build item from Jenkins. 
        Build items represent tasks that are currently executing or have completed execution.
        Once a queue item starts executing, it becomes a build item and gets a build URL.
        Retry network failures up to three times, five seconds apart.
        """
        url = f"{build_item_url}api/json"
        for attempt in range(4):
            try:
                return self._fetch_data(url)
            except (OSError, RuntimeError) as exc:
                if isinstance(exc, RuntimeError) and not isinstance(exc.__cause__, URLError):
                    raise
                if attempt == 3:
                    raise
                logger.warning("Failed to fetch %s: %s; retry %d/3 in 5 seconds", url, exc, attempt + 1)
                time.sleep(5)


    def _fetch_ready_dut_file(self, build_item_url):
        """
        Fetch the readyDut.json file from Jenkins, which contains the IP addresses of the boards once they are ready.
        This file is expected to be an artifact of the build item.
        """
        data = self._fetch_build_item_status(build_item_url)
        
        if data.get("result") == "FAILURE":
            raise BuildFailedException(f"Board setup failed, build item at {build_item_url} has status FAILURE")

        for artifact in data.get("artifacts", []):
            if artifact["fileName"] == "readyDut.json":
                return self._fetch_data(f"{build_item_url}artifact/{artifact['relativePath']}")

        return None


    def wait_boards_ready(self):
        """
        Wait until the boards are ready by periodically checking the status of the queue item and 
        then the build item in Jenkins. Once the boards are ready, retrieve their IP addresses from
        the readyDut.json file that is generated as an artifact of the build item.
        """

        # wait until the boards item gets an executor assigned
        while True:
            with open(self.control_file, "a+") as f:

                fcntl.flock(f, fcntl.LOCK_EX)

                data = self._read_control_data_locked(f)

                if data.get("board_ips") is not None:
                    break
                
                if data.get("queue_item_url") is None:
                    break
                
                if data.get("build_item_url") is not None:
                    break

                status = self._fetch_queue_item_status(data["queue_item_url"])

                if "executable" in status:
                    print("Boards setup started")
                    data["build_item_url"] = status["executable"]["url"]                        
                    print(f"Build item URL: {data['build_item_url']}")

                    # write back the data in case we get interrupted (the queue item may expire before we are called again)
                    self._write_control_data_locked(f, data)
                    break
                    
                print("Boards setup not started yet: " + status.get("why", "N/A"))

            time.sleep(10)

        # wait until the build item generates the readyDut.json artifact with the board IPs, and write them to the control file
        while True:
            with open(self.control_file, "a+") as f:
                fcntl.flock(f, fcntl.LOCK_EX)

                data = self._read_control_data_locked(f)

                if data.get("board_ips") is not None:
                    break

                if data.get("build_item_url") is None:
                    raise Exception("Missing build item URL, cannot track board setup progress")

                ready_dut_file = self._fetch_ready_dut_file(data["build_item_url"])

                if ready_dut_file is not None:
                
                    print("Boards powered up and ready to receive connections")

                    data["board_ips"] = [dut["ip"] for dut in ready_dut_file]
                    data["board_locks"] = [ False for _ in data["board_ips"] ]
                                    
                    for dut in ready_dut_file:
                        print(f"Board {dut['hostname']} is ready with IP {dut['ip']}")

                    self._write_control_data_locked(f, data)
                    break

            print("Boards are being powered up and flashed if necessary...")
            time.sleep(15)

        if not self.is_active():
            raise BuildFailedException("Jenkins build is no longer active")


    def _release_boards(self, build_id, general_result, reason):
        url = f"{self.jenkins_url}/view/debug_jobs/job/{self.jenkins_job}/{build_id}/input/WaitForGithubPytest/submit"

        proceed_reason = json.dumps({"generalResult": general_result, "summary": reason})

        json_param = json.dumps({
            "parameter": [
                {"name": "PROCEED_REASON", "value": proceed_reason}
            ]
        })

        status, _, text = _jenkins_request("POST", url, data={"proceed": "Proceed", "json": json_param}, auth=(self.user, self.token))
        
        if status != 200:
            raise Exception(f"Failed to release board, status code: {status}, response: {text}")


    def force_release_build(self, build_id):
        """
        Forcefully continue a given build id, this can be used in case the control file has been lost.
        """

        self._release_boards(build_id, general_result="pass", reason="Manually forced")


    def _cancel_queue_item(self, queue_item_url):
        queue_id = queue_item_url.rstrip("/").split("/")[-1]
        status, _, text = _jenkins_request("POST", f"{self.jenkins_url}/queue/cancelItem", params={"id": queue_id},
                                          auth=(self.user, self.token), allow_redirects=False)

        # Jenkins typically returns 302 after a successful cancel
        if status not in (200, 201, 202, 204, 302):
            raise Exception(f"Failed to cancel queue item {queue_id}, status code: {status}, response: {text}")


    def _stop_build(self, build_item_url):
        status, _, text = _jenkins_request("POST", f"{build_item_url}stop", auth=(self.user, self.token), allow_redirects=False)

        if status not in (200, 201, 202, 204, 302):
            raise Exception(f"Failed to stop build {build_item_url}, status code: {status}, response: {text}")


    def release_boards(self, general_result="pass", reason="Boards no longer needed", ready_timeout=120):
        """
        Release the boards by sending a request to Jenkins. This will allow the boards to be reused for future requests.

        If the boards are not ready yet, the request is cancelled instead: a request still in the Jenkins
        queue is removed from it, and a build that doesn't reach the release step within *ready_timeout*
        seconds (boards still being set up) is stopped. Otherwise the request would keep the boards
        until it times out, and block the requests queued after it.

        WARNING: this will release the boards even if they are currently in use, any connection will be terminated.
        """

        with open(self.control_file, "a+") as f:

            fcntl.flock(f, fcntl.LOCK_EX)

            data = self._read_control_data_locked(f)

            try:
                build_item_url = data.get("build_item_url")

                # the request may have started since we last checked
                if build_item_url is None and data.get("queue_item_url") is not None:
                    status = self._fetch_queue_item_status(data["queue_item_url"])
                    if "executable" in status:
                        build_item_url = status["executable"]["url"]
                    else:
                        self._cancel_queue_item(data["queue_item_url"])
                        print("Boards request was still queued, cancelled it")

                if build_item_url is not None:
                    self._release_build(build_item_url, general_result, reason, ready_timeout)

                elif data.get("queue_item_url") is None:
                    print("No build item URL found, cannot release boards")

            finally:
                if data.get("board_tmp_key_path"):
                    try:
                        shutil.rmtree(data["board_tmp_key_path"])  # clean up the temporary key pair
                    except Exception as e:
                        print(f"Failed to clean up temporary key pair at {data['board_tmp_key_path']}: {e}")

                self._write_control_data_locked(f, {})  # clear the control file data


    def _release_build(self, build_item_url, general_result, reason, ready_timeout):
        """
        Release the boards of a started build, or stop the build if it doesn't reach the release
        step (WaitForGithubPytest) within *ready_timeout* seconds.
        """

        build_id = build_item_url.rstrip("/").split("/")[-1]
        deadline = time.monotonic() + ready_timeout

        while True:
            try:
                if not self._fetch_build_item_status(build_item_url).get("inProgress", False):
                    print("Boards build is no longer running, nothing to release")
                    return
            except Exception as e:
                print(f"Failed to fetch build status, trying to release anyway: {e}")

            try:
                self._release_boards(build_id, general_result, reason)
                print("Board released successfully")
                return
            except Exception as e:
                # the release step is not reached yet while the boards are being set up
                if time.monotonic() >= deadline:
                    print(f"Boards build did not reach the release step in {ready_timeout} s ({e}), stopping it")
                    self._stop_build(build_item_url)
                    print("Boards build stopped")
                    return

            time.sleep(10)


    def connect_to_board(self, board_user, board_id, private_key_path=None, verbose=False):
        remote_address = self.get_remote_address(board_user, board_id)
        cmd = ["ssh", "-o", "StrictHostKeyChecking=no"]
        if verbose:
            cmd.append("-v")
        if private_key_path:
            cmd += ["-i", private_key_path]
        cmd.append(remote_address)
        subprocess.run(cmd)


    def is_active(self):
        """
        Check that the jenkins job for the boards is still running
        """

        with open(self.control_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            data = self._read_control_data_locked(f)

            if data.get("build_item_url") is None:
                return False            

            try:
                status = self._fetch_build_item_status(data["build_item_url"])

                return status.get("inProgress", False)
                
            except Exception as e:                
                print("Failed to fetch build item status, assuming the build is not active")
                pass
            
            return False


    def list_queue(self):
        """
        List the current all tasks queued or running on the job SL261X_NPU_Test
        """
                
        url = f"{self.jenkins_url}/job/{self.jenkins_job}/api/json?tree=builds[building,number,url,actions[parameters[name,value]],why]"
        data = self._fetch_data(url)

        for build in data.get("builds", []):
            if build["building"]:
                status = "RUNNING"
            elif build.get("why") is not None:
                status = f"QUEUED ({build['why']})"
            else:
                status = "COMPLETED"

            params = {}
            for action in build.get("actions", []):
                for param in action.get("parameters", []):
                    params[param["name"]] = param["value"]

            print(f"Build #{build['number']} - Status: {status} - UUID: {params.get('UUID', 'N/A')} - URL: {build['url']}")

    
    def find_latest_build_version(self):
        """
        Query jenkins queue to find last job that specified a build version parameter and return the value
        """

        url = f"{self.jenkins_url}/job/{self.jenkins_job}/api/json?tree=builds[number,actions[parameters[name,value]]]"
        data = self._fetch_data(url)

        latest_build_version = None
        latest_build_number = -1

        for build in data.get("builds", []):
            build_number = build.get("number", -1)
            build_version = None

            for action in build.get("actions", []):
                for param in action.get("parameters", []):
                    if param.get("name") == "BuildVersion" and param.get("value"):
                        build_version = param["value"]
                        break
                if build_version is not None:
                    break

            if build_version is not None and build_number > latest_build_number:
                latest_build_number = build_number
                latest_build_version = build_version

        return latest_build_version


class LocalAdbBoardsControl(BoardsControl):

    backend_name = "adb"

    def __init__(self, control_file: str, adb_devices: list[str] | None = None):
        super().__init__(control_file)
        self.adb_devices = list(adb_devices or [])

    def _adb_cmd_prefix(self, device_id: str | None = None) -> list[str]:
        prefix = ["adb"]
        host = os.environ.get("ADB_SERVER_HOST")
        port = os.environ.get("ADB_SERVER_PORT")
        if host:
            prefix += ["-H", host]
        if port:
            prefix += ["-P", port]
        if device_id:
            prefix += ["-s", device_id]
        return prefix

    def _discover_connected_devices(self) -> list[str]:
        result = subprocess.run(
            self._adb_cmd_prefix() + ["devices"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )

        devices = []
        for line in result.stdout.strip().splitlines()[1:]:
            parts = line.strip().split()
            if len(parts) >= 2 and parts[1] == "device":
                devices.append(parts[0])
        return devices

    def _resolve_requested_devices(self) -> list[str]:
        connected_devices = self._discover_connected_devices()
        if self.adb_devices:
            missing_devices = [device for device in self.adb_devices if device not in connected_devices]
            if missing_devices:
                raise Exception(
                    "Requested ADB devices are not connected: " + ", ".join(missing_devices)
                )
            return self.adb_devices

        if not connected_devices:
            raise Exception("No local ADB devices detected. Connect a device and run 'adb devices'.")

        return connected_devices

    def create_boards(self, build_version=None, force=False):
        if build_version is not None:
            raise Exception("--build-version is not supported for the local ADB backend")
        del force

        with open(self.control_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)

            data = self._initialize_control_data(self._read_control_data_locked(f))

            if data.get("board_ips") is not None:
                raise Exception("Control file already contains local ADB boards, cannot create a new allocation")

            board_ids = self._resolve_requested_devices()
            data["board_ips"] = board_ids
            data["board_locks"] = [False for _ in board_ids]
            data["board_user"] = ""
            data["board_private_key_path"] = None

            self._write_control_data_locked(f, data)

            print("Using local ADB boards: " + ", ".join(board_ids))

    def wait_boards_ready(self):
        with open(self.control_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)

            data = self._initialize_control_data(self._read_control_data_locked(f))

            if data.get("board_ips") is None:
                board_ids = self._resolve_requested_devices()
                data["board_ips"] = board_ids
                data["board_locks"] = [False for _ in board_ids]
                data["board_user"] = ""
                data["board_private_key_path"] = None
                self._write_control_data_locked(f, data)

        if not self.is_active():
            raise BuildFailedException("One or more local ADB boards are no longer connected")

    def is_active(self):
        with open(self.control_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_SH)
            data = self._read_control_data_locked(f)

        board_ids = data.get("board_ips")
        if not board_ids:
            return False

        connected_devices = set(self._discover_connected_devices())
        return all(board_id in connected_devices for board_id in board_ids)

    def release_boards(self, general_result="pass", reason="Boards no longer needed"):
        del general_result
        del reason

        with open(self.control_file, "a+") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            self._write_control_data_locked(f, {})

        print("Released local ADB board allocation")

    def connect_to_board(self, board_user, board_id, private_key_path=None, verbose=False):
        del board_user
        del private_key_path
        del verbose
        cmd = self._adb_cmd_prefix(board_id)
        cmd.append("shell")
        subprocess.run(cmd)


def _detect_control_backend(control_file: str | None) -> str | None:
    if not control_file or not os.path.exists(control_file):
        return None

    try:
        with open(control_file, "r") as f:
            raw = f.read().strip()
    except OSError:
        return None

    if not raw:
        return None

    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        return None

    return data.get("backend")


def create_boards_control(
    control_file: str | None, backend: str | None = None, adb_devices: list[str] | None = None,
    sr_pool_file: str | None = None, sr_acquire_timeout: float | None = None,
) -> BoardsControl:
    resolved_backend = backend or _detect_control_backend(control_file) or "adb"

    if resolved_backend == "jenkins":
        return JenkinsBoardsControl(control_file)

    if resolved_backend == "adb":
        return LocalAdbBoardsControl(control_file, adb_devices=adb_devices)

    if resolved_backend == "sr-cli":
        pool = load_sr_pool_file(sr_pool_file) if sr_pool_file else None
        return SrBoardsControl(control_file, pool=pool, acquire_timeout=sr_acquire_timeout)

    raise ValueError(f"Unknown board control backend: {resolved_backend}")


def clear_jenkins_queue():
    jenkins_url = os.environ.get("JENKINS_URL", "").rstrip("/")
    jenkins_job = os.environ.get("JENKINS_JOB", "")
    user = os.environ.get("JENKINS_USER", "")
    token = os.environ.get("JENKINS_API_TOKEN", "")

    if not jenkins_url or not user or not token:
        raise Exception("Missing Jenkins credentials in environment variables, please set JENKINS_URL, JENKINS_USER, and JENKINS_API_TOKEN")

    if not jenkins_job:
        raise Exception("Missing Jenkins job name in environment variable JENKINS_JOB")

    queue_url = f"{jenkins_url}/queue/api/json?tree=items[id,stuck,why,task[name,url]]"
    status, _, text = _jenkins_request("GET", queue_url, auth=(user, token))

    if status != 200:
        raise Exception(f"Failed to query Jenkins queue, status code: {status}, response: {text}")

    queue_items = json.loads(text).get("items", [])
    job_path = f"/job/{jenkins_job}/"
    matching_items = []

    for item in queue_items:
        task = item.get("task") or {}
        task_url = (task.get("url") or "").rstrip("/")
        task_name = task.get("name") or ""

        if task_name == jenkins_job or job_path in task_url:
            matching_items.append(item)

    if not matching_items:
        print(f"No queued items found for job '{jenkins_job}'")
        return

    canceled_count = 0
    failed_count = 0
    cancel_url = f"{jenkins_url}/queue/cancelItem"

    for item in matching_items:
        queue_id = item.get("id")
        if queue_id is None:
            failed_count += 1
            print("Skipping queue item with missing id")
            continue

        status, _, text = _jenkins_request("POST", cancel_url, params={"id": queue_id}, auth=(user, token))

        # Jenkins typically returns 302 after successful cancel.
        if status in (200, 201, 202, 204, 302):
            canceled_count += 1
            print(f"Canceled queue item id={queue_id}")
        else:
            failed_count += 1
            print(
                f"Failed to cancel queue item id={queue_id}, "
                f"status code: {status}, response: {text}"
            )

    print(
        f"Queue cancel summary for job '{jenkins_job}': "
        f"canceled={canceled_count}, failed={failed_count}, total={len(matching_items)}"
    )



def _setup_boards(args, control):
    local_runner_path = args.local_runner_path
    local_ko_path = args.local_ko_path
    local_runtime_wheel_path = args.local_runtime_wheel_path
    if args.soc_build_tree:
        if not local_runner_path:
            local_runner_path = os.path.join(args.soc_build_tree, "runtime", "tools", "torq-run-module")
        if not local_ko_path:
            local_ko_path = os.path.join(args.soc_build_tree, "third_party", "iree", "runtime", "plugins", "TORQ", "torq_hw", "hal", "SL2610", "syna_npu.ko")

    if local_runner_path or local_runtime_wheel_path:
        if local_runtime_wheel_path is None:
            control.setup_boards(local_runner_path, local_ko_path)
        else:
            control.setup_boards(
                local_runner_path,
                local_ko_path,
                local_runtime_wheel_path=local_runtime_wheel_path,
                remote_venv_path=args.remote_venv_path,
            )
        return

    repo = args.repo or _download_artifact.default_repo(Path(__file__).resolve().parent)
    archive_name = "astra-release.tar.gz"
    with tempfile.TemporaryDirectory() as temp_dir:
        staging = Path(temp_dir)
        if args.archive:
            archive = _download_artifact.archive_from_bundle(args.archive.expanduser(), staging, archive_name)
        elif args.run:
            bundle = _download_artifact.download_run_artifact(repo, args.run, "astra-sl-release", staging)
            archive = _download_artifact.archive_from_bundle(bundle, staging, archive_name)
        else:
            release = args.release or "snapshot"
            print(f"Downloading {archive_name} from {repo} ({release})...")
            token = _download_artifact.get_token(repo)
            name, url = _download_artifact.get_artifact_url(repo, token, release, archive_name)
            archive = _download_artifact.save_artifact(url, token, staging, name)

        destination = staging / "release"
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(destination, filter="data")
        runner = destination / "tools" / "astra-sl-torq-run-module"
        ko = destination / "lib" / "syna_npu.ko"
        for path in (runner, ko):
            if not path.is_file() or not path.stat().st_size:
                raise RuntimeError(f"Required runtime file is missing or empty: {path}")
        if not os.access(runner, os.X_OK):
            raise RuntimeError(f"Runtime runner is not executable: {runner}")
        control.setup_boards(str(runner), str(ko))


logger = logging.getLogger("torq.lab.boards")


def load_sr_pool_file(pool_file) -> dict:
    """Read and validate an SR board pool JSON file."""
    try:
        with Path(pool_file).open() as stream:
            pool = json.load(stream)
    except (OSError, ValueError) as exc:
        raise LabError(f"Cannot read SR pool file {pool_file}: {exc}") from exc
    if not isinstance(pool, dict):
        raise LabError(f"SR pool file {pool_file} must contain a JSON object")
    return validate_sr_pool(pool)


def load_sr_lease_target(lease_file) -> RemoteTarget:
    """Return the pool host of an active SR reservation, bound to its lease file."""
    with SrBoardsControl(lease_file) as controller:
        reservation = controller._explicit_reservation()
        if reservation is None:
            raise LabError(f"SR lease file {lease_file} has no active reservation; run 'boards acquire' again")
        host = controller.hosts[reservation["host_index"]].to_dict()
    return RemoteTarget.from_dict({**host, "lease_file": str(lease_file)})


def _save(path: Path, data: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=f".{path.name}-", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w") as stream:
            json.dump(data, stream, indent=2)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


@contextmanager
def lease_file_lock(path, wait=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor = os.open(str(path) + ".lock", os.O_CREAT | os.O_RDWR, 0o600)
    with os.fdopen(descriptor, "w") as stream:
        if wait:
            fcntl.flock(stream, fcntl.LOCK_EX)
        elif not _try_lock(stream):
            raise LabError(f"Board lease file is already in use: {path}")
        yield


def _try_lock(stream):
    try:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


class SrBoardsControl(BoardsControl):
    """SR boards in a pool of torq-cli hosts, described by the control file.

    The control file stores the pool, the acquire timeout and the explicit
    reservation made by `boards acquire`, so later commands need only the file.
    """

    backend_name = "sr-cli"

    def __init__(self, control_file: str | None = None, *, pool: dict | None = None, acquire_timeout=None):
        super().__init__(control_file)
        if pool is None:
            document = self._read_document()
            pool = document.get("pool")
            if acquire_timeout is None:
                acquire_timeout = document.get("acquire_timeout")
        if acquire_timeout is None:
            acquire_timeout = 2
        if not isinstance(acquire_timeout, (float, int)) or not math.isfinite(acquire_timeout) or acquire_timeout < 0:
            raise LabError("acquire timeout must be a finite, nonnegative number")
        if not isinstance(pool, dict):
            raise LabError(f"SR control file {control_file} does not contain a board pool")
        self.config = validate_sr_pool(pool)
        self.acquire_timeout = acquire_timeout
        self.hosts = [RemoteTarget.from_dict(host) for host in self.config["hosts"]]
        self.owner = uuid.uuid4().hex
        self._transports = {}

    def _read_document(self):
        if not self.control_file:
            raise LabError("An SR control file is required for this operation")
        try:
            with Path(self.control_file).open() as stream:
                document = json.load(stream)
        except (OSError, ValueError) as exc:
            raise LabError(f"Cannot read SR control file {self.control_file}: {exc}") from exc
        if not isinstance(document, dict):
            raise LabError(f"SR control file {self.control_file} must contain a JSON object")
        if document.get("backend") != "sr-cli":
            raise LabError(f"Control file {self.control_file} does not contain an SR board selection")
        return document

    def _explicit_reservation(self):
        """The reservation stored by `boards acquire`, or None when tests lease per call."""
        if not self.control_file:
            return None
        document = self._read_document()
        if document.get("status") == "ready":
            return None
        reservation = document.get("reservation")
        if document.get("status") != "active" or not isinstance(reservation, dict):
            raise LabError("Board reservation is not active; run `boards acquire` again")
        return reservation

    @contextmanager
    def board(self, address=None):
        """Yield ``(remote_target, lease, runner)`` for one board: the reserved board, or a per-call lease."""
        if address is not None:
            raise LabError("SR boards are selected from the pool, not by address")
        reservation = self._explicit_reservation()
        if reservation is not None:
            # renew on each use so a long test run keeps the board it was pinned to; a worker already renewing is enough
            self.renew_reservation(wait=True)
            yield self._target(self._explicit_reservation())
            return
        reservation = self.acquire()
        try:
            yield self._target(reservation)
        finally:
            try:
                self.release(reservation)
            except LabError as exc:
                logger.warning("Board lease release failed: %s", exc)

    def _target(self, reservation):
        index = reservation["host_index"]
        return self.hosts[index], reservation["lease"], self.transport(index)

    def wait_boards_ready(self):
        """Readiness is checked by `boards setup-for-ci`, not per test."""

    def is_active(self):
        return self._read_document().get("status") == "active"

    def release_boards(self, general_result="pass", reason="Boards no longer needed"):
        """Release the explicit reservation; a pool without one has nothing to release."""
        if self.release_reservation():
            print("Released SR board reservation")
        else:
            print("No active SR board reservation to release")

    def release_reservation(self, board_id=None):
        """Release the explicit reservation if it holds *board_id* (any board when None).

        Returns whether a reservation was released.
        """
        self._require_control_file()
        with lease_file_lock(self.control_file):
            document = self._read_document()
            reservation = document.get("reservation")
            if document.get("status") != "active":
                return False
            if board_id is not None and reservation["lease"]["board"]["board_id"] != board_id:
                return False
            try:
                self.release(reservation)
            except SrPoolError as exc:
                # An expired or revoked lease is already gone on the host; only the local record remains.
                if exc.code != "invalid_lease":
                    raise
            document.update(status="released", reservation=None)
            _save(Path(self.control_file), document)
            return True

    def connect_to_board(self, board_user, board_id, private_key_path=None, verbose=False):
        raise LabError("SR boards are reached through the pool host; SSH connect is not supported")

    def setup_boards(self, local_runner_path, local_ko_path=None):
        """No-op: the torq-cli host installs the runtime on each board it burns."""

    def transport(self, index):
        if index not in self._transports:
            self._transports[index] = _make_sr_runner(self.hosts[index], 10)
        return self._transports[index]

    def close(self):
        for transport in self._transports.values():
            transport.close()
        self._transports.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def call(self, index: int, action: str, payload: dict, *, timeout=10):
        target = self.hosts[index]
        command = ["env", f"TORQ_CLI_ROOT={target.sr.assets_root}", target.sr.torq_cli, "pool", action]
        deadline = time.monotonic() + timeout
        try:
            host = self.transport(index)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise LabError(f"Pool host {target.address}: SSH connection exhausted the request deadline")
            output = host.run_cmd(
                command, timeout=remaining, combine_stderr=False,
                input_text=json.dumps(payload),
            )
        except RemoteCommandError as exc:
            try:
                response = json.loads(exc.stdout if exc.stdout is not None else exc.output)
            except ValueError:
                raise LabError(f"Pool host {target.address}: {exc}") from exc
        except OSError as exc:
            raise LabError(f"Cannot invoke pool helper on {target.address}: {exc}") from exc
        else:
            try:
                response = json.loads(output)
            except ValueError as exc:
                raise LabError(f"Pool host {target.address} returned invalid JSON") from exc
        if (
            not isinstance(response, dict) or type(response.get("schema_version")) is not int
            or response["schema_version"] != 1
        ):
            raise LabError(f"Pool host {target.address} requires board-pool protocol v1")
        if response.get("status") == "error":
            raise SrPoolError(response.get("code", "host_error"), f"{target.address}: {response.get('message')}")
        if response.get("status") != "ok" or "data" not in response:
            raise LabError(f"Pool host {target.address} returned an invalid response")
        return response["data"]

    def list_inventory(self):
        """Discover the boards on every pool host; a failing host is reported, not raised."""
        result = []
        for index, host in enumerate(self.hosts):
            try:
                boards = self.call(index, "discover", {"profile": self.config["profile"]})
                if not isinstance(boards, list):
                    raise LabError(f"Pool host {host.address} returned an invalid inventory")
                for board in boards:
                    self._validate_board(board)
            except LabError as exc:
                result.append({"host": host.address, "error": str(exc), "boards": []})
            else:
                result.append({"host": host.address, "boards": boards})
        return result

    def acquire(self, *, budget: list[float] | None = None, exclude=(), board_id=None, provisioning=False):
        budget = budget if budget is not None else [self.acquire_timeout]
        start = time.monotonic()
        deadline = start + budget[0]
        probe_once = budget[0] == 0
        errors = {}
        # Rotate the first candidate without maintaining a controller-local queue.
        offset = int(self.owner, 16) % len(self.hosts)
        try:
            while True:
                for step in range(len(self.hosts)):
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 and not probe_once:
                        raise LabError(self._unavailable(errors))
                    index = (step + offset) % len(self.hosts)
                    payload = {
                        "profile": self.config["profile"], "exclude": list(exclude),
                        "ttl": 900, "owner": self.owner,
                    }
                    if board_id:
                        payload["board_id"] = board_id
                    if provisioning:
                        payload["provisioning"] = True
                    try:
                        # One slow host must not consume the entire multi-host deadline.
                        lease = self.call(
                            index, "acquire", payload,
                            timeout=(
                                min(10, remaining / (len(self.hosts) - step))
                                if remaining > 0 else 10
                            ),
                        )
                    except LabError as exc:
                        address = self.hosts[index].address
                        if errors.get(address) != str(exc):
                            logger.warning("Cannot acquire from %s: %s", address, exc)
                        errors[address] = str(exc)
                        continue
                    errors.pop(self.hosts[index].address, None)
                    if lease is not None:
                        self._validate_lease(lease)
                        return {"host_index": index, "lease": lease}
                if probe_once:
                    raise LabError(self._unavailable(errors))
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise LabError(self._unavailable(errors))
                time.sleep(min(0.5, remaining))
        finally:
            budget[0] = max(0, budget[0] - (time.monotonic() - start))

    @staticmethod
    def _validate_board(board):
        if (
            not isinstance(board, dict)
            or any(not isinstance(board.get(key), str) or not board[key] for key in (
                "board_id", "host_id", "console_path", "incarnation", "usb_location",
            ))
        ):
            raise LabError("Host returned an invalid board descriptor")

    @classmethod
    def _validate_lease(cls, lease):
        if (
            not isinstance(lease, dict) or not isinstance(lease.get("token"), str)
            or not lease["token"]
            or any(
                type(lease.get(key)) not in (int, float)
                or not math.isfinite(lease[key]) or lease[key] <= 0
                for key in ("expires_at", "ttl")
            )
        ):
            raise LabError("Host returned an invalid board lease")
        cls._validate_board(lease.get("board"))

    @staticmethod
    def _unavailable(errors):
        detail = "; ".join(f"{host}: {error}" for host, error in errors.items())
        return "No free SR board before acquisition timeout" + (f": {detail}" if detail else "")

    def renew(self, reservation):
        self.validate_reservation(reservation)
        lease = self.call(reservation["host_index"], "renew", {"lease": reservation["lease"]})
        self._validate_lease(lease)
        previous = reservation["lease"]
        if lease["token"] != previous["token"] or any(
            lease["board"][field] != previous["board"][field]
            for field in ("board_id", "incarnation", "host_id")
        ):
            raise LabError("Host changed board ownership while renewing a lease")
        reservation["lease"] = lease

    def release(self, reservation):
        self.validate_reservation(reservation)
        self.call(reservation["host_index"], "release", {"lease": reservation["lease"]})

    def create_boards(self, build_version=None, force=False):
        """Check the pool has a ready board and mark it ready for per-test leases (setup-for-ci)."""
        self._require_control_file()
        inventory = self.list_inventory()
        ready = [
            board
            for host in inventory if "error" not in host
            for board in host["boards"]
            if board.get("state") == "available"
        ]
        if not ready:
            errors = "; ".join(f"{host['host']}: {host['error']}" for host in inventory if "error" in host)
            detail = f": {errors}" if errors else ""
            raise LabError(
                "No ready SR board found; boot Zephyr until its torq> shell responds before running CI" + detail
            )
        with lease_file_lock(self.control_file):
            _save(Path(self.control_file), {
                "schema_version": 1, "backend": self.backend_name, "pool": self.config,
                "acquire_timeout": self.acquire_timeout, "status": "ready", "reservation": None,
            })
        print(f"SR CI pool ready; {len(ready)} board(s) available")

    def create_pending_control_file(self):
        """Write the control file with the pool but no ready board, so SR burn can run before any board is ready."""
        self._require_control_file()
        with lease_file_lock(self.control_file):
            if Path(self.control_file).exists():
                return
            _save(Path(self.control_file), {
                "schema_version": 1, "backend": self.backend_name, "pool": self.config,
                "acquire_timeout": self.acquire_timeout, "status": "pending", "reservation": None,
            })

    def acquire_reservation(self, board_id=None, provisioning=False):
        """Lease one board for the control file until `boards release` (acquire).

        With *provisioning* the board may be one that is not ready yet, so it can be burned under the lease.
        """
        self._require_control_file()
        with lease_file_lock(self.control_file):
            path = Path(self.control_file)
            if path.exists() and self._read_document().get("status") == "active":
                raise LabError("Control file contains an active reservation; release it first")
            reservation = self.acquire(board_id=board_id, provisioning=provisioning)
            try:
                _save(path, {
                    "schema_version": 1, "backend": self.backend_name, "pool": self.config,
                    "acquire_timeout": self.acquire_timeout, "status": "active", "reservation": reservation,
                })
            except OSError:
                self.release(reservation)
                raise
        print(f"Acquired {reservation['lease']['board']['board_id']}; lease: {self.control_file}")

    def renew_reservation(self, wait=False):
        """Extend the explicit reservation's lease; an invalid lease is recorded so it is not reused.

        With *wait*, concurrent workers queue on the control file lock instead of failing.
        """
        self._require_control_file()
        with lease_file_lock(self.control_file, wait=wait):
            document = self._read_document()
            if document.get("status") != "active":
                raise LabError("Control file does not contain an active SR reservation")
            try:
                self.renew(document["reservation"])
            except SrPoolError as exc:
                if exc.code in ("invalid_lease", "board_disconnected"):
                    document.update(status="invalid", reservation=None)
                    _save(Path(self.control_file), document)
                raise
            _save(Path(self.control_file), document)
        print("SR reservation renew complete")

    def validate_reservation(self, reservation):
        if (
            not isinstance(reservation, dict) or type(reservation.get("host_index")) is not int
            or not 0 <= reservation["host_index"] < len(self.hosts)
        ):
            raise LabError("Invalid host index in board reservation")
        self._validate_lease(reservation.get("lease"))


DEFAULT_SR_BOARD_POOL = "/etc/torq/astra-sr-pool-config.json"


def main(argv, prog="torq-lab boards"):
    parser = argparse.ArgumentParser(prog=prog, description="Create and manage Torq boards: local ADB devices (physical or emulated), Jenkins benches, or SR boards in an sr-cli pool.")
    default_control_file = str(Path.home() / ".config" / "torq-control.json")
    
    subcommands = parser.add_subparsers(dest="command", required=True)
    backend_parent = argparse.ArgumentParser(add_help=False)
    backend_parent.add_argument("--backend", choices=("jenkins", "adb", "sr-cli"), default=None, help="Board backend to use (default: the backend of the control file, else adb). sr-cli uses --sr-board-pool.")
    backend_parent.add_argument("--adb-device", action="append", default=None, help="ADB device ID to manage for the local backend. Repeat to pin multiple devices.")
    sr_parent = argparse.ArgumentParser(add_help=False)
    sr_parent.add_argument("--sr-board-pool", default=DEFAULT_SR_BOARD_POOL, help="SR board pool JSON (sr-cli backend, default: %(default)s)")
    sr_parent.add_argument("--sr-board-id", help="Acquire this exact SR board (sr-cli backend)")
    sr_parent.add_argument("--sr-acquire-timeout", type=float, default=2, help="SR acquisition wait in seconds (sr-cli backend, default: %(default)s)")

    create_parser = subcommands.add_parser("acquire", help="Acquire a new set of boards and wait until they are ready", parents=[backend_parent, sr_parent])    
    create_parser.add_argument("--board-build-id", type=int, help="Do not acquire a new set of boards, use the boards from this existing build ID")    
    create_parser.add_argument("--build-version", type=str, help="Optional build version to specify when creating the board, if not provided the default build will be used")
    create_parser.add_argument("--private-key-path", type=str, help="Path to an existing private key to use for board creation, if not provided a new key pair will be generated")    
    create_parser.add_argument("--control-file", default=default_control_file, help="Path to the control file with allocation info (default: %(default)s)")
    create_parser.add_argument("--sr-provision", action="store_true", help="SR: also accept a board that is not ready (no torq> prompt yet), to burn it under the lease")

    subcommands.add_parser("list-queue", help="List the current queue items in Jenkins, this can be used to check the status of the board creation request", parents=[backend_parent])

    subcommands.add_parser("latest-installed-build-version", help="Get the latest build version installed on the board from Jenkins", parents=[backend_parent])

    wait_parser = subcommands.add_parser("wait", help="Wait for the boards to be ready using the allocation info saved from a previous acquire command", parents=[backend_parent])
    wait_parser.add_argument("--control-file", default=default_control_file, help="Path to the control file with allocation info (default: %(default)s)")

    connect_parser = subcommands.add_parser("connect", help="Connect to the boards using SSH or ADB shell, this is a blocking call that will keep the connection open until interrupted", parents=[backend_parent])    
    connect_parser.add_argument("--verbose", action="store_true", help="Print more verbose output when connecting to the board")
    connect_parser.add_argument("--control-file", default=default_control_file, help="Path to the control file with allocation info (default: %(default)s)")

    release_parser = subcommands.add_parser("release", help="Release the board, this should be used after the board is no longer needed to free up resources", parents=[backend_parent])
    release_parser.add_argument("--control-file", default=default_control_file, help="Path to the control file with allocation info (default: %(default)s)")

    setup_boards_parser = subcommands.add_parser("setup", help="Install torq runtime and kernel driver to the boards", parents=[backend_parent])    
    setup_boards_parser.add_argument("--control-file", default=default_control_file, help="Path to the control file with allocation info (default: %(default)s)")
    setup_boards_parser.add_argument("--soc-build-tree", help="Path to the SoC build tree")
    setup_boards_parser.add_argument("--local-runner-path", help="Path to the local torq-run-module binary")
    setup_boards_parser.add_argument("--local-ko-path", help="Path to the local kernel module (.ko) file")
    setup_boards_parser.add_argument("--local-runtime-wheel-path", help="Path to a local torq-runtime wheel")
    setup_boards_parser.add_argument("--remote-venv-path", help="Remote virtual environment where the runtime wheel is installed")
    setup_boards_parser.add_argument("--repo", help=f"GitHub owner/repo (default: the module's GitHub origin, or {_download_artifact.DEFAULT_REPO})")
    sources = setup_boards_parser.add_mutually_exclusive_group()
    sources.add_argument("--release", help="GitHub release tag (default: snapshot when no local input is given)")
    sources.add_argument("--run", type=int, help="GitHub Actions run ID (uses GITHUB_TOKEN or gh auth)")
    sources.add_argument("--archive", type=Path, help="Local astra-release.tar.gz or CI artifact .zip")

    setup_ci_parser = subcommands.add_parser("setup-for-ci", help="Perform all steps to setup a bench for CI testing", parents=[backend_parent, sr_parent])
    setup_ci_parser.add_argument("--force", action="store_true", help="Force update of image even if already present on board")
    setup_ci_parser.add_argument("--control-file", default=default_control_file, help="Path to the control file with allocation info (default: %(default)s)")
    setup_ci_parser.add_argument("--local-runner-path", help="Path to the local torq-run-module binary (required unless SR)")
    setup_ci_parser.add_argument("--local-ko-path", help="Path to the local kernel module (.ko) file")
    setup_ci_parser.add_argument("--build-version", type=str, help="Optional build version to specify when creating the board, if not provided the default build will be used")

    force_release_parser = subcommands.add_parser("force-release", help="Force release a board by build ID, this can be used if the control file is lost or corrupted", parents=[backend_parent])
    force_release_parser.add_argument("--build-id", required=True, help="The build ID to force release")

    subcommands.add_parser("clear-jenkins-queue", help="Clear all queued board creation requests in Jenkins, this can be used to cancel all pending requests")
    list_parser = subcommands.add_parser("list", help="List the boards of the selected backend", parents=[backend_parent, sr_parent])
    list_parser.add_argument("--control-file", default=default_control_file, help="Path to the control file with allocation info (default: %(default)s)")
    renew_parser = subcommands.add_parser("renew", help="Renew an explicit SR board reservation", parents=[backend_parent])
    renew_parser.add_argument("--control-file", default=default_control_file, help="Path to the control file with allocation info (default: %(default)s)")

    args = parser.parse_args(argv)

    if args.command == "clear-jenkins-queue":
        clear_jenkins_queue()
        return

    backend = args.backend or _detect_control_backend(getattr(args, "control_file", None))
    if args.command == "setup-for-ci" and backend != "sr-cli" and not args.local_runner_path:
        parser.error("--local-runner-path is required for the Jenkins and ADB backends")

    if args.command == "setup":
        if backend == "sr-cli":
            parser.error("setup is not supported for the sr-cli backend; the torq-cli host installs the runtime when a board is burned")
        local_input = (
            args.soc_build_tree
            or args.local_runner_path
            or args.local_ko_path
            or args.local_runtime_wheel_path
        )
        if local_input and (args.release is not None or args.run is not None or args.archive is not None or args.repo is not None):
            parser.error("Local build/path options cannot be combined with --release, --run, --archive, or --repo")
        if args.local_ko_path and not (
            args.local_runner_path
            or args.soc_build_tree
            or args.local_runtime_wheel_path
        ):
            parser.error(
                "--local-ko-path requires --local-runner-path, --soc-build-tree, "
                "or --local-runtime-wheel-path"
            )
        if args.local_runtime_wheel_path and not args.remote_venv_path:
            parser.error("--local-runtime-wheel-path requires --remote-venv-path")
        if args.remote_venv_path and not args.local_runtime_wheel_path:
            parser.error("--remote-venv-path requires --local-runtime-wheel-path")
        if args.run is not None and args.run < 1:
            parser.error("--run must be a positive integer")
        if args.repo is not None and not _download_artifact.REPO_PATTERN.fullmatch(args.repo):
            parser.error("--repo must be a GitHub owner/repo")

    if args.command == "acquire":
        Path(args.control_file).parent.mkdir(parents=True, exist_ok=True)

    control = create_boards_control(
        getattr(args, "control_file", None), backend=backend,
        adb_devices=getattr(args, "adb_device", None),
        sr_pool_file=getattr(args, "sr_board_pool", None),
        sr_acquire_timeout=getattr(args, "sr_acquire_timeout", None),
    )

    if args.command == "acquire":
        if isinstance(control, JenkinsBoardsControl):
            if not args.build_version:
                raise Exception("--build-version is required for the Jenkins backend")

            if args.private_key_path:
                print(f"Using existing key pair with private key at {args.private_key_path}...")
                control.load_keypair(args.private_key_path)
            else:
                print("Creating key pair...")
                control.create_keypair()

            if args.board_build_id:
                print(f"Using existing boards build with ID {args.board_build_id}...")
                control.use_existing_build(args.board_build_id)
            else:
                print("Acquiring boards...")
                control.create_boards(args.build_version)
        elif isinstance(control, SrBoardsControl):
            control.acquire_reservation(board_id=args.sr_board_id, provisioning=args.sr_provision)
        else:
            if args.private_key_path or args.board_build_id:
                raise Exception("--private-key-path and --board-build-id are only supported for the Jenkins backend")
            print("Acquiring local ADB boards...")
            control.create_boards()

    elif args.command == "setup-for-ci":
        if isinstance(control, SrBoardsControl):
            control.create_boards()
        else:
            if isinstance(control, JenkinsBoardsControl):
                if not args.build_version:
                    raise Exception("--build-version is required for the Jenkins backend")

                print("Creating key pair...")
                control.create_keypair()

                print("Creating board...")
                control.create_boards(args.build_version, args.force)
            else:
                print("Acquiring local ADB boards...")
                control.create_boards()

            try:
                print("Waiting for board to be ready...")
                control.wait_boards_ready()

                print("Setting up board...")
                control.setup_boards(args.local_runner_path, args.local_ko_path)

                print("Board setup for CI completed successfully")

            except BaseException:
                print("Boards creation job")
                control.release_boards()
                raise

    elif args.command == "list":
        inventory = control.list_inventory()
        print(json.dumps(inventory, indent=2))
        if any("error" in host for host in inventory):
            exit(1)

    elif args.command == "renew":
        control.renew_reservation()

    elif args.command == "list-queue":
        if not isinstance(control, JenkinsBoardsControl):
            raise Exception("list-queue is only supported for the Jenkins backend")
        control.list_queue()

    elif args.command == "latest-installed-build-version":
        if not isinstance(control, JenkinsBoardsControl):
            raise Exception("latest-installed-build-version is only supported for the Jenkins backend")
        latest_build_version = control.find_latest_build_version()
        if latest_build_version:
            print(f"Latest installed build version: {latest_build_version}")
        else:
            print("No build version found in recent builds")

    elif args.command == "wait":
        try:
            control.wait_boards_ready()
        except BuildFailedException:
            print("Board setup failed")
            exit(1)

    elif args.command == "connect":        

        with control.board() as (board_user, board_ip, board_private_key_path):            

            print(f"Connecting to board {board_ip}...")
            control.connect_to_board(board_user, board_ip, board_private_key_path, verbose=args.verbose)

    elif args.command == "release":                    
        control.release_boards()
        os.unlink(args.control_file)

    elif args.command == "setup":
        _setup_boards(args, control)

    elif args.command == "force-release":
        if not isinstance(control, JenkinsBoardsControl):
            raise Exception("force-release is only supported for the Jenkins backend")
        control.force_release_build(args.build_id)

    else:
        raise Exception(f"Unknown command {args.command}")


if __name__ == "__main__":
    main(sys.argv[0], sys.argv[1:])