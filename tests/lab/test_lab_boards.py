# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import io
import json
import os
import subprocess
import sys
import tarfile
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from unittest.mock import Mock

import pytest

from torq.lab import _download_artifact, boards


def test_corrupt_control_file_has_no_backend(tmp_path):
    control_file = tmp_path / "corrupt-control.json"
    control_file.write_text("{")

    assert boards._detect_control_backend(str(control_file)) is None


def test_boards_cli_does_not_require_requests():
    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.modules['requests'] = None; "
         "from torq.lab import boards; boards.main(['setup', '--help'])"],
        capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "--release" in result.stdout


@pytest.fixture
def jenkins_server():
    received = []

    class Handler(BaseHTTPRequestHandler):
        def handle_request(self):
            body = self.rfile.read(int(self.headers.get("Content-Length", "0")))
            received.append((self.command, self.path, self.headers.get("Authorization"), body))
            path = urlparse(self.path).path
            if path == "/trigger":
                status, content = 201, b""
            elif path in ("/redirect", "/external", "/cancel"):
                status, content = 302, b""
            elif path == "/error":
                status, content = 403, b"denied"
            else:
                status, content = 200, b'{"ready": true}'
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            if status == 201:
                self.send_header("Location", "/queue/7/")
            elif status == 302:
                destination = "/json"
                if path == "/external":
                    destination = f"http://localhost:{self.server.server_port}/json"
                self.send_header("Location", destination)
            self.end_headers()
            self.wfile.write(content)

        do_GET = handle_request
        do_POST = handle_request

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as server:
        thread = threading.Thread(target=server.serve_forever)
        thread.start()
        try:
            yield f"http://127.0.0.1:{server.server_port}", received
        finally:
            server.shutdown()
            thread.join()


def test_jenkins_http_auth_forms_and_errors(jenkins_server):
    url, received = jenkins_server
    status, _, text = boards._jenkins_request("GET", f"{url}/json", auth=("user", "token"))
    assert status == 200
    assert json.loads(text) == {"ready": True}
    payload = {"PublicKey": "ssh-ed25519 a+b/c=", "ForceUpdate": "false"}
    status, headers, _ = boards._jenkins_request("POST", f"{url}/trigger", auth=("user", "token"), data=payload)
    assert status == 201
    assert headers["Location"] == "/queue/7/"
    assert parse_qs(received[-1][3].decode()) == {key: [value] for key, value in payload.items()}
    status, _, text = boards._jenkins_request("GET", f"{url}/error", auth=("user", "token"))
    assert (status, text) == (403, "denied")
    assert all(request[2] == "Basic dXNlcjp0b2tlbg==" for request in received)


@pytest.mark.parametrize("path", ["/redirect", "/external"])
def test_jenkins_redirects_retain_auth_only_on_same_origin(jenkins_server, path):
    url, received = jenkins_server
    status, _, text = boards._jenkins_request("POST", url + path, auth=("user", "token"), data={"proceed": "Proceed"})
    assert status == 200
    assert json.loads(text) == {"ready": True}
    assert [request[0] for request in received] == ["POST", "GET"]
    assert received[-1][2] == ("Basic dXNlcjp0b2tlbg==" if path == "/redirect" else None)


def test_jenkins_cancel_preserves_redirect_status(jenkins_server):
    url, received = jenkins_server
    status, headers, _ = boards._jenkins_request(
        "POST", f"{url}/cancel", auth=("user", "token"), params={"id": "7"}, allow_redirects=False,
    )
    assert status == 302
    assert headers["Location"] == "/json"
    assert len(received) == 1
    assert received[0][1] == "/cancel?id=7"


def _runtime_archive(*, missing=None, executable=True):
    output = io.BytesIO()
    with tarfile.open(fileobj=output, mode="w:gz") as archive:
        for name, content, mode in (
            ("tools/astra-sl-torq-run-module", b"runner", 0o755 if executable else 0o644),
            ("lib/syna_npu.ko", b"driver", 0o644),
        ):
            if name == missing:
                continue
            member = tarfile.TarInfo(f"./{name}")
            member.size = len(content)
            member.mode = mode
            archive.addfile(member, io.BytesIO(content))
    return output.getvalue()


@pytest.mark.parametrize("source", ["snapshot", "release", "run", "archive", "zip"])
def test_setup_boards_runtime_sources(tmp_path, monkeypatch, source):
    tar_bytes = _runtime_archive()
    zip_bytes = io.BytesIO()
    with zipfile.ZipFile(zip_bytes, "w") as archive:
        archive.writestr("nested/astra-release.tar.gz", tar_bytes)
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")
    monkeypatch.setattr(_download_artifact, "find_repo", lambda **_: "example/checkout")
    requests = []

    def fake_urlopen(request):
        requests.append(request.full_url)
        base = "https://api.github.com/repos/example/checkout"
        if request.full_url == f"{base}/releases":
            body = b"[]"
        elif request.full_url == f"{base}/releases/tags/{'v1' if source == 'release' else 'snapshot'}":
            body = json.dumps({"assets": [{
                "name": "astra-release.tar.gz",
                "browser_download_url": "https://example.com/astra-release.tar.gz",
            }]}).encode()
        elif request.full_url == f"{base}/actions/runs/123/artifacts?name=astra-sl-release":
            assert request.get_header("Authorization") == "token test-token"
            body = json.dumps({"artifacts": [{
                "name": "astra-sl-release", "id": 456, "expired": False,
            }]}).encode()
        elif request.full_url == f"{base}/actions/artifacts/456/zip":
            assert request.get_header("Authorization") == "Bearer test-token"
            body = zip_bytes.getvalue()
        else:
            assert request.full_url == "https://example.com/astra-release.tar.gz"
            body = tar_bytes
        response = io.BytesIO(body)
        response.status = 200
        return response

    monkeypatch.setattr(_download_artifact, "urlopen", fake_urlopen)
    deployed = []

    def setup(runner, ko):
        runner, ko = Path(runner), Path(ko)
        assert runner.read_bytes() == b"runner"
        assert ko.read_bytes() == b"driver"
        assert os.access(runner, os.X_OK)
        deployed.extend((runner, ko))

    control = Mock()
    control.setup_boards.side_effect = setup
    monkeypatch.setattr(boards, "create_boards_control", lambda *_, **__: control)
    args = ["setup"]
    if source == "release":
        args += ["--release", "v1", "--repo", "example/checkout"]
    elif source == "run":
        args += ["--run", "123", "--repo", "example/checkout"]
    elif source in ("archive", "zip"):
        path = tmp_path / ("runtime.tar.gz" if source == "archive" else "runtime.zip")
        path.write_bytes(tar_bytes if source == "archive" else zip_bytes.getvalue())
        args += ["--archive", str(path)]
    boards.main(args)
    control.setup_boards.assert_called_once()
    assert all(not path.exists() for path in deployed)
    assert bool(requests) == (source not in ("archive", "zip"))


@pytest.mark.parametrize(
    ("args", "runner", "ko"),
    [
        (["--local-runner-path", "runner"], "runner", None),
        (["--local-runner-path", "runner", "--local-ko-path", "driver"], "runner", "driver"),
        (["--soc-build-tree", "build"], "build/runtime/tools/torq-run-module",
         "build/third_party/iree/runtime/plugins/TORQ/torq_hw/hal/SL2610/syna_npu.ko"),
        (["--soc-build-tree", "build", "--local-runner-path", "runner", "--local-ko-path", "driver"],
         "runner", "driver"),
    ],
)
def test_setup_boards_preserves_local_inputs(monkeypatch, args, runner, ko):
    control = Mock()
    monkeypatch.setattr(boards, "create_boards_control", lambda *_, **__: control)
    boards.main(["setup", *args])
    control.setup_boards.assert_called_once_with(runner, ko)


@pytest.mark.parametrize("args", [
    ["--run", "123", "--release", "snapshot"],
    ["--archive", "runtime.zip", "--run", "123"],
    ["--soc-build-tree", "build", "--release", "snapshot"],
    ["--local-runner-path", "runner", "--archive", "runtime.tar.gz"],
    ["--local-ko-path", "driver"],
    ["--run", "0"],
    ["--repo", "invalid"],
])
def test_setup_boards_rejects_invalid_sources(monkeypatch, args):
    control_factory = Mock()
    monkeypatch.setattr(boards, "create_boards_control", control_factory)
    with pytest.raises(SystemExit) as exc:
        boards.main(["setup", *args])
    assert exc.value.code == 2
    control_factory.assert_not_called()


@pytest.mark.parametrize(
    ("missing", "executable", "error"),
    [
        ("lib/syna_npu.ko", True, "missing or empty"),
        ("tools/astra-sl-torq-run-module", True, "missing or empty"),
        (None, False, "not executable"),
    ],
)
def test_setup_boards_validates_runtime_before_deploying(tmp_path, monkeypatch, missing, executable, error):
    archive = tmp_path / "runtime.tar.gz"
    archive.write_bytes(_runtime_archive(missing=missing, executable=executable))
    control = Mock()
    monkeypatch.setattr(boards, "create_boards_control", lambda *_, **__: control)
    with pytest.raises(RuntimeError, match=error):
        boards.main(["setup", "--archive", str(archive)])
    control.setup_boards.assert_not_called()
