# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import base64
from contextlib import contextmanager
from dataclasses import dataclass, field
from http.client import IncompleteRead
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import re
from threading import Thread
from unittest.mock import Mock
from urllib.error import URLError
from urllib.parse import parse_qs, urlsplit

import pytest

from torq.lab.burn import NetBooter, NetBooterError


@dataclass
class PduState:
    family: str
    powered: list[bool] = field(default_factory=lambda: [False, True])
    writes: list[tuple[int, bool]] = field(default_factory=list)
    pending: tuple[int, bool] | None = None
    ignore_writes: bool = False
    fail_write: bool = False
    confirm: bool = True
    logged_out: bool = False
    status_override: str | None = None

    def write(self, outlet, powered):
        self.writes.append((outlet, powered))
        if not self.ignore_writes:
            self.powered[outlet - 1] = powered


@contextmanager
def serve_pdu(family):
    state = PduState(family)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            self.respond()

        def do_POST(self):
            self.respond()

        def respond(self):
            parsed = urlsplit(self.path)
            path = parsed.path
            query = parse_qs(parsed.query)
            body = self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode()
            form = parse_qs(body)
            status, text, headers = self.route(path, query, form, body)
            content = text.encode()
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

        def route(self, path, query, form, body):
            if family in ("netbooter", "ip9258"):
                expected = "Basic " + base64.b64encode(
                    b"test-user:test-password"
                ).decode()
                if self.headers.get("Authorization") != expected:
                    return 401, "Not authenticated", {}
            if family == "redirect":
                return 302, "", {"Location": "http://127.0.0.1:1/foreign"}
            if path == "/" and self.command == "GET":
                if family == "apc":
                    return 303, "", {"Location": "/NMC/loginToken/Forms/login1"}
                return 200, {
                    "netbooter": "<title>NP-05</title>",
                    "ip9258": "<title>IP9258</title>",
                    "toppdu": "<title>PDU login</title>",
                }[family], {}
            if family == "netbooter":
                if path == "/status.xml":
                    text = "<response>" + "".join(
                        f"<rly{i}>{int(value)}</rly{i}>"
                        for i, value in enumerate(state.powered)
                    ) + "</response>"
                    return 200, state.status_override if state.status_override is not None else text, {}
                if path == "/cmd.cgi":
                    outlet = int(query["rly"][0]) + 1
                    state.write(outlet, not state.powered[outlet - 1])
                    return (500 if state.fail_write else 200), "", {}
            if family == "toppdu" and path == "/":
                if "login_username" in form:
                    if (
                        form["login_username"] != ["test-user"]
                        or form["login_password"] != ["test-password"]
                        or "login_but=%B5%C7+%C2%BC" not in body
                    ):
                        return 403, "", {}
                    text = "var socketchecked=new Array(" + ",".join(
                        f"'{int(value)}'" for value in state.powered
                    ) + ");"
                    return 200, state.status_override if state.status_override is not None else text, {}
                if self.headers.get("Cookie") != (
                    "cookie_username=test-user; cookie_password=test-password"
                ):
                    return 403, "", {}
                selected = next(key for key in form if key.startswith("socket_check"))
                state.write(int(selected.removeprefix("socket_check")), form["radio_function"] == ["0"])
                return 200, "", {}
            if family == "ip9258" and path == "/set.cmd":
                command = query["cmd"][0]
                if command == "getpower":
                    text = ",".join(
                        f"p6{i}={int(value)}"
                        for i, value in enumerate(state.powered, 1)
                    )
                    return 200, state.status_override if state.status_override is not None else text, {}
                match = re.fullmatch(r"setpower p6(\d+)=([01])", command)
                if match is not None:
                    state.write(int(match.group(1)), match.group(2) == "1")
                    return 200, "", {}
            if family == "apc":
                if path == "/Forms/login1":
                    return 303, "", {"Location": "/NMC/loginToken/Forms/login1"}
                if path == "/NMC/loginToken/Forms/login1":
                    if (
                        form.get("login_username") != ["test-user"]
                        or form.get("login_password") != ["test-password"]
                    ):
                        return 303, "", {"Location": "/NMC/loginToken/Forms/login1"}
                    return 303, "", {
                        "Location": "/NMC/authToken/home.htm",
                        "Set-Cookie": "sid=fake-session; Path=/",
                    }
                if self.headers.get("Cookie") != "sid=fake-session":
                    return 403, "", {}
                if path == "/NMC/authToken/ol_single.htm":
                    outlet = int(query["outlet"][0])
                    value = "On" if state.powered[outlet - 1] else "Off"
                    text = f'<span class="{value.lower()}">{value}</span>'
                    return 200, state.status_override if state.status_override is not None else text, {}
                if path == "/NMC/authToken/outlctrl.htm":
                    return 200, "", {}
                if path == "/NMC/authToken/Forms/outlctrl1":
                    state.pending = (
                        int(form["OL_Cntrl_Col1_Btn"][0].removeprefix("?")),
                        form["outlet_control_option"] == ["01000000"],
                    )
                    return 200, "", {}
                if path == "/NMC/authToken/rpduconf.htm":
                    return 200, (
                        "The selected outlet(s) will be switched" if state.confirm else "Not ready"
                    ), {}
                if path == "/NMC/authToken/Forms/rpduconf1":
                    if state.pending is None or form.get("submit") != ["Apply"]:
                        return 400, "", {}
                    state.write(*state.pending)
                    return 200, "", {}
                if path == "/NMC/authToken/logout.htm":
                    state.logged_out = True
                    return 200, "", {}
            return 404, "", {}

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01})
    thread.start()
    try:
        yield state, f"http://127.0.0.1:{server.server_port}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


@pytest.mark.parametrize("family", ["netbooter", "toppdu", "ip9258", "apc"])
def test_identify_read_and_set_multiple_outlets_over_http(family):
    with serve_pdu(family) as (state, url):
        with NetBooter(url, "test-user", "test-password") as pdu:
            assert pdu.identify() == family
            assert pdu.status("1 2") == {1: False, 2: True}
            assert pdu.set_power([1, 2], True) == {1: True, 2: True}
            pdu.set_power("1 1 2", True)
            assert state.writes == [(1, True)]
            assert pdu.set_power("1 2", False) == {1: False, 2: False}
            assert state.writes == [(1, True), (1, False), (2, False)]
        if family == "apc":
            assert state.logged_out


def test_credentials_can_come_from_environment_and_auth_failure_is_explicit(monkeypatch):
    monkeypatch.setenv("NETBOOTER_USERNAME", "test-user")
    monkeypatch.setenv("NETBOOTER_PASSWORD", "test-password")
    with serve_pdu("netbooter") as (_, url):
        with NetBooter(url) as pdu:
            assert pdu.status(1) == {1: False}
        with NetBooter(url, password="wrong-test-password") as pdu:
            with pytest.raises(NetBooterError, match="status 401") as error:
                pdu.status(1)
            assert "wrong-test-password" not in str(error.value)


def test_missing_credentials_fail_before_any_request(monkeypatch):
    monkeypatch.delenv("NETBOOTER_USERNAME", raising=False)
    monkeypatch.delenv("NETBOOTER_PASSWORD", raising=False)
    with pytest.raises(ValueError, match="PDU credentials are required"):
        NetBooter("pdu.example")


@pytest.mark.parametrize("family", ["netbooter", "toppdu", "ip9258", "apc"])
def test_unconfirmed_write_fails_without_repeating_the_write(family):
    with serve_pdu(family) as (state, url):
        state.ignore_writes = True
        with NetBooter(
            url, "test-user", "test-password", verify_timeout=0.01, poll_interval=0.005
        ) as pdu:
            with pytest.raises(NetBooterError, match="outlet 1 did not become ON"):
                pdu.set_power([1, 2], True)
        assert state.writes == [(1, True)]


def test_failed_netbooter_toggle_is_not_retried():
    with serve_pdu("netbooter") as (state, url):
        state.fail_write = True
        with NetBooter(url, "test-user", "test-password") as pdu:
            with pytest.raises(NetBooterError, match="status 500"):
                pdu.set_power(1, True)
        assert state.writes == [(1, True)]


@pytest.mark.parametrize("family", ["netbooter", "toppdu", "ip9258", "apc"])
def test_unknown_status_prevents_power_change(family):
    with serve_pdu(family) as (state, url):
        state.status_override = "<html>Unknown status</html>"
        with NetBooter(url, "test-user", "test-password", pdu_type=family) as pdu:
            with pytest.raises(NetBooterError, match="Cannot read"):
                pdu.set_power(1, True)
        assert state.writes == []


@pytest.mark.parametrize(
    "failure",
    [URLError("timeout including test-password"), IncompleteRead(b"test-password", 100)],
)
def test_request_failure_is_explicit_and_does_not_expose_transport_credentials(
    monkeypatch, failure,
):
    with NetBooter(
        "pdu.example", "test-user", "test-password", pdu_type="netbooter", timeout=2
    ) as pdu:
        request = Mock(side_effect=failure)
        monkeypatch.setattr(pdu._opener, "open", request)
        with pytest.raises(NetBooterError, match="check PDU connectivity") as error:
            pdu.status(1)
        assert "test-password" not in str(error.value)
        assert request.call_count == 1
        assert request.call_args.kwargs["timeout"] == 2


def test_apc_requires_confirmation_before_apply_and_logs_out_on_failure():
    with serve_pdu("apc") as (state, url):
        state.confirm = False
        with pytest.raises(NetBooterError, match="APC did not confirm"):
            with NetBooter(url, "test-user", "test-password") as pdu:
                pdu.set_power(1, True)
        assert state.writes == []
        assert state.logged_out


def test_apc_rejects_failed_login():
    with serve_pdu("apc") as (state, url):
        with NetBooter(url, "test-user", "wrong-test-password") as pdu:
            with pytest.raises(NetBooterError, match="APC authentication failed"):
                pdu.status(1)
        assert state.writes == []


def test_pdu_redirect_cannot_forward_credentials_to_another_origin():
    with serve_pdu("redirect") as (_, url):
        with NetBooter(url, "test-user", "test-password", pdu_type="netbooter") as pdu:
            with pytest.raises(NetBooterError, match="different origin"):
                pdu.status(1)


@pytest.mark.parametrize("outlets", [0, -1, True, "", "1 0", "1 2.5", [1, False]])
def test_invalid_outlets_are_rejected_before_io(outlets, monkeypatch):
    with NetBooter("pdu.example", "test-user", "test-password") as pdu:
        def unexpected_request(*args, **kwargs):
            pytest.fail("Invalid outlets must not trigger PDU requests")

        monkeypatch.setattr(pdu, "_request", unexpected_request)
        with pytest.raises(ValueError, match="outlet|Outlets"):
            pdu.set_power(outlets, True)
