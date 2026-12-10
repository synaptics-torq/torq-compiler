# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Native HTTP power control for NetBooter, TopPDU, IP9258 and APC PDUs.

Credentials are explicit arguments or NETBOOTER_USERNAME/NETBOOTER_PASSWORD.
Requests go directly to the PDU, bypassing proxy environment variables. Use
HTTP only on a trusted lab network; these legacy devices may not support TLS.
There is no dependency on curl, Bash, Jenkins or a monitoring service.
"""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http.client import HTTPException
from http.cookiejar import CookieJar
import logging
import math
import os
import re
import time
from typing import Literal
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode, urljoin, urlsplit
from urllib.request import (
    build_opener,
    HTTPCookieProcessor,
    HTTPRedirectHandler,
    ProxyHandler,
    Request,
)
from xml.etree import ElementTree


LOGGER = logging.getLogger(__name__)
PduType = Literal["auto", "netbooter", "toppdu", "ip9258", "apc"]
Outlets = int | str | Sequence[int]


class NetBooterError(RuntimeError):
    """A PDU request, authentication, response or state verification failed."""


def _validate_duration(name, value, *, allow_zero):
    try:
        valid = math.isfinite(value) and value >= 0 and (allow_zero or value > 0)
    except (TypeError, ValueError, OverflowError):
        valid = False
    if isinstance(value, bool) or not valid:
        qualifier = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name} must be a finite {qualifier} number")


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class _Response:
    status: int
    text: str
    location: str | None = None


class NetBooter:
    """Control one PDU; outlet numbers are one-based.

    ``identify`` implements INFO, ``status`` implements GET, and ``set_power``
    implements ON/OFF. Multiple outlets are handled sequentially. A successful
    write must be confirmed by reading the requested state. Failed writes are
    never automatically repeated, since NetBooter's relay endpoint toggles.
    """

    def __init__(
        self,
        server: str,
        username: str | None = None,
        password: str | None = None,
        *,
        pdu_type: PduType = "auto",
        timeout: float = 10,
        verify_timeout: float = 10,
        poll_interval: float = 0.5,
    ) -> None:
        if not server or not server.strip():
            raise ValueError("PDU server is required")
        base = server.strip()
        if "://" not in base:
            base = f"http://{base}"
        parsed = urlsplit(base)
        if (
            parsed.scheme not in ("http", "https")
            or not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("PDU server must be an HTTP(S) host with optional port")
        self._base_url = base.rstrip("/") + "/"
        self._origin = (parsed.scheme, parsed.netloc)
        username = username if username is not None else os.getenv("NETBOOTER_USERNAME")
        password = password if password is not None else os.getenv("NETBOOTER_PASSWORD")
        if not username or not password:
            raise ValueError(
                "PDU credentials are required: pass username/password or set "
                "NETBOOTER_USERNAME and NETBOOTER_PASSWORD"
            )
        self._username = username
        self._password = password
        if pdu_type not in ("auto", "netbooter", "toppdu", "ip9258", "apc"):
            raise ValueError("Unsupported PDU type")
        _validate_duration("timeout", timeout, allow_zero=False)
        _validate_duration("verify_timeout", verify_timeout, allow_zero=False)
        _validate_duration("poll_interval", poll_interval, allow_zero=False)
        self._type = pdu_type
        self._timeout = timeout
        self._verify_timeout = verify_timeout
        self._poll_interval = poll_interval
        self._session: str | None = None
        self._opener = build_opener(
            ProxyHandler({}), HTTPCookieProcessor(CookieJar()), _NoRedirect()
        )

    def __enter__(self) -> NetBooter:
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        try:
            self.close()
        except NetBooterError:
            if exc_type is None:
                raise
            LOGGER.warning("APC logout failed while handling a PDU error")

    def close(self) -> None:
        """Log out of an APC session, if one was opened."""
        if self._session is not None:
            session = self._session
            self._session = None
            self._request(f"{session}logout.htm")

    def _request(
        self,
        path: str,
        *,
        data: Mapping[str, str | bytes] | None = None,
        basic_auth: bool = False,
        headers: Mapping[str, str] | None = None,
        follow_redirects: bool = True,
    ) -> _Response:
        url = urljoin(self._base_url, path)
        payload = urlencode(data).encode("ascii") if data is not None else None
        request_headers = dict(headers or {})
        if basic_auth:
            token = base64.b64encode(
                f"{self._username}:{self._password}".encode("utf-8")
            ).decode("ascii")
            request_headers["Authorization"] = f"Basic {token}"
        for _ in range(6):
            parsed = urlsplit(url)
            if (parsed.scheme, parsed.netloc) != self._origin:
                raise NetBooterError("PDU redirected to a different origin")
            request = Request(url, data=payload, headers=request_headers)
            try:
                try:
                    response = self._opener.open(request, timeout=self._timeout)
                except HTTPError as exc:
                    if exc.code not in (301, 302, 303, 307, 308):
                        exc.close()
                        raise NetBooterError(f"PDU HTTP request failed (status {exc.code})") from None
                    response = exc
                with response:
                    result = _Response(
                        response.code,
                        response.read().decode("utf-8", errors="replace"),
                        response.headers.get("Location"),
                    )
            except (URLError, OSError, HTTPException) as exc:
                raise NetBooterError(
                    f"PDU HTTP request failed ({type(exc).__name__}); "
                    "check PDU connectivity and request timeout"
                ) from None
            if result.status not in (301, 302, 303, 307, 308):
                return result
            if not follow_redirects:
                return result
            if not result.location:
                raise NetBooterError("PDU redirect has no Location header")
            url = urljoin(url, result.location)
            if result.status in (301, 302, 303):
                payload = None
        raise NetBooterError("Too many PDU HTTP redirects")

    def identify(self) -> str:
        """Return the device family, probing only when pdu_type is auto."""
        if self._type != "auto":
            return self._type
        # Some NP-05 devices only identify themselves after the first request.
        for _ in range(2):
            root = self._request("/", basic_auth=True, follow_redirects=False)
            if "NP-05" in root.text:
                self._type = "netbooter"
                return self._type
            if "IP9258" in root.text:
                self._type = "ip9258"
                return self._type
            if root.status == 303:
                self._type = "apc"
                return self._type
        page = self._top_login()
        if re.search(r"var\s+socketchecked\s*=\s*new\s+Array", page):
            self._type = "toppdu"
            return self._type
        raise NetBooterError("Unrecognized PDU; expected NetBooter, TopPDU, IP9258 or APC")

    @staticmethod
    def _outlets(outlets: Outlets) -> tuple[int, ...]:
        if isinstance(outlets, bool):
            raise ValueError("Outlets must be positive one-based integers")
        values = (
            [outlets] if isinstance(outlets, int)
            else outlets.split() if isinstance(outlets, str)
            else list(outlets)
        )
        numbers = []
        for value in values:
            if isinstance(value, bool) or not re.fullmatch(r"[0-9]+", str(value)):
                raise ValueError("Outlets must be positive one-based integers")
            number = int(value)
            if number <= 0:
                raise ValueError("Outlets must be positive one-based integers")
            numbers.append(number)
        if not numbers:
            raise ValueError("At least one outlet is required")
        return tuple(dict.fromkeys(numbers))

    def status(self, outlets: Outlets) -> dict[int, bool]:
        """Read each requested outlet; True means ON, False means OFF."""
        numbers = self._outlets(outlets)
        self.identify()
        return {outlet: self._get(outlet) for outlet in numbers}

    def set_power(self, outlets: Outlets, powered: bool) -> dict[int, bool]:
        """Set outlets sequentially and verify each one, raising on failure."""
        if not isinstance(powered, bool):
            raise ValueError("powered must be True (ON) or False (OFF)")
        numbers = self._outlets(outlets)
        self.identify()
        for outlet in numbers:
            if self._get(outlet) == powered:
                continue
            self._set(outlet, powered)
            deadline = time.monotonic() + self._verify_timeout
            while self._get(outlet) != powered:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise NetBooterError(
                        f"PDU outlet {outlet} did not become {'ON' if powered else 'OFF'}"
                    )
                time.sleep(min(self._poll_interval, remaining))
            LOGGER.info("PDU outlet %s is %s", outlet, "ON" if powered else "OFF")
        return dict.fromkeys(numbers, powered)

    def _top_login(self) -> str:
        return self._request(
            "/",
            data={
                "login_username": self._username,
                "login_password": self._password,
                "login_but": b"\xb5\xc7 \xc2\xbc",
            },
        ).text

    def _apc_session(self) -> str:
        if self._session is None:
            initial = self._request("/Forms/login1", follow_redirects=False)
            match = re.search(r"/NMC/[0-9a-zA-Z+]+/", initial.location or initial.text)
            if match is None:
                raise NetBooterError("APC did not provide a login session")
            login = self._request(
                f"{match.group()}Forms/login1",
                data={
                    "prefLanguage": "00000000",
                    "login_username": self._username,
                    "login_password": self._password,
                    "submit": "Log On",
                },
                follow_redirects=False,
            )
            location = login.location or ""
            session = re.search(r"/NMC/[0-9a-zA-Z+]+/", location)
            if session is None or "login" in location.lower():
                raise NetBooterError("APC authentication failed")
            self._session = session.group()
        return self._session

    def _get(self, outlet: int) -> bool:
        if self._type == "netbooter":
            text = self._request("/status.xml", basic_auth=True).text
            try:
                state = ElementTree.fromstring(text).findtext(f".//rly{outlet - 1}")
            except ElementTree.ParseError:
                raise NetBooterError("Invalid NetBooter status XML") from None
            if state is not None and state.strip() in ("0", "1"):
                return state.strip() == "1"
        elif self._type == "toppdu":
            page = self._top_login()
            match = re.search(r"var\s+socketchecked\s*=\s*new\s+Array\s*\(([^)]*)\)", page)
            if match is not None:
                states = [value.strip().strip("'\"") for value in match.group(1).split(",")]
                if outlet <= len(states) and states[outlet - 1] in ("0", "1"):
                    return states[outlet - 1] == "1"
        elif self._type == "ip9258":
            page = self._request("/set.cmd?cmd=getpower", basic_auth=True).text
            state = re.search(rf"(?<!\w)p6{outlet}=([01])(?!\d)", page)
            if state is not None:
                return state.group(1) == "1"
        elif self._type == "apc":
            session = self._apc_session()
            page = self._request(f"{session}ol_single.htm?outlet={outlet}").text
            states = re.findall(r"""(?:off|on)["']\s*>\s*(Off|On)\b""", page)
            if len(set(states)) == 1:
                return states[0] == "On"
        raise NetBooterError(f"Cannot read {self._type} outlet {outlet} state")

    def _set(self, outlet: int, powered: bool) -> None:
        if self._type == "netbooter":
            self._request(
                f"/cmd.cgi?rly={outlet - 1}", basic_auth=True, follow_redirects=False
            )
        elif self._type == "toppdu":
            username = self._username
            password = self._password
            if any(char in username + password for char in ";\r\n"):
                raise ValueError("TopPDU credentials contain unsupported cookie characters")
            self._request(
                "/",
                headers={"Cookie": f"cookie_username={username}; cookie_password={password}"},
                data={
                    "save_handcontrol_btn": b"\xbf\xd8\xd6\xc6",
                    "radio_function": "0" if powered else "1",
                    f"socket_check{outlet}": "on",
                },
            )
        elif self._type == "ip9258":
            self._request(
                f"/set.cmd?cmd=setpower+p6{outlet}={int(powered)}",
                basic_auth=True,
                follow_redirects=False,
            )
        elif self._type == "apc":
            session = self._apc_session()
            self._request(f"{session}outlctrl.htm")
            self._request(
                f"{session}Forms/outlctrl1",
                data={
                    "outlet_control_option": "01000000" if powered else "03000000",
                    "OL_Cntrl_Col1_Btn": f"?{outlet}",
                    "submit": "Next >>",
                },
            )
            for _ in range(10):
                page = self._request(f"{session}rpduconf.htm").text
                if "The selected outlet(s) will be" in page:
                    break
            else:
                raise NetBooterError("APC did not confirm the requested outlet operation")
            self._request(f"{session}Forms/rpduconf1", data={"submit": "Apply"})
        else:
            raise NetBooterError("PDU type has not been identified")
