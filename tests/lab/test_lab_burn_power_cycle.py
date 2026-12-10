# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import subprocess
from unittest.mock import Mock, call

import pytest

from torq.lab import burn
from torq.lab.burn import tool
from torq.lab.pipeline.remote import ADBCommandRunner, RemoteCommandError


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


def _adb_result(stdout, returncode=0, stderr=""):
    return subprocess.CompletedProcess(
        ["adb", "devices"], returncode, stdout=stdout, stderr=stderr
    )


def test_netbooter_ac_cycle_uses_native_pdu_and_keeps_timings(monkeypatch):
    pdu = Mock()
    controller = Mock()
    controller.return_value.__enter__ = Mock(return_value=pdu)
    controller.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(tool, "NetBooter", controller)
    sleeps = []
    monkeypatch.setattr(tool.time, "sleep", sleeps.append)

    burn.netbooter_ac_cycle(
        "pdu.example",
        2,
        delay=3,
        power_off_delay=5,
        power_on_delay=15,
        username="test-user",
        password="test-password",
        pdu_type="ip9258",
        http_timeout=3,
    )

    controller.assert_called_once_with(
        "pdu.example", "test-user", "test-password",
        pdu_type="ip9258", timeout=3,
    )
    assert pdu.set_power.call_args_list == [call(2, False), call(2, True)]
    assert sleeps == [5, 15, 3]

    pdu.reset_mock()
    sleeps.clear()
    burn.netbooter_ac_cycle("pdu.example", 2)
    assert pdu.set_power.call_args_list == [call(2, False), call(2, True)]
    assert sleeps == [20, 20]


def test_netbooter_ac_cycle_stops_if_power_off_fails(monkeypatch):
    pdu = Mock()
    pdu.set_power.side_effect = burn.NetBooterError("PDU unreachable")
    controller = Mock()
    controller.return_value.__enter__ = Mock(return_value=pdu)
    controller.return_value.__exit__ = Mock(return_value=False)
    monkeypatch.setattr(tool, "NetBooter", controller)
    sleep = Mock()
    monkeypatch.setattr(tool.time, "sleep", sleep)

    with pytest.raises(burn.NetBooterError, match="PDU unreachable"):
        burn.netbooter_ac_cycle("pdu.example", 2)

    pdu.set_power.assert_called_once_with(2, False)
    sleep.assert_not_called()


def test_netbooter_ac_cycle_and_wait_for_adb_retries_until_target_is_online(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(tool.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(tool.time, "sleep", clock.sleep)
    cycle = Mock()
    monkeypatch.setattr(tool, "netbooter_ac_cycle", cycle)
    list_devices = Mock(
        side_effect=[
            _adb_result("Starting ADB server\n", returncode=1, stderr="server starting"),
            _adb_result("List of devices attached\nboard-1 unauthorized\n"),
            _adb_result("List of devices attached\nboard-1 device\n"),
        ]
    )
    monkeypatch.setattr(ADBCommandRunner, "list_devices", list_devices)

    result = burn.netbooter_ac_cycle_and_wait_for_adb(
        "pdu.example",
        2,
        "board-1",
        power_off_delay=4,
        initial_boot_wait=10,
        adb_timeout=30,
        adb_poll_interval=3,
        env_script="/etc/jenkins/env_config.sh",
        username="test-user",
        password="test-password",
        pdu_type="apc",
        http_timeout=3,
    )

    assert result.returncode == 0
    cycle.assert_called_once_with(
        "pdu.example",
        2,
        power_off_delay=4,
        power_on_delay=0,
        username="test-user",
        password="test-password",
        pdu_type="apc",
        http_timeout=3,
    )
    assert list_devices.call_args_list == [
        call(timeout=5, env_script="/etc/jenkins/env_config.sh"),
        call(timeout=5, env_script="/etc/jenkins/env_config.sh"),
        call(timeout=5, env_script="/etc/jenkins/env_config.sh"),
    ]
    assert clock.now == 16


def test_netbooter_ac_cycle_and_wait_for_adb_reports_timeout_and_last_result(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr(tool.time, "monotonic", clock.monotonic)
    monkeypatch.setattr(tool.time, "sleep", clock.sleep)
    monkeypatch.setattr(tool, "netbooter_ac_cycle", Mock())

    monkeypatch.setattr(
        ADBCommandRunner,
        "list_devices",
        Mock(return_value=_adb_result("List of devices attached\nother-board device\n")),
    )

    with pytest.raises(TimeoutError) as error:
        burn.netbooter_ac_cycle_and_wait_for_adb(
            "pdu.example",
            2,
            "board-1",
            initial_boot_wait=2,
            adb_timeout=7,
            adb_poll_interval=2,
            adb_check_timeout=3,
        )
    assert "board-1" in str(error.value)
    assert "3 checks" in str(error.value)
    assert "other-board" in str(error.value)
    assert clock.now == 7


def test_netbooter_ac_cycle_and_wait_for_adb_propagates_remote_command_errors(monkeypatch):
    monkeypatch.setattr(tool, "netbooter_ac_cycle", Mock())
    error = RemoteCommandError("adb devices", "adb executable was not found")
    monkeypatch.setattr(ADBCommandRunner, "list_devices", Mock(side_effect=error))

    with pytest.raises(RemoteCommandError, match="adb executable was not found"):
        burn.netbooter_ac_cycle_and_wait_for_adb(
            "pdu.example",
            2,
            "board-1",
            initial_boot_wait=0,
            adb_timeout=10,
        )


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"adb_serial": ""}, "adb_serial is required"),
        ({"adb_timeout": 0}, "adb_timeout must be a finite positive number"),
        (
            {"initial_boot_wait": 5, "adb_timeout": 5},
            "initial_boot_wait must be less than adb_timeout",
        ),
        ({"adb_timeout": float("nan")}, "adb_timeout must be a finite positive number"),
    ],
)
def test_netbooter_ac_cycle_and_wait_for_adb_validates_options(kwargs, message):
    args = {"netbooter_ip": "pdu.example", "outlet": 2, "adb_serial": "board-1"}
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        burn.netbooter_ac_cycle_and_wait_for_adb(**args)
