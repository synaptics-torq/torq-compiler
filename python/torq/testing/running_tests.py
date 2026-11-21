# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Print unfinished tests and elapsed wall time on KeyboardInterrupt.

Tracks setup through teardown on the controller using events forwarded by xdist.
No option is needed. Hard termination (such as SIGKILL) cannot produce a report.
"""

import time

import pytest


class RunningTests:
    def __init__(self, config: pytest.Config):
        self.config = config
        self.running: dict[str, float] = {}

    def pytest_runtest_logstart(self, nodeid, location):
        self.running[nodeid] = time.monotonic()

    def pytest_runtest_logfinish(self, nodeid, location):
        self.running.pop(nodeid, None)

    def pytest_keyboard_interrupt(self, excinfo):
        terminal = self.config.pluginmanager.getplugin("terminalreporter")
        if terminal is None:
            return

        now = time.monotonic()
        terminal.write_sep("=", "Tests running at KeyboardInterrupt")
        if not self.running:
            terminal.write_line("No unfinished tests.")
        for nodeid, started in sorted(self.running.items(), key=lambda entry: entry[1]):
            terminal.write_line(f"{now - started:8.1f}s  {nodeid}")


def pytest_configure(config):
    if not hasattr(config, "workerinput"):
        config.pluginmanager.register(RunningTests(config))
