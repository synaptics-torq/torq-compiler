# Copyright 2026 SYNAPTICS Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""
The fast and slow groups of the tests (--torq-group), so that a CI job can run the slow or
memory-hungry steps on a few workers, and the others on many.

tests/slow-compile.txt lists the tests whose compile is slow or needs much memory, and
tests/slow-simulate.txt those whose run is slow (with extras/tests/slow-compile.txt and
extras/tests/slow-simulate.txt for the extras tests). One pattern per line: test file name::test
id, where * is the only wildcard, as in tests/sim-compile-only.txt; a # starts a comment. The
lists are kept by hand, and scripts/update_slow_tests.py updates them from the step timings
(--torq-step-timings) of a CI job or a local run.

--torq-group=slow keeps the listed tests and deselects the others; fast does the reverse. The list
is the one of the step (--torq-step): compile or simulate; with the other steps, a test is slow if
either list has it.
"""

import re
from pathlib import Path

import pytest

LISTS = {"compile": "slow-compile.txt", "simulate": "slow-simulate.txt"}


def pytest_addoption(parser):
    parser.addoption("--torq-group", choices=("fast", "slow"), default=None,
                     help="Run only the slow tests of the step (tests/slow-compile.txt or "
                          "tests/slow-simulate.txt), or only the others (fast)")


def load_patterns(rootdir, list_name):
    """The patterns of tests/<list_name> and extras/tests/<list_name>, without their comments."""
    patterns = []
    for path in (Path(rootdir) / "tests" / list_name, Path(rootdir) / "extras" / "tests" / list_name):
        try:
            lines = path.read_text().splitlines()
        except OSError:
            continue
        patterns += [line.split("#", 1)[0].strip() for line in lines]
    return [re.compile(".*".join(map(re.escape, p.split("*")))) for p in patterns if p]


def list_name(nodeid):
    """How the lists name a test: its file name (without the folders) and its id."""
    module, test_name = nodeid.split("::", 1)
    return f"{Path(module).name}::{test_name}"


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    group = config.getoption("--torq-group")
    if group is None:
        return
    step = config.getoption("--torq-step", default="all")
    names = [LISTS[step]] if step in LISTS else list(LISTS.values())
    patterns = [p for name in names for p in load_patterns(config.rootpath, name)]
    selected, deselected = [], []
    for item in items:
        slow = any(p.fullmatch(list_name(item.nodeid)) for p in patterns)
        (selected if slow == (group == "slow") else deselected).append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = selected
