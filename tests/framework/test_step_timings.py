# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests of the peak memory of --torq-step-timings (torq.testing.step_timings): in the worker, and
in the processes it starts."""

import json

import pytest

pytestmark = pytest.mark.ci

pytest_plugins = ["pytester"]

# 300 MB made resident (every page touched), in the worker and in a child process
_ALLOCATE = "x = bytearray(300 << 20)\nfor i in range(0, len(x), 4096): x[i] = 1\nimport time; time.sleep(0.5)"

_TEST_FILE = f"""
import subprocess, sys, time
import pytest

_ALLOCATE = {_ALLOCATE!r}

@pytest.fixture
def small():
    time.sleep(0.3)

@pytest.fixture
def big():
    exec(_ALLOCATE)

@pytest.fixture
def child():
    subprocess.run([sys.executable, "-c", _ALLOCATE], check=True)

def test_memory(small, big, child):
    pass
"""


def test_peak_memory_of_steps_and_test(pytester, tmp_path):
    pytest.importorskip("psutil")
    pytester.makepyfile(test_memory=_TEST_FILE)
    out = tmp_path / "step_timings.json"
    pytester.runpytest_subprocess("-p", "torq.testing.step_timings",
                                  f"--torq-step-timings={out}").assert_outcomes(passed=1)

    results = json.loads(out.read_text())["test_memory.py::test_memory"]
    peaks = dict(results["step_peak_rss_mb"])
    assert peaks["fixture big"] >= peaks["fixture small"] + 250
    assert peaks["fixture child"] >= peaks["fixture small"] + 250
    assert results["peak_rss_mb"] >= peaks["fixture big"]
    # the times keep their format
    assert {name for name, _ in results["steps"]} == {"fixture small", "fixture big", "fixture child"}
