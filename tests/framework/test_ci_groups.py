# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests of the fast and slow groups (--torq-group, torq.testing.ci_groups) and of the script that
updates their lists (scripts/update_slow_tests.py)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.ci

pytest_plugins = ["pytester"]

_SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "update_slow_tests.py"

_TEST_FILE = """
def test_a(): pass
def test_b(): pass
def test_c(): pass
"""


@pytest.fixture
def run(pytester):
    pytester.makepyfile(test_groups=_TEST_FILE)
    tests = pytester.path / "tests"
    tests.mkdir()
    (tests / "slow-compile.txt").write_text("# header\ntest_groups.py::test_a  # compile 70 s\n")
    (tests / "slow-simulate.txt").write_text("test_groups.py::test_b\n")

    def run(*args):
        return pytester.runpytest_subprocess("-p", "torq.testing.steps", "-p", "torq.testing.ci_groups", *args)

    return run


@pytest.mark.parametrize("args, passed", [
    ([], ["test_a", "test_b", "test_c"]),
    (["--torq-group=slow"], ["test_a", "test_b"]),  # either list without a step
    (["--torq-group=fast"], ["test_c"]),
    (["--torq-group=slow", "--torq-step=simulate"], ["test_b"]),
    (["--torq-group=fast", "--torq-step=simulate"], ["test_a", "test_c"]),
])
def test_groups_select_the_listed_tests(run, args, passed):
    result = run("-v", *args)
    result.assert_outcomes(passed=len(passed))
    for name in passed:
        result.stdout.fnmatch_lines([f"*::{name} PASSED*"])


def _timings(compile_seconds, computed=True, peak_mb=None):
    test = {"steps": [["fixture torq_compiled_model_dir", compile_seconds]],
            "step_peak_rss_mb": [["fixture torq_compiled_model_dir", peak_mb]] if peak_mb else []}
    if computed:
        test["computed"] = ["torq_compiled_model_dir"]
    return test


def test_script_updates_the_lists(tmp_path):
    tests = tmp_path / "tests"
    tests.mkdir()
    listed = "test_m.py::test_f[{}-*-sl2610-v1]"
    (tests / "slow-compile.txt").write_text(
        "# header\n\n" + "\n".join(listed.format(c) for c in ("now_fast", "no_data", "fetched")) +
        "\ntest_m.py::test_f[by_hand*]\n")
    timings = {f"tests/models/test_m.py::test_f[{case}-sim-sl2610-v1]": t for case, t in {
        "slow": _timings(70), "big": _timings(10, peak_mb=4000), "fast": _timings(10),
        "now_fast": _timings(10), "fetched": _timings(10, computed=False),
        "by_hand_fast": _timings(10)}.items()}
    path = tmp_path / "step_timings.json"
    path.write_text(json.dumps(timings))
    subprocess.run([sys.executable, str(_SCRIPT), "--root", str(tmp_path), "--step-timings", str(path)],
                   check=True)

    lines = (tests / "slow-compile.txt").read_text().splitlines()
    assert lines[:2] == ["# header", ""]
    entries = {line.split("#")[0].strip(): line for line in lines[2:]}
    assert set(entries) == {listed.format("slow"), listed.format("big"), listed.format("no_data"),
                            listed.format("fetched"), "test_m.py::test_f[by_hand*]"}
    assert entries[listed.format("slow")].endswith("# compile 70 s")
    assert entries[listed.format("big")].endswith("# compile 10 s, 4000 MB")
