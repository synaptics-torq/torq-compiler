# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests of --test-cache-require (torq.testing.versioned_fixtures): a required fixture comes from the
store, or the test fails instead of computing it."""

import pytest

pytestmark = pytest.mark.ci

pytest_plugins = ["pytester"]

_TEST_FILE = """
import pytest
from torq.testing.versioned_fixtures import versioned_cached_data_fixture

@versioned_cached_data_fixture
def answer(request):
    return 42

def test_answer(answer):
    assert answer.data == 42
"""


@pytest.fixture
def run(pytester, tmp_path, monkeypatch):
    # the stores of the session that runs these tests (e.g. a CI job's) are not the test's
    for name in ("TORQ_REMOTE_CACHE_READ", "TORQ_REMOTE_CACHE_WRITE", "TORQ_TEST_CACHE_REQUIRE"):
        monkeypatch.delenv(name, raising=False)
    pytester.makepyfile(test_require=_TEST_FILE)
    store = tmp_path / "store"
    store.mkdir()
    sessions = iter(range(100))

    def run(*args):
        # a local cache of its own for each session, as in a CI job
        return pytester.runpytest_subprocess("-p", "torq.testing.versioned_fixtures",
                                             "-o", f"cache_dir={tmp_path / f'cache{next(sessions)}'}", *args)

    return run, store


def test_required_fixture_is_fetched(run):
    run, store = run
    run(f"--remote-cache-write={store}").assert_outcomes(passed=1)
    run(f"--remote-cache-read={store}", "--test-cache-require=answer").assert_outcomes(passed=1)


def test_required_fixture_missing_fails(run):
    run, store = run
    result = run(f"--remote-cache-read={store}", "--test-cache-require=answer")
    result.assert_outcomes(errors=1)
    result.stdout.fnmatch_lines(["*answer is not in the test cache*"])


def test_other_fixtures_are_computed(run):
    run, store = run
    run(f"--remote-cache-read={store}", "--test-cache-require=something_else").assert_outcomes(passed=1)


@pytest.mark.parametrize("args", [["--test-cache-require=answer"],
                                  ["--test-cache-require=answer", "--recompute-cache", "--remote-cache-read=STORE"]])
def test_usage_errors(run, args):
    run, store = run
    result = run(*[a.replace("STORE", str(store)) for a in args])
    assert result.ret == pytest.ExitCode.USAGE_ERROR
    result.stderr.fnmatch_lines(["*--test-cache-require*"])
