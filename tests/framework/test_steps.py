# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests of --torq-step (torq.testing.steps): sessions that each do one step of the tests, and share
their results through a store, as the CI jobs do."""

import pytest

pytestmark = pytest.mark.ci

pytest_plugins = ["pytester"]

# a model test (compile, reference, run) and a test with none of them; each computation is logged
_TEST_FILE = """
import os
import pytest
from torq.testing.versioned_fixtures import versioned_cached_data_fixture

def _log(what):
    with open(os.environ["STEPS_LOG"], "a") as f:
        f.write(what + "\\n")

@versioned_cached_data_fixture
def torq_compiled_model_dir(request):
    _log("compile")
    return "vmfb"

@pytest.fixture
def torq_compiled_model(torq_compiled_model_dir):
    return torq_compiled_model_dir.data

@versioned_cached_data_fixture
def tflite_reference_results(request):
    _log("reference")
    return [1]

@pytest.fixture
def torq_results(torq_compiled_model):
    _log("run")
    return [1]

def test_model(torq_results, tflite_reference_results):
    assert torq_results == tflite_reference_results.data

def test_other():
    _log("other")
"""


@pytest.fixture
def run(pytester, tmp_path, monkeypatch):
    # the stores of the session that runs these tests (e.g. a CI job's) are not the test's
    for name in ("TORQ_REMOTE_CACHE_READ", "TORQ_REMOTE_CACHE_WRITE", "TORQ_TEST_CACHE_REQUIRE"):
        monkeypatch.delenv(name, raising=False)
    log = tmp_path / "log.txt"
    monkeypatch.setenv("STEPS_LOG", str(log))
    pytester.makepyfile(test_steps=_TEST_FILE)
    store = tmp_path / "store"
    store.mkdir()
    sessions = iter(range(100))

    def run(*args):
        """Runs a session, with a local cache of its own as in a CI job: the result and what it computed."""
        log.write_text("")
        result = pytester.runpytest_subprocess(
            "-p", "torq.testing.versioned_fixtures", "-p", "torq.testing.steps", "-rs",
            "-o", f"cache_dir={tmp_path / f'cache{next(sessions)}'}", *[a.replace("STORE", str(store)) for a in args])
        return result, log.read_text().split()

    return run


def test_all_steps_by_default(run):
    result, computed = run()
    result.assert_outcomes(passed=2)
    assert sorted(computed) == ["compile", "other", "reference", "run"]


def test_steps_share_their_results(run):
    result, computed = run("--torq-step=compile", "--remote-cache-write=STORE")
    result.assert_outcomes(skipped=2)
    result.stdout.fnmatch_lines(["*compile step done*", "*no compile step*"])
    assert computed == ["compile"]

    result, computed = run("--torq-step=reference", "--remote-cache-write=STORE")
    result.assert_outcomes(skipped=2)
    result.stdout.fnmatch_lines(["*reference step done*", "*no reference step*"])
    assert computed == ["reference"]

    result, computed = run("--torq-step=simulate", "--remote-cache-read=STORE")
    result.assert_outcomes(passed=2)
    assert computed == ["run", "other"]


# a reference that falls back to another when the first can't be computed, like the llvm-cpu
# reference of test_torch_ops when llvm-cpu can't compile the model
_FALLBACK_FILE = """
import os
import pytest
from torq.testing.versioned_fixtures import versioned_cached_data_fixture

def _log(what):
    with open(os.environ["STEPS_LOG"], "a") as f:
        f.write(what + "\\n")

@versioned_cached_data_fixture
def torq_compiled_model_dir(request):
    _log("compile")
    return "vmfb"

@versioned_cached_data_fixture
def first_reference(request):
    _log("first")
    raise RuntimeError("can't compute it")

@versioned_cached_data_fixture
def second_reference(request):
    _log("second")
    return [1]

@pytest.fixture
def fallback_reference_results(request):
    try:
        return request.getfixturevalue("first_reference").data
    except Exception:
        return request.getfixturevalue("second_reference").data

def test_fallback(torq_compiled_model_dir, fallback_reference_results):
    _log("run")
    assert fallback_reference_results == [1]
"""


def test_simulate_falls_back_like_the_reference_step(run, pytester):
    pytester.makepyfile(test_fallback=_FALLBACK_FILE)
    run("--torq-step=compile", "--remote-cache-write=STORE", "test_fallback.py")
    result, computed = run("--torq-step=reference", "--remote-cache-write=STORE", "test_fallback.py")
    assert computed == ["first", "second"]
    # the first reference, which wasn't stored, falls back to the stored second one
    result, computed = run("--torq-step=simulate", "--remote-cache-read=STORE", "test_fallback.py")
    result.assert_outcomes(passed=1)
    assert computed == ["run"]


@pytest.mark.parametrize("missing", ["compile", "reference"])
def test_simulate_fails_without_the_earlier_steps(run, missing):
    done = "reference" if missing == "compile" else "compile"
    run(f"--torq-step={done}", "--remote-cache-write=STORE")
    result, computed = run("--torq-step=simulate", "--remote-cache-read=STORE")
    result.assert_outcomes(passed=1, errors=1)
    result.stdout.fnmatch_lines(["*is not in the test cache, and this session must not compute it*"])
    assert computed == ["other"]
