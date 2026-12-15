# Copyright 2026 SYNAPTICS Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""
One step of the model tests per session (--torq-step), so that CI can give each step a job of its
own, with the number of workers and the machine it needs:

- ``compile``: the Torq compile of each test (``torq_compiled_model``), then the test is skipped.
- ``reference``: its reference outputs (the fixtures named ``*reference_results``), then the
  test is skipped.
- ``simulate``: the whole test, with its compile and its references from the test cache, where
  the compile and reference steps stored them: one that isn't there fails the test instead of
  being computed, unless a fixture falls back to another result, as in the reference step (see
  ``versioned_fixtures.cached_only``).
- ``all`` (the default): the whole test, computing what isn't in the cache.

A test takes part in the compile and reference steps through the fixtures it takes as parameters,
directly or through other fixtures. One that it gets in its body with ``request.getfixturevalue``
is computed in the simulate step. A test with no compile (or no reference) is skipped by that step
and runs in the simulate step.
"""

import pytest

from .versioned_fixtures import cached_only

_STEPS = ("all", "compile", "reference", "simulate")

# the compile fixtures, by preference: torq_compiled_model also records the compile measurements
_COMPILE_FIXTURES = ("torq_compiled_model", "torq_compiled_model_dir")


def pytest_addoption(parser):
    parser.addoption("--torq-step", choices=_STEPS, default="all",
                     help="Do one step of the model tests: compile or reference (then skip the "
                          "test), or simulate (the whole test, with its compile and references "
                          "from the test cache); all (default): the whole test")


def _step_fixtures(names):
    """The compile fixture and the reference fixtures among the fixtures of a test."""
    compile_fixtures = [name for name in _COMPILE_FIXTURES if name in names][:1]
    reference_fixtures = sorted(name for name in names if name.endswith("reference_results"))
    return compile_fixtures, reference_fixtures


@pytest.fixture(autouse=True)
def torq_test_step(request):
    """Does the step of --torq-step: autouse, so before the other fixtures of the test."""
    step = request.config.getoption("--torq-step")
    if step == "all":
        return
    compile_fixtures, reference_fixtures = _step_fixtures(request.fixturenames)
    if step == "simulate":
        with cached_only(request):
            for name in compile_fixtures + reference_fixtures:
                request.getfixturevalue(name)
        return
    fixtures = compile_fixtures if step == "compile" else reference_fixtures
    if not fixtures:
        pytest.skip(f"no {step} step")
    for name in fixtures:
        request.getfixturevalue(name)
    pytest.skip(f"{step} step done")
