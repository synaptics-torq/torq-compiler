# Copyright 2026 SYNAPTICS Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
"""
Cases that the C model CI job only compiles, because their run there is too slow.

The C model job runs the tests on boards emulated with QEMU, whose NPU is the C model (``sim``).
There, a run of a large model takes minutes: 260 to 290 s for the YOLO detectors at 640x640.
Under load, such a run can go past its runtime timeout, and the emulated board then stops
answering, so that the next test sent to it fails too.

tests/sim-compile-only.txt (and extras/tests/sim-compile-only.txt) list the cases whose run on
``sim`` takes over 100 s in CI, or whose whole test is slow while smaller cases check the same
computation, one pattern per line: test file name::test id, where * is the only wildcard. A test id
contains the chip, so a case can be listed for one chip only. The runtime is written as *, so that
the line also matches the case on hardware.

On the C model (``sim`` and ``host_sim``), a listed case is only compiled, unless
``--run-slow-model-sim`` is given: the C model job gives it only on pull requests with the
``run-slow-model-sim`` label, not in the merge queue or on pushes. To run one case locally, select
it with ``-k``: ``pytest --run-slow-model-sim -k convnext_tiny``.

The test function of a listed case takes its compile (``torq_compiled_model``) and its reference
as parameters, so that the compile and reference steps (torq.testing.steps) do them, calls
``compile_only_on_sim`` first, and gets its results with ``request.getfixturevalue`` only when that
returns false. The test then passes, so the case keeps its name and its compile-time estimates on
the dashboard. On hardware,
a listed case has the ``no_cmodel_run`` marker: the C model job usually stores no outputs for it,
so its outputs are compared with the framework reference only.
"""

import re
from pathlib import Path

import pytest

_LIST_NAME = "sim-compile-only.txt"

_listed_key = pytest.StashKey[set]()


def _load_patterns(rootdir: Path) -> list[re.Pattern]:
    """The patterns of tests/sim-compile-only.txt and extras/tests/sim-compile-only.txt."""
    patterns = []
    for path in (rootdir / "tests" / _LIST_NAME, rootdir / "extras" / "tests" / _LIST_NAME):
        try:
            lines = path.read_text().splitlines()
        except OSError:
            continue
        patterns += [line.strip() for line in lines if line.strip() and not line.startswith("#")]
    return [re.compile(".*".join(map(re.escape, p.split("*")))) for p in patterns]


def _is_listed(item, patterns) -> bool:
    module, test_name = item.nodeid.split("::", 1)
    name = f"{Path(module).name}::{test_name}"
    return any(p.fullmatch(name) for p in patterns)


def pytest_addoption(parser):
    parser.addoption(
        "--run-slow-model-sim",
        action="store_true",
        default=False,
        help=f"Run on sim and host_sim the cases of tests/{_LIST_NAME}, which are otherwise only "
             "compiled there (select one with -k)",
    )


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]):
    patterns = _load_patterns(Path(config.rootpath))
    listed = {item.nodeid for item in items if _is_listed(item, patterns)}
    for item in items:
        if item.nodeid in listed:
            item.add_marker(pytest.mark.no_cmodel_run)
    config.stash[_listed_key] = listed


def compile_only_on_sim(request) -> bool:
    """
    At the start of a test function: true if its case is only compiled (see the module), after
    compiling it. The test function then returns without getting its results.
    """
    if request.node.nodeid not in request.config.stash.get(_listed_key, set()):
        return False
    if request.config.getoption("--run-slow-model-sim"):
        return False
    runtime_hw_type = request.getfixturevalue("runtime_hw_type").data
    if runtime_hw_type not in ("sim", "host_sim"):
        return False
    request.getfixturevalue("torq_compiled_model")
    # as torq_results does, so that the dashboard files the test as before
    record_property = request.getfixturevalue("record_property")
    record_property("runtime_hw_type", runtime_hw_type)
    record_property("runtime_target", request.getfixturevalue("chip_config").data.get("chip_name"))
    print(f"Only compiled: its run on the C model is too slow for CI (tests/{_LIST_NAME}). "
          "--run-slow-model-sim runs it.")
    return True
