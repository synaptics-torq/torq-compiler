# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Tests that the torq.testing plugin loads the optional frameworks only when a test uses them
(torq.testing._lazy_import)."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.ci

_REPO_ROOT = Path(__file__).resolve().parents[2]

# Collects a test that uses none of the frameworks, then lists the ones the session loaded.
_COLLECT_AND_CHECK = """
import sys
import pytest
result = pytest.main([
    "--collect-only",
    "tests/ops/test_linalg_ops.py",
    "-k", "asr-i16-scalar.mlir and not cpu",
])
assert result == pytest.ExitCode.OK, result
loaded = [name for name in ("tensorflow", "jax", "onnxruntime.quantization", "torch", "pandas")
          if name in sys.modules]
assert not loaded, f"loaded by the collection: {loaded}"
"""


def test_optional_frameworks_are_deferred_until_use():
    # The inner session must not upload its results to the dashboard (TORQ_PERF_SERVER), nor take
    # the options or the xdist worker identity of this session (PYTEST_*).
    env = {name: value for name, value in os.environ.items()
           if name not in ("TORQ_PERF_SERVER", "TORQ_PERF_SERVER_TOKEN")
           and not name.startswith("PYTEST_")}
    env["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    subprocess.run([sys.executable, "-c", _COLLECT_AND_CHECK], cwd=_REPO_ROOT, env=env, check=True)
