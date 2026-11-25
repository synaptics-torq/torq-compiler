"""Runs the lit tests in tests/compiler/lit, one pytest case per file."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from torq.testing.iree import BUILD_DIR

LIT_DIR = Path(__file__).parent / "lit"


@pytest.mark.ci
@pytest.mark.parametrize("test", sorted(LIT_DIR.glob("*.mlir")), ids=lambda p: p.name)
def test_lit(torq_compiler, test):
    # iree-opt sits next to torq-compile. FileCheck ships next to it in a host release, comes
    # from the LLVM build in a dev tree, and from the system LLVM (unversioned only under
    # /usr/lib/llvm-*/bin) when torq-compile comes from the wheel. `not` is a lit builtin.
    tools = [
        Path(torq_compiler.file_path).parent,
        BUILD_DIR / "third_party/iree/llvm-project/bin",
        *sorted(Path("/usr/lib").glob("llvm-*/bin"), reverse=True),
    ]
    env = {**os.environ, "PATH": os.pathsep.join([*map(str, tools), os.environ["PATH"]])}
    result = subprocess.run(
        [sys.executable, "-c", "from lit.main import main; main()", "-v", str(test)],
        capture_output=True, text=True, env=env, timeout=120,
    )
    assert result.returncode == 0, result.stdout + result.stderr
