"""Exercise the compiler-side requirements for cross-dispatch chaining."""

import os
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

MODEL = Path(__file__).parents[1] / "testdata" / "linalg_ops" / "add-two-steps-1x64-bf16.mlir"

COMPILE_OPTIONS = [
    "--torq-hw=SL2610",
    "--torq-target-host-triple=native",
    "--torq-disable-host",
    "--torq-disable-css",
    "--torq-disable-dispatch-fusion",
    "--torq-nss-block-size=3",
]

CHAIN_RE = re.compile(r"^\[chain\] (\S+) -> (\S+): (.+)$", re.MULTILINE)
HOST_CHAINABLE = ("OK", "FAIL not_attachable")


def _bf16(values):
    return (np.asarray(values, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16)


@pytest.mark.ci
@pytest.mark.host_sim_smoke
def test_two_step_boundary_is_chainable(torq_compiler, torq_runtime, tmp_path):
    vmfb = tmp_path / "add-two-steps.vmfb"
    compiled = subprocess.run(
        [str(torq_compiler.file_path), str(MODEL), "-o", str(vmfb), *COMPILE_OPTIONS],
        capture_output=True,
        text=True,
    )
    if compiled.returncode != 0:
        pytest.fail(f"torq-compile failed:\n{compiled.stderr[-4000:]}")

    x = np.arange(64, dtype=np.float32) * 0.25 - 4.0
    input_file = tmp_path / "input.bin"
    expected_file = tmp_path / "expected.bin"
    _bf16(x).tofile(input_file)
    _bf16(x + 1.5).tofile(expected_file)

    run = subprocess.run(
        [
            str(torq_runtime.file_path),
            f"--module={vmfb}",
            "--function=main",
            f"--input=1x64xbf16=@{input_file}",
            f"--expected_output=1x64xbf16=@{expected_file}",
            "--torq_hw_type=sim",
        ],
        capture_output=True,
        text=True,
        env={**os.environ, "TORQ_CHAIN_DEBUG": "1"},
    )
    assert run.returncode == 0, f"torq-run-module failed:\n{run.stdout}\n{run.stderr[-4000:]}"

    boundaries = CHAIN_RE.findall(run.stderr)
    assert boundaries, f"no [chain] verdict printed:\n{run.stderr[-4000:]}"

    report = "\n".join(f"  {a} -> {b}: {verdict}" for a, b, verdict in boundaries)
    assert any(verdict in HOST_CHAINABLE for _, _, verdict in boundaries), (
        "no dispatch boundary passes the compiled-code checks; the host C model cannot attach "
        f"bindings zero-copy, but it must reach not_attachable:\n{report}"
    )
