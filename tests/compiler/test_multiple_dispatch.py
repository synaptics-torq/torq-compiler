"""A model that compiles to several dispatches, so the runtime command buffer holds more than one.

The interesting shape for the deferred command buffer is several dispatches in one
command buffer; everything else in the suite is a single fused dispatch. Two adds in
a row would normally be fused into one dispatch, so the fusion is turned off here and
the model keeps them separate.
"""

import re
import subprocess
from pathlib import Path

import pytest

MODEL = Path(__file__).parents[1] / "testdata" / "linalg_ops" / "add-two-steps-1x64-bf16.mlir"

# Fusion would merge the two adds into one dispatch; with it off they stay apart.
FUSION_OFF = ["--torq-disable-dispatch-fusion"]

DISPATCH_RE = re.compile(r"flow\.dispatch @(\S+)")


def _flow(torq_compiler, extra_options):
    cmd = [
        str(torq_compiler.file_path),
        str(MODEL),
        "-o",
        "-",
        "--compile-to=flow",
        "--torq-hw=SL2610",
        "--torq-target-host-triple=native",
        "--torq-disable-host",
        "--torq-disable-css",
        *extra_options,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        pytest.fail(f"torq-compile failed:\n{result.stderr[-4000:]}")
    return [m for m in DISPATCH_RE.findall(result.stdout)]


def _compute(dispatches):
    return [d for d in dispatches if "elementwise" in d]


@pytest.mark.ci
def test_two_ops_form_two_dispatches(torq_compiler):
    dispatches = _flow(torq_compiler, FUSION_OFF)
    compute = _compute(dispatches)
    assert len(compute) == 2, f"expected the two adds as two dispatches, got {dispatches}"


@pytest.mark.ci
def test_fusion_is_what_merges_them(torq_compiler):
    """Without the flag the model is one dispatch, which is why the case above sets it."""
    dispatches = _flow(torq_compiler, [])
    assert len(_compute(dispatches)) < 2, f"expected the fused default, got {dispatches}"
