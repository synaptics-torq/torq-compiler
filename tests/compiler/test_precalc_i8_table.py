"""PreCalcI8TablePattern must precompute an i8 region whose activation is read through a
broadcast map: the elementwise broadcasts are only materialized after OptimizeLinalgForTorq, so
the multiply of the ConvNeXt LayerNorm scale reads its [1,H,W,1] activation as [1,H,W,C].
Left as ops, its i32 intermediates are a whole [1,H,W,C] tensor (the full convnext_tiny then
failed LRAM allocation on SL2610)."""

import re
import subprocess

import pytest

from torq.testing.iree import MODELS_DIR

CASE = MODELS_DIR / "tosa_ops" / "precalc-i8-table-broadcast.mlir"
PASS = "torq-optimize-linalg-for-torq"


def dispatch_after_optimize(torq_compiler, tmp_path, *flags):
    cmd = [
        str(torq_compiler.file_path),
        str(CASE),
        "-o",
        str(tmp_path / "model.vmfb"),
        "--torq-hw=SL2610",
        f"--mlir-print-ir-after={PASS}",
        *flags,
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"
    dumps = [d for d in proc.stderr.split("// -----// IR Dump After") if "func.func @main_dispatch" in d]
    assert dumps, f"no dump of the dispatch after {PASS}"
    return dumps[-1]


@pytest.mark.ci
def test_broadcast_region_becomes_one_table(torq_compiler, tmp_path):
    dump = dispatch_after_optimize(torq_compiler, tmp_path)
    assert "arith.muli" not in dump, f"the region was not precomputed:\n{dump}"
    tables = re.findall(r"tensor\.extract %\S+\[%\S+\] : tensor<256xi8>", dump)
    assert len(tables) == 1, f"expected one table lookup:\n{dump}"
    # The table lowering reads a dense input of its output's shape, so the lookup runs on the
    # [1,8,8,1] activation and its result is broadcast, through the map the multiply used.
    assert re.search(r"tensor<256xi8>.*?\} -> tensor<1x8x8x1xi8>", dump, re.S), dump
    assert "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>" in dump, dump


@pytest.mark.ci
def test_broadcast_region_kept_when_disabled(torq_compiler, tmp_path):
    # Guards the case: without the table it is the broadcast multiply the pattern has to match.
    dump = dispatch_after_optimize(torq_compiler, tmp_path, "--torq-disable-precalc-i8-table")
    assert "arith.muli" in dump, dump
    assert "affine_map<(d0, d1, d2, d3) -> (d0, 0, 0, d3)>" in dump, dump
