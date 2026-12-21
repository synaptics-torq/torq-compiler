import re
import subprocess

import pytest

from torq.testing.iree import MODELS_DIR


def _tile(torq_compiler, tmp_path, fixture, mode="only-patterns", extra=(), hw="SL2610"):
    output = tmp_path / f"{fixture}-{len(extra)}.mlir"
    # Use torq-compile's initialized dialect registry, but run only the isolated
    # preprocessing passes: no ONNX folding or later loop peeling can hide the
    # producer types and schedule being tested.
    passes = "torq-tile-and-fuse"
    if fixture == "conv-fallback":
        passes = "torq-mark-patterns-for-tile-and-fuse,torq-tile-and-fuse{slice-count=4}"
    result = subprocess.run(
        [
            str(torq_compiler.file_path),
            str(MODELS_DIR / "tiling" / f"{fixture}.mlir"),
            f"--torq-hw={hw}",
            "--compile-from=abi",
            "--compile-to=preprocessing",
            f"--iree-preprocessing-pass-pipeline=builtin.module(func.func({passes}))",
            f"--torq-tile-and-fuse-producers-fuse-mode={mode}",
            *extra,
            "-o", str(output),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    assert "failed to tile" not in result.stderr, result.stderr
    return output.read_text()


# LinalgSlicing slices some matmul tiles along N, which changes what fits LRAM. The tests of the
# one-slice tile choices disable it.
ONE_SLICE = ("--torq-disable-slicing",)


def _loop_steps(ir):
    constants = dict(re.findall(r"(%[\w]+) = arith.constant (\d+) : index", ir))
    steps = re.findall(r"scf.for %\w+ = %\w+ to %\w+ step (%\w+)", ir)
    return [int(constants[step]) for step in steps]


@pytest.mark.ci
@pytest.mark.parametrize("mode", ["max-producers", "only-patterns", "max-size"])
def test_fused_int8_weight_controls_loop_order(torq_compiler, tmp_path, mode):
    ir = _tile(torq_compiler, tmp_path, "matmul-fused-i8", mode, extra=ONE_SLICE)
    outer, inner = re.findall(r"scf.for (%\w+) =", ir)
    # The outer IV slices A's rows and the inner IV slices B's columns. Pricing
    # the live int8 source as bf16 reverses this order for this shape.
    assert f"tensor.extract_slice %arg0[{outer}, 0]" in ir
    assert f"tensor.extract_slice %arg1[0, {inner}]" in ir
    assert re.search(r"tensor.extract_slice %arg1.*tensor<800x800xi8>", ir)
    assert _loop_steps(ir) == [100, 192]


@pytest.mark.ci
@pytest.mark.parametrize("mode", ["max-producers", "only-patterns"])
def test_fused_extract_keeps_legacy_tile_shape(torq_compiler, tmp_path, mode):
    ir = _tile(torq_compiler, tmp_path, "matmul-fused-extract", mode, extra=ONE_SLICE)
    disabled = _tile(
        torq_compiler, tmp_path, "matmul-fused-extract", mode,
        extra=ONE_SLICE + ("--torq-disable-matmul-size-order", "--torq-disable-matmul-vector-align"),
    )
    assert "tensor.extract " in ir
    assert _loop_steps(ir) == _loop_steps(disabled)
    assert _loop_steps(ir) == [200, 89]


@pytest.mark.ci
@pytest.mark.parametrize("hw", ["SL2610", "SR200"])
def test_conv_fallback_preserves_spatial_minimum(torq_compiler, tmp_path, hw):
    # Check that memory-fitting fallback shrinks channels without regrowing the
    # spatial tile on either target. The exact channel size may change.
    # The four-slice pass override forces a channel floor of 16 on either target.
    # The first shrink pass reaches H=W=1 without fitting. The fallback must
    # reduce F below that floor and leave H=W=1 during grow-back. F depends on
    # LRAM capacity and the probe's buffer costs, so it is not fixed at four.
    ir = _tile(torq_compiler, tmp_path, "conv-fallback", hw=hw)
    steps = _loop_steps(ir)
    assert len(steps) == 3, steps
    channels, height, width = steps
    assert 0 < channels < 16
    assert (height, width) == (1, 1)
    # The weight is a function argument, so the probe charges its NPU layout transform; when F
    # doesn't divide the 16 channels, they end in a remainder tile of dynamic size.
    tile = channels if 16 % channels == 0 else "?"
    assert f"tensor<1x{tile}x1x1xbf16>" in ir


@pytest.mark.ci
def test_resident_lhs_selects_n_outer_loop_order(torq_compiler, tmp_path):
    ir = _tile(torq_compiler, tmp_path, "matmul-n-outer")
    outer, inner = re.findall(r"scf.for (%\w+) =", ir)
    # The outer IV slices B's columns and the inner IV slices A's rows.
    assert f"tensor.extract_slice %arg1[0, {outer}]" in ir
    assert f"tensor.extract_slice %arg0[{inner}, 0]" in ir
    disabled = _tile(
        torq_compiler, tmp_path, "matmul-n-outer", extra=("--torq-disable-matmul-loop-reorder",)
    )
    outer, inner = re.findall(r"scf.for (%\w+) =", disabled)
    assert f"tensor.extract_slice %arg0[{outer}, 0]" in disabled


@pytest.mark.ci
def test_matmul_that_fits_lram_is_tiled_to_the_matmul_budget(torq_compiler, tmp_path):
    # Control: with the whole LRAM as the matmul budget, each matmul fits and stays whole.
    whole = _tile(
        torq_compiler, tmp_path, "matmul-fits-lram-over-budget",
        extra=("--torq-prefetch-matmul-tile-budget-percent=100",),
    )
    assert "scf.for" not in whole
    # With the default budget, each matmul gets one loop along its columns.
    ir = _tile(torq_compiler, tmp_path, "matmul-fits-lram-over-budget")
    assert _loop_steps(ir) == [160, 256]


@pytest.mark.ci
def test_matmul_whose_budget_tile_splits_rows_stays_whole(torq_compiler, tmp_path):
    # The matmul tile budget would split the rows of the first matmul, so it fits against the
    # whole LRAM, where it stays whole. The second matmul gets the matmul tile budget.
    ir = _tile(torq_compiler, tmp_path, "matmul-rows-fit-lram-over-budget", extra=ONE_SLICE)
    assert _loop_steps(ir) == [192]
    assert "tensor.extract_slice %arg0[" not in ir


def _tiled_batch_matmul_operands(torq_compiler, tmp_path, fixture, hw="SL2610"):
    # Full pipeline: the isolated harness above sees a different LRAM budget for
    # this shape. Read the tiled operand shapes off the IR after tile-and-fuse.
    result = subprocess.run(
        [
            str(torq_compiler.file_path),
            str(MODELS_DIR / "tiling" / f"{fixture}.mlir"),
            f"--torq-hw={hw}", "--torq-disable-host", "--torq-disable-css",
            "--mlir-print-ir-after=torq-tile-and-fuse",
            "-o", str(tmp_path / f"{fixture}.vmfb"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    shapes = re.findall(
        r"linalg\.batch_matmul .*?ins\(.*?: tensor<([\dx?]+)xbf16>, tensor<([\dx?]+)xbf16>\)",
        result.stderr,
    )
    assert shapes, result.stderr[-2000:]
    return [tuple(None if d == "?" else int(d) for d in dims.split("x")) for dims in shapes[0]]


@pytest.mark.ci
@pytest.mark.parametrize("hw", ["SL2610", "SR200"])
@pytest.mark.parametrize(
    "fixture",
    [
        "batch-matmul-attention-qk",
        "batch-matmul-attention-av",
        # The tile is rooted on the head-merge transpose that consumes the matmul.
        "batch-matmul-transposed-output",
    ],
)
def test_batched_matmul_cuts_batch_first(torq_compiler, tmp_path, fixture, hw):
    # A batch cut re-streams nothing; an M or N cut re-streams the other operand. One matrix of
    # each product (640 KB) exceeds LRAM, and a batch-1 tile with the whole N keeps its B resident
    # across its M tiles, so no tile may span two batches.
    lhs, rhs = _tiled_batch_matmul_operands(torq_compiler, tmp_path, fixture, hw)
    assert lhs[0] == 1 and rhs[0] == 1, (lhs, rhs)


@pytest.mark.ci
@pytest.mark.parametrize("hw", ["SL2610", "SR200"])
def test_transposed_matmul_aligns_n_to_the_vector(torq_compiler, tmp_path, hw):
    # N is the matmul's RHS-only loop, not the last dim of the transposed root (that is M): the
    # N tile must be whole bf16 vectors (32 columns).
    lhs, rhs = _tiled_batch_matmul_operands(
        torq_compiler, tmp_path, "batch-matmul-transposed-n", hw
    )
    assert rhs[2] is not None and rhs[2] % 32 == 0, (lhs, rhs)


@pytest.mark.ci
def test_batched_matmul_m_tile_splits_evenly_between_slices(torq_compiler, tmp_path):
    # LinalgSlicing splits this batch-1 tile along M: the tiler keeps the M tile even (103 rows
    # otherwise), and the probe models the B tile both slices share (1 row otherwise).
    result = subprocess.run(
        [
            str(torq_compiler.file_path),
            str(MODELS_DIR / "tiling" / "batch-matmul-2x1024x128x1024.mlir"),
            "--torq-hw=SL2610", "--torq-disable-host", "--torq-disable-css",
            "--mlir-print-ir-after=torq-tile-and-fuse",
            "-o", str(tmp_path / "out.vmfb"),
        ],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr
    constants = dict(re.findall(r"(%[\w]+) = arith.constant (\d+) : index", result.stderr))
    m_steps = re.findall(r"scf.for %\w+ = %\w+ to %c1024 step (%\w+)", result.stderr)
    assert m_steps, result.stderr[-2000:]
    m_tile = int(constants[m_steps[0]])
    assert m_tile > 1 and m_tile % 2 == 0, m_tile
