"""PreCalcI8TablePattern, which precomputes an i8-in/i8-out elementwise region into a 256-entry
lookup table.

- A region whose activation is read through a broadcast map: the elementwise broadcasts are only
  materialized after OptimizeLinalgForTorq, so the multiply of the ConvNeXt LayerNorm scale reads
  its [1,H,W,1] activation as [1,H,W,C]. Left as ops, its i32 intermediates are a whole
  [1,H,W,C] tensor (the full convnext_tiny then failed LRAM allocation on SL2610).
- Regions with f32 intermediates (a dequantize, f32 ops, a quantize), which otherwise run on the
  host; a region that gives one value for every input (a fill) or gives the input back (removed).
- A region one elementwise kernel computes faster than a table, which is kept as ops."""

import re
import subprocess
from pathlib import Path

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


# Inline regions on an i8 activation, run through OptimizeLinalgForTorq with iree-opt: a
# dequantize, the op under test and a quantize, as the TFLite converter and the ONNX QDQ
# importer emit them in f32.

_T = "tensor<1x8x8x16x{}>"
_MAP = "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>"
_PAR = '["parallel", "parallel", "parallel", "parallel"]'

_DEQUANTIZE = """
    %bc = arith.constant 0.05 : f32
    %bw = arith.extsi %x : i8 to i32
    %bf = arith.sitofp %bw : i32 to f32
    %br = arith.mulf %bf, %bc : f32
    linalg.yield %br : f32"""


def _quantize(scale):
    return f"""
    %bs = arith.constant {scale} : f32
    %blo = arith.constant -128.0 : f32
    %bhi = arith.constant 127.0 : f32
    %bd = arith.divf %x, %bs : f32
    %br = math.roundeven %bd : f32
    %ba = arith.maximumf %br, %blo : f32
    %bb = arith.minimumf %ba, %bhi : f32
    %bi = arith.fptosi %bb : f32 to i8
    linalg.yield %bi : i8"""


def _unary(name, src, in_t, out_t, body):
    return f"""
  %{name}_e = tensor.empty() : {_T.format(out_t)}
  %{name} = linalg.generic {{indexing_maps = [{_MAP}, {_MAP}], iterator_types = {_PAR}}}
      ins(%{src} : {_T.format(in_t)}) outs(%{name}_e : {_T.format(out_t)}) {{
  ^bb0(%x: {in_t}, %o: {out_t}):{body}
  }} -> {_T.format(out_t)}"""


def _binary(name, lhs, rhs, t, op):
    return f"""
  %{name}_e = tensor.empty() : {_T.format(t)}
  %{name} = linalg.generic {{indexing_maps = [{_MAP}, {_MAP}, {_MAP}], iterator_types = {_PAR}}}
      ins(%{lhs}, %{rhs} : {_T.format(t)}, {_T.format(t)}) outs(%{name}_e : {_T.format(t)}) {{
  ^bb0(%x: {t}, %y: {t}, %o: {t}):
    %br = {op} %x, %y : {t}
    linalg.yield %br : {t}
  }} -> {_T.format(t)}"""


def _f32_unary(body):
    return f"""
    %br = {body}
    linalg.yield %br : f32"""


def _module(*ops, constant=None, constant_type="f32"):
    const = f"\n  %k = arith.constant dense<{constant}> : {_T.format(constant_type)}" if constant else ""
    return f"""func.func @main(%arg0: {_T.format('i8')}) -> {_T.format('i8')} {{{const}{''.join(ops)}
  return %q : {_T.format('i8')}
}}
"""


def _optimize(torq_compiler, tmp_path, module):
    mlir = tmp_path / "region.mlir"
    mlir.write_text(module)
    iree_opt = Path(torq_compiler.file_path).parent / "iree-opt"
    proc = subprocess.run(
        [str(iree_opt), str(mlir), "--pass-pipeline", f"builtin.module(func.func({PASS}))"],
        capture_output=True, text=True,
    )
    assert proc.returncode == 0, f"iree-opt failed:\n{proc.stderr}"
    return proc.stdout


_DEQ = _unary("d", "arg0", "i8", "f32", _DEQUANTIZE)


def _tables(dump):
    return re.findall(r"tensor\.extract %\S+\[%\S+\] : tensor<256xi8>", dump)


@pytest.mark.ci
@pytest.mark.parametrize("name, ops", [
    # The converter's int8 LayerNorm negates the per-pixel mean in f32
    ("negate", [_unary("n", "d", "f32", "f32", _f32_unary("arith.negf %x : f32"))]),
    # A square reads the dequantized value twice
    ("square", [_binary("n", "d", "d", "f32", "arith.mulf")]),
    # An f32 add of a constant has no NSS lowering of its own
    ("add_constant", [_binary("n", "d", "k", "f32", "arith.addf")]),
])
def test_f32_region_becomes_one_table(torq_compiler, tmp_path, name, ops):
    module = _module(_DEQ, *ops, _unary("q", "n", "f32", "i8", _quantize("0.2")), constant="1.5")
    dump = _optimize(torq_compiler, tmp_path, module)
    assert len(_tables(dump)) == 1, f"expected one table lookup:\n{dump}"
    assert "f32" not in dump, f"f32 ops left:\n{dump}"


@pytest.mark.ci
def test_constant_region_becomes_fill(torq_compiler, tmp_path):
    # Every activation value gives 0: the region is a fill, not a table
    ops = _unary("n", "d", "f32", "f32", """
    %bz = arith.constant 0.0 : f32
    %br = arith.mulf %x, %bz : f32
    linalg.yield %br : f32""")
    dump = _optimize(torq_compiler, tmp_path, _module(_DEQ, ops, _unary("q", "n", "f32", "i8", _quantize("0.05"))))
    assert re.search(r"linalg\.fill ins\(%\S+ : i8\)", dump), dump
    assert "linalg.generic" not in dump, dump


@pytest.mark.ci
def test_identity_region_is_removed(torq_compiler, tmp_path):
    # A dequantize and a quantize with the same scale around an even number of negations
    negate = _f32_unary("arith.negf %x : f32")
    module = _module(
        _DEQ, _unary("n1", "d", "f32", "f32", negate), _unary("n", "n1", "f32", "f32", negate),
        _unary("q", "n", "f32", "i8", _quantize("0.05")),
    )
    dump = _optimize(torq_compiler, tmp_path, module)
    assert "linalg.generic" not in dump, dump
    assert "return %arg0" in dump, dump


_WIDEN = """
    %bz = arith.constant {zp} : i32
    %bw = arith.extsi %x : i8 to i32
    %br = arith.subi %bw, %bz : i32
    linalg.yield %br : i32"""

_NARROW = """
    %blo = arith.constant -128 : i32
    %bhi = arith.constant 127 : i32
    %ba = arith.maxsi %x, %blo : i32
    %bb = arith.minsi %ba, %bhi : i32
    %bi = arith.trunci %bb : i32 to i8
    linalg.yield %bi : i8"""


@pytest.mark.ci
@pytest.mark.parametrize("name, ops, constant, op", [
    # A QDQ multiply by a constant
    ("qdq_mul_constant", [_DEQ, _binary("n", "d", "k", "f32", "arith.mulf"),
                          _unary("q", "n", "f32", "i8", _quantize("0.05"))], "1.5", "arith.mulf"),
    # An integer add of two rescales of one input, as TOSA lowers an add of a value with itself
    ("int_add", [_unary("a", "arg0", "i8", "i32", _WIDEN.format(zp=3)),
                 _unary("b", "arg0", "i8", "i32", _WIDEN.format(zp=-5)),
                 _binary("n", "a", "b", "i32", "arith.addi"),
                 _unary("q", "n", "i32", "i8", _NARROW)], None, "arith.addi"),
])
def test_one_kernel_region_is_kept(torq_compiler, tmp_path, name, ops, constant, op):
    # The elementwise binary kernel, which does the rescales itself, is faster than a table
    dump = _optimize(torq_compiler, tmp_path, _module(*ops, constant=constant))
    assert not _tables(dump), f"the region became a table:\n{dump}"
    assert op in dump, dump


@pytest.mark.ci
def test_int_mul_by_constant_becomes_table(torq_compiler, tmp_path):
    # A batch norm scale as DenseNet has it: the multiply kernel does not fuse with the rescale
    # of its activation, the table does fuse with the next op
    ops = [_unary("a", "arg0", "i8", "i32", _WIDEN.format(zp=-18)),
           _binary("n", "a", "k", "i32", "arith.muli"),
           _unary("q", "n", "i32", "i8", _NARROW)]
    dump = _optimize(torq_compiler, tmp_path, _module(*ops, constant="3", constant_type="i32"))
    assert len(_tables(dump)) == 1, f"expected one table lookup:\n{dump}"
