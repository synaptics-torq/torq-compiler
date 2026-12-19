"""PreCalcI8TablePattern, which precomputes an i8-in/i8-or-i16-out elementwise region into a
256-entry lookup table.

- A region whose activation is read through a broadcast map: the elementwise broadcasts are only
  materialized after OptimizeLinalgForTorq, so the multiply of the ConvNeXt LayerNorm scale reads
  its [1,H,W,1] activation as [1,H,W,C]. Left as ops, its i32 intermediates are a whole
  [1,H,W,C] tensor (the full convnext_tiny then failed LRAM allocation on SL2610).
- Regions with f32 intermediates (a dequantize, f32 ops, a quantize), which otherwise run on the
  host; a region that gives one value for every input (a fill) or gives the input back (removed).
- An i8-in/i16-out region, and two chains that share a constant table lookup (such as a GRU
  sigmoid) so both absorb the lookup and the shared lookup goes away; when another reader
  cannot fold, the shared lookup stays and is not absorbed.
- A producer that two members of the region read (other than a constant table lookup), which the
  region takes over. The QDQ chains with math functions (Tanh, Elu, Sigmoid) and a dequantize
  shared with an op outside the region are checked from ONNX in test_linalg_pattern_fires.py.
- A region one elementwise kernel computes faster than a table, which is kept as ops."""

import math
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
    assert "affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, 0)>" in dump, dump
    # The uniform gamma is a splat, read as a scalar.
    assert "affine_map<(d0, d1, d2, d3) -> (0)>" in dump, dump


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


def _tables(dump, elem="i8"):
    return re.findall(rf"tensor\.extract %\S+\[%\S+\] : tensor<256x{elem}>", dump)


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


_NARROW_I16 = """
    %blo = arith.constant -32768 : i32
    %bhi = arith.constant 32767 : i32
    %ba = arith.maxsi %x, %blo : i32
    %bb = arith.minsi %ba, %bhi : i32
    %bi = arith.trunci %bb : i32 to i16
    linalg.yield %bi : i16"""


def _lookup(name, src, table_name):
    return f"""
  %{name}_e = tensor.empty() : {_T.format('i8')}
  %{name} = linalg.generic {{indexing_maps = [{_MAP}, {_MAP}], iterator_types = {_PAR}}}
      ins(%{src} : {_T.format('i8')}) outs(%{name}_e : {_T.format('i8')}) {{
  ^bb0(%x: i8, %o: i8):
    %c128 = arith.constant 128 : index
    %idx = arith.index_cast %x : i8 to index
    %b = arith.addi %idx, %c128 : index
    %v = tensor.extract %{table_name}[%b] : tensor<256xi8>
    linalg.yield %v : i8
  }} -> {_T.format('i8')}"""


@pytest.mark.ci
def test_i16_result_becomes_one_i16_table(torq_compiler, tmp_path):
    # An i8-in/i16-out rescale with zero point -128 (offset +128 does not fit in i8) folds into
    # one 256-entry i16 lookup table
    ops = [
        _unary("a", "arg0", "i8", "i32", _WIDEN.format(zp=-128)),
        _unary("q", "a", "i32", "i16", _NARROW_I16),
    ]
    module = f"""func.func @main(%arg0: {_T.format('i8')}) -> {_T.format('i16')} {{{''.join(ops)}
  return %q : {_T.format('i16')}
}}
"""
    dump = _optimize(torq_compiler, tmp_path, module)
    assert len(_tables(dump, "i16")) == 1, f"expected one i16 table lookup:\n{dump}"
    assert not _tables(dump, "i8"), f"unexpected i8 table lookup:\n{dump}"
    assert "arith.subi" not in dump and "arith.trunci" not in dump, dump


@pytest.mark.ci
def test_shared_lookup_absorbed_by_two_chains(torq_compiler, tmp_path):
    # A sigmoid lookup feeds two i16 chains (z and 1 - z, as in an int8 GRU gate). Both chains
    # absorb the shared lookup into their own i16 tables and the shared i8 lookup goes away.
    sigmoid = [round(255 / (1.0 + math.exp(-(i - 128) / 32.0))) - 128 for i in range(256)]
    sig_dense = ", ".join(str(v) for v in sigmoid)
    sub_from_one = """
    %c255 = arith.constant 255 : i32
    %br = arith.subi %c255, %x : i32
    linalg.yield %br : i32"""
    ops = [
        _lookup("sig", "arg0", "sig_tbl"),
        _unary("z_i32", "sig", "i8", "i32", _WIDEN.format(zp=-128)),
        _unary("z_i16", "z_i32", "i32", "i16", _NARROW_I16),
        _unary("c_w", "sig", "i8", "i32", _WIDEN.format(zp=-128)),
        _unary("c_sub", "c_w", "i32", "i32", sub_from_one),
        _unary("c_i16", "c_sub", "i32", "i16", _NARROW_I16),
    ]
    module = f"""func.func @main(%arg0: {_T.format('i8')}) -> ({_T.format('i16')}, {_T.format('i16')}) {{
  %sig_tbl = arith.constant dense<[{sig_dense}]> : tensor<256xi8>{''.join(ops)}
  return %z_i16, %c_i16 : {_T.format('i16')}, {_T.format('i16')}
}}
"""
    dump = _optimize(torq_compiler, tmp_path, module)
    assert len(_tables(dump, "i16")) == 2, f"expected two i16 table lookups:\n{dump}"
    assert not _tables(dump, "i8"), f"shared i8 lookup stayed in IR:\n{dump}"
    assert "arith.subi" not in dump and "arith.trunci" not in dump, dump
    assert len(re.findall(r"ins\(%arg0 :", dump)) == 2, f"both tables must read %arg0:\n{dump}"


@pytest.mark.ci
def test_shared_lookup_kept_when_one_reader_cannot_fold(torq_compiler, tmp_path):
    # A shared lookup feeds three readers: a two-op i16 chain, a single i8 rescale, and a
    # two-input mul with %arg1 that cannot fold. Because the mul keeps the shared i8 lookup
    # alive, the lookup is not absorbed: the single rescale stays a rescale and the i16 chain
    # folds on top of the shared lookup rather than reading %arg0 directly.
    sigmoid = [round(255 / (1.0 + math.exp(-(i - 128) / 32.0))) - 128 for i in range(256)]
    sig_dense = ", ".join(str(v) for v in sigmoid)
    single_rescale_i8 = """
    %bz = arith.constant -114 : i32
    %bo = arith.constant -110 : i32
    %blo = arith.constant -128 : i32
    %bhi = arith.constant 127 : i32
    %bw = arith.extsi %x : i8 to i32
    %bs = arith.subi %bw, %bz : i32
    %ba = arith.addi %bs, %bo : i32
    %b0 = arith.maxsi %ba, %blo : i32
    %b1 = arith.minsi %b0, %bhi : i32
    %bi = arith.trunci %b1 : i32 to i8
    linalg.yield %bi : i8"""
    ops = [
        _lookup("sig", "arg0", "sig_tbl"),
        _unary("z_i32", "sig", "i8", "i32", _WIDEN.format(zp=-128)),
        _unary("z_i16", "z_i32", "i32", "i16", _NARROW_I16),
        _unary("r_i8", "sig", "i8", "i8", single_rescale_i8),
        _binary("m_i8", "sig", "arg1", "i8", "arith.muli"),
    ]
    ret_types = f"{_T.format('i16')}, {_T.format('i8')}, {_T.format('i8')}"
    module = (
        f"func.func @main(%arg0: {_T.format('i8')}, %arg1: {_T.format('i8')}) -> "
        f"({ret_types}) {{\n"
        f"  %sig_tbl = arith.constant dense<[{sig_dense}]> : tensor<256xi8>{''.join(ops)}\n"
        f"  return %z_i16, %r_i8, %m_i8 : {ret_types}\n"
        f"}}\n"
    )
    dump = _optimize(torq_compiler, tmp_path, module)
    assert len(_tables(dump, "i8")) == 1, f"expected only the original shared i8 lookup:\n{dump}"
    assert len(_tables(dump, "i16")) == 1, f"expected the two-op i16 chain to fold:\n{dump}"
    assert len(re.findall(r"ins\(%arg0 :", dump)) == 1, (
        f"only the shared i8 lookup should read %arg0:\n{dump}"
    )
    assert "arith.muli" in dump, dump
    assert "arith.subi" in dump, f"single rescale should not turn into a table:\n{dump}"


@pytest.mark.ci
def test_producer_read_by_two_members_is_absorbed(torq_compiler, tmp_path):
    # The widened input feeds a multiply and an add, which meet again: both readers are in the
    # region, so it takes the shared producer over and the whole chain becomes one table
    ops = [_unary("a", "arg0", "i8", "i32", _WIDEN.format(zp=3)),
           _binary("m", "a", "k", "i32", "arith.muli"),
           _binary("s", "a", "k", "i32", "arith.addi"),
           _binary("n", "m", "s", "i32", "arith.addi"),
           _unary("q", "n", "i32", "i8", _NARROW)]
    dump = _optimize(torq_compiler, tmp_path, _module(*ops, constant="3", constant_type="i32"))
    assert len(_tables(dump)) == 1, f"expected one table lookup:\n{dump}"
    assert "arith.muli" not in dump and "arith.subi" not in dump, f"ops left:\n{dump}"
