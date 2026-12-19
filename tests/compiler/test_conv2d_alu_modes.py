"""IR checks for Conv2D 64x4, 32x8 and 16x16 ALU vectorization mode selection, tight weight
layout, slice channel grouping, and CEDR D-size mode matching (synaptics-torq/torq-compiler-dev#1585).
"""

import re
import subprocess
from pathlib import Path

import pytest

_DISABLE_MODES = "--torq-enable-conv2d-32x8-16x16-modes=false"


def _conv_tosa_mlir(h, w, ic, oc, stride=1, dtype="i8"):
    oh = (h + stride - 1) // stride
    ow = (w + stride - 1) // stride
    pad = "[1, 1, 1, 1]" if stride == 1 else "[0, 1, 0, 1]"
    if dtype == "i8":
        return f"""
module {{
  func.func @main(%arg0: tensor<1x{h}x{w}x{ic}xi8>) -> tensor<1x{oh}x{ow}x{oc}xi8> {{
    %w = tosa.const values(dense<1> : tensor<{oc}x3x3x{ic}xi8>) : () -> tensor<{oc}x3x3x{ic}xi8>
    %b = tosa.const values(dense<0> : tensor<{oc}xi32>) : () -> tensor<{oc}xi32>
    %izp = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %wzp = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %conv = tosa.conv2d %arg0, %w, %b, %izp, %wzp pad({pad}) stride([{stride}, {stride}]) dilation([1, 1]) acc_type(i32) : (tensor<1x{h}x{w}x{ic}xi8>, tensor<{oc}x3x3x{ic}xi8>, tensor<{oc}xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x{oh}x{ow}x{oc}xi32>
    %mult = tosa.const values(dense<1073741824> : tensor<1xi32>) : () -> tensor<1xi32>
    %shift = tosa.const values(dense<30> : tensor<1xi8>) : () -> tensor<1xi8>
    %rzp0 = tosa.const values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
    %rzp1 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %res = tosa.rescale %conv, %mult, %shift, %rzp0, %rzp1 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x{oh}x{ow}x{oc}xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x{oh}x{ow}x{oc}xi8>
    return %res : tensor<1x{oh}x{ow}x{oc}xi8>
  }}
}}
"""
    return f"""
module {{
  func.func @main(%arg0: tensor<1x{h}x{w}x{ic}x{dtype}>) -> tensor<1x{oh}x{ow}x{oc}x{dtype}> {{
    %w = tosa.const values(dense<1.0> : tensor<{oc}x3x3x{ic}x{dtype}>) : () -> tensor<{oc}x3x3x{ic}x{dtype}>
    %b = tosa.const values(dense<0.0> : tensor<{oc}x{dtype}>) : () -> tensor<{oc}x{dtype}>
    %izp = tosa.const values(dense<0.0> : tensor<1x{dtype}>) : () -> tensor<1x{dtype}>
    %wzp = tosa.const values(dense<0.0> : tensor<1x{dtype}>) : () -> tensor<1x{dtype}>
    %conv = tosa.conv2d %arg0, %w, %b, %izp, %wzp pad({pad}) stride([{stride}, {stride}]) dilation([1, 1]) acc_type(f32) : (tensor<1x{h}x{w}x{ic}x{dtype}>, tensor<{oc}x3x3x{ic}x{dtype}>, tensor<{oc}x{dtype}>, tensor<1x{dtype}>, tensor<1x{dtype}>) -> tensor<1x{oh}x{ow}x{oc}x{dtype}>
    return %conv : tensor<1x{oh}x{ow}x{oc}x{dtype}>
  }}
}}
"""


def _compile_ir_dumps(torq_compiler, tmp_path, mlir_text, hw, extra_args=None, dump_pass="torq-conv-pool-kernel-layout"):
    src = tmp_path / "model.mlir"
    src.write_text(mlir_text)
    cmd = [
        str(torq_compiler.file_path),
        str(src),
        "-o",
        str(tmp_path / "model.vmfb"),
        f"--torq-hw={hw}",
        "--torq-target-host-triple=native",
        "--torq-disable-host",
        "--torq-disable-css",
        f"--mlir-print-ir-after={dump_pass}",
        "--mlir-disable-threading",
    ]
    if extra_args:
        cmd.extend(extra_args)
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0, res.stderr[-4000:]
    return res.stderr.split("// -----// IR Dump After ")[1:]


def _conv_layout_ir(torq_compiler, tmp_path, mlir_text, hw, extra_args=None, dump_pass="torq-conv-pool-kernel-layout"):
    # The final dump is the real dispatch (earlier dumps come from TileAndFuse's fit probe).
    return _compile_ir_dumps(torq_compiler, tmp_path, mlir_text, hw, extra_args, dump_pass)[-1]


@pytest.mark.ci
@pytest.mark.parametrize(
    "hw,h,w,ic,oc,stride,dtype,expected_mode,expected_sliced,expected_weight_shape",
    [
        # Issue #1585: 3x4 = 12 pixels, OC = 12 -> 16x16 in one pass with tight 12-ch weights.
        ("SL2610", 3, 4, 256, 12, 1, "i8", "16", False, "1x256x3x3x12xi8"),
        ("SR200", 3, 4, 256, 12, 1, "i8", "16", False, "1x256x3x3x12xi8"),
        # Tight 6-ch 32x8 mode.
        ("SL2610", 3, 4, 32, 6, 1, "i8", "8", False, "1x32x3x3x6xi8"),
        # 3x4, OC = 32 -> 16x16 split into 16 + 16 across the two SL2610 slices (scf.forall).
        ("SL2610", 3, 4, 32, 32, 1, "i8", "16", True, "1x32x3x3x16xi8"),
        # 5x5 = 25 pixels, OC = 16 -> 32x8 split into 8 + 8 across the two SL2610 slices.
        ("SL2610", 5, 5, 32, 16, 1, "i8", "8", True, "1x32x3x3x8xi8"),
        # 6x6 = 36 pixels (<= 48), OC = 16 -> 16x16 multi-vector spatial loop.
        ("SR200", 6, 6, 16, 16, 1, "i8", "16", False, "1x16x3x3x16xi8"),
        # Stride-2 with 4x3 output, OC = 12 -> 16x16 with tight 12-ch weights.
        ("SL2610", 8, 6, 16, 12, 2, "i8", "16", False, "1x16x3x3x12xi8"),
        # 8x8 = 64 pixels (> 48) stays on 64x4, split 8 + 8 across SL2610 slices.
        ("SL2610", 8, 8, 32, 16, 1, "i8", "4", True, "2x32x3x3x4xi8"),
        # Non-int8 stays on 64x4.
        ("SR200", 3, 4, 32, 12, 1, "bf16", "4", False, "3x32x3x3x4xbf16"),
    ],
)
def test_conv2d_alu_mode_selection(
    torq_compiler,
    tmp_path,
    hw,
    h,
    w,
    ic,
    oc,
    stride,
    dtype,
    expected_mode,
    expected_sliced,
    expected_weight_shape,
):
    ir = _conv_layout_ir(torq_compiler, tmp_path, _conv_tosa_mlir(h, w, ic, oc, stride, dtype), hw)
    convs = re.findall(r'"torq_hl\.conv2d".*vectorization_mode = (\d+) : i32', ir)
    assert len(convs) == 1, f"expected 1 conv2d op, got {convs}"
    assert convs == [expected_mode], f"expected mode {expected_mode}, got {convs}"
    assert ("scf.forall" in ir) == expected_sliced, (
        f"expected scf.forall={expected_sliced} in IR"
    )
    assert f"tensor<{expected_weight_shape}>" in ir, (
        f"expected weight shape tensor<{expected_weight_shape}> in IR"
    )


@pytest.mark.ci
def test_conv2d_alu_modes_disable_option(torq_compiler, tmp_path):
    # With the option disabled, the synaptics-torq/torq-compiler-dev#1585 case runs 64x4: its 12
    # output channels are packed in three groups of 4.
    ir = _conv_layout_ir(
        torq_compiler,
        tmp_path,
        _conv_tosa_mlir(3, 4, 256, 12),
        "SR200",
        extra_args=[_DISABLE_MODES],
    )
    convs = re.findall(r'"torq_hl\.conv2d".*vectorization_mode = (\d+) : i32', ir)
    assert convs == ["4"], f"expected mode 4, got {convs}"
    assert "tensor<3x256x3x3x4xi8>" in ir, "expected weight shape tensor<3x256x3x3x4xi8> in IR"


@pytest.mark.ci
@pytest.mark.parametrize(
    "h,w,oc,expected_cedr_d,expected_cewr_g",
    [
        # Small frames (<= 8 pixels) must still match the ALU mode's CEDR D size (64/32/16),
        # never D = 8 (cedr_d_size = 1 falls back to 64x4 broadcast on hardware).
        (1, 4, 4, 64, 4),
        (1, 4, 8, 32, 8),
        (1, 4, 12, 16, 16),
        (2, 4, 16, 16, 16),
    ],
)
def test_conv2d_small_frame_cedr_d_size(
    torq_compiler,
    tmp_path,
    h,
    w,
    oc,
    expected_cedr_d,
    expected_cewr_g,
):
    dumps = _compile_ir_dumps(
        torq_compiler,
        tmp_path,
        _conv_tosa_mlir(h, w, 16, oc),
        "SL2610",
        dump_pass="torq-convert-slice-program-to-torqhw",
    )
    # Earlier dumps can come from TileAndFuse's fit probe; keep the final conv2d program dump.
    conv_dumps = [d for d in dumps if 'op : "conv2d"' in d]
    assert conv_dumps, "expected a conv2d slice_task dump"
    task = conv_dumps[-1]
    assert f"CEDR dims = [B(L) [1, 1], D(L) [{expected_cedr_d}, 1]" in task, (
        f"expected CEDR D={expected_cedr_d} in conv2d slice_task:\n{task}"
    )
    assert f"CEWR dims = [B(L) [1, 1], D(L) [1, 0], G(L) [{expected_cewr_g}, 1]" in task, (
        f"expected CEWR G={expected_cewr_g} in conv2d slice_task:\n{task}"
    )


@pytest.mark.ci
def test_matmul_fast_small_cedr_d_size(torq_compiler, tmp_path):
    # A narrow int8 fast MatMul (8 columns -> 8-byte IRAM block) also uses 64x4 outer product
    # and must emit CEDR D = 64 to match its 4-group ALU mode.
    mlir = """
module {
  func.func @main(%arg0: tensor<1x16x32xi8>, %arg1: tensor<1x32x8xi8>) -> tensor<1x16x8xi32> {
    %azp = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %bzp = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %mm = tosa.matmul %arg0, %arg1, %azp, %bzp : (tensor<1x16x32xi8>, tensor<1x32x8xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x16x8xi32>
    return %mm : tensor<1x16x8xi32>
  }
}
"""
    dumps = _compile_ir_dumps(
        torq_compiler,
        tmp_path,
        mlir,
        "SL2610",
        dump_pass="torq-convert-slice-program-to-torqhw",
    )
    mm_dumps = [d for d in dumps if 'op : "matmul-fast"' in d]
    assert mm_dumps, "expected a matmul-fast slice_task dump"
    task = mm_dumps[-1]
    assert "CEDR dims = [B(L) [1, 1], D(L) [64, 1]" in task, (
        f"expected CEDR D=64 in matmul-fast slice_task:\n{task}"
    )
    assert "CEWR dims = [B(L) [1, 1], D(L) [1, 0], G(L) [4, 1]" in task, (
        f"expected CEWR G=4 in matmul-fast slice_task:\n{task}"
    )


@pytest.mark.ci
@pytest.mark.parametrize(
    "oc,expected_modes,expected_sliced,expected_weight_shapes",
    [
        # 3x4, OC = 24 on SL2610: peels 16 + 8; the 16-ch main part re-selects single-slice 16x16
        # via the tie rule and the 8-ch remainder stays single-slice 32x8 (no scf.forall).
        (24, ["16", "8"], False, ["1x32x3x3x16xi8", "1x32x3x3x8xi8"]),
        # 3x4, OC = 48 on SL2610: peels 32 + 16; the 32-ch part splits 16|16 in scf.forall and
        # the 16-ch remainder stays single-slice 16x16.
        (48, ["16", "16"], True, ["1x32x3x3x16xi8"]),
    ],
)
def test_conv2d_alu_mode_peeling(
    torq_compiler,
    tmp_path,
    oc,
    expected_modes,
    expected_sliced,
    expected_weight_shapes,
):
    ir = _conv_layout_ir(torq_compiler, tmp_path, _conv_tosa_mlir(3, 4, 32, oc), "SL2610")
    convs = re.findall(r'"torq_hl\.conv2d".*vectorization_mode = (\d+) : i32', ir)
    assert sorted(convs) == sorted(expected_modes), f"expected modes {expected_modes}, got {convs}"
    assert ("scf.forall" in ir) == expected_sliced, (
        f"expected scf.forall={expected_sliced} in IR"
    )
    for weight_shape in expected_weight_shapes:
        assert f"tensor<{weight_shape}>" in ir, (
            f"expected weight shape tensor<{weight_shape}> in IR"
        )


@pytest.mark.ci
@pytest.mark.parametrize(
    "oc,expected_conv_count,expected_weight_shape",
    [
        # 3x4, OC = 32 (16x16, packingFactor = 16): --torq-hl-tile-dim-size=8 rounds up to 16,
        # producing two 16-ch convs with non-empty 1x32x3x3x16 weights.
        (32, 2, "1x32x3x3x16xi8"),
        # 3x4, OC = 12 (tight 16x16, packingFactor = 12): --torq-hl-tile-dim-size=8 rounds up to
        # 12 (full OC), keeping one conv with 1x32x3x3x12 weights.
        (12, 1, "1x32x3x3x12xi8"),
    ],
)
def test_conv2d_torq_hl_tile_packing_alignment(
    torq_compiler,
    tmp_path,
    oc,
    expected_conv_count,
    expected_weight_shape,
):
    ir = _conv_layout_ir(
        torq_compiler,
        tmp_path,
        _conv_tosa_mlir(3, 4, 32, oc),
        "SR200",
        extra_args=[
            "--torq-hl-tile-input-size-threshold=1",
            "--torq-hl-tile-dim-size=8",
        ],
        dump_pass="torq-hl-tile-large-inputs",
    )
    convs = re.findall(r'"torq_hl\.conv2d"', ir)
    assert len(convs) == expected_conv_count, f"expected {expected_conv_count} convs, got {len(convs)}"
    assert f"tensor<{expected_weight_shape}" in ir, (
        f"expected weight shape tensor<{expected_weight_shape}... in IR"
    )
    assert "tensor<0x" not in ir, "unexpected empty weight slice in IR"


@pytest.mark.ci
@pytest.mark.parametrize(
    "h,w,oc,expected_slice_ch,expected_rem_ch",
    [
        # 4x4 (16 px), OC = 144 (2304 elems >= kMinElementsForSlicing): 16x16 grouping = 16.
        # Both conv and own-group rescale peel 128 + 16, slice 64|64, and keep 16 on one slice.
        (4, 4, 144, 64, 16),
        # 4x8 (32 px), OC = 72 (2304 elems >= kMinElementsForSlicing): 32x8 grouping = 8.
        # Both conv and own-group rescale peel 64 + 8, slice 32|32, and keep 8 on one slice.
        (4, 8, 72, 32, 8),
    ],
)
def test_conv2d_own_group_rescale_slicing(
    torq_compiler,
    tmp_path,
    h,
    w,
    oc,
    expected_slice_ch,
    expected_rem_ch,
):
    ir = f"""
#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module {{
  func.func @main(%in: tensor<1x32x{h + 2}x{w + 2}xi8>, %w: tensor<{oc}x32x3x3xi8>) -> tensor<1x{oc}x{h}x{w}xi8> {{
    %c0 = arith.constant 0 : i32
    %empty_acc = tensor.empty() : tensor<1x{oc}x{h}x{w}xi32>
    %init = linalg.fill {{"torq-fuse-group" = [1 : i64], "torq-fuse-group-id" = 0 : i64}} ins(%c0 : i32) outs(%empty_acc : tensor<1x{oc}x{h}x{w}xi32>) -> tensor<1x{oc}x{h}x{w}xi32>
    %conv = linalg.conv_2d_nchw_fchw {{dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>, "torq-fuse-group" = [1 : i64], "torq-fuse-group-id" = 1 : i64}} ins(%in, %w : tensor<1x32x{h + 2}x{w + 2}xi8>, tensor<{oc}x32x3x3xi8>) outs(%init : tensor<1x{oc}x{h}x{w}xi32>) -> tensor<1x{oc}x{h}x{w}xi32>
    %empty_out = tensor.empty() : tensor<1x{oc}x{h}x{w}xi8>
    %res = linalg.generic {{indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"], "torq-fuse-group" = [2 : i64], "torq-fuse-group-id" = 2 : i64}} ins(%conv : tensor<1x{oc}x{h}x{w}xi32>) outs(%empty_out : tensor<1x{oc}x{h}x{w}xi8>) {{
    ^bb0(%x: i32, %out: i8):
      %t = arith.trunci %x : i32 to i8
      linalg.yield %t : i8
    }} -> tensor<1x{oc}x{h}x{w}xi8>
    return %res : tensor<1x{oc}x{h}x{w}xi8>
  }}
}}
"""
    iree_opt = Path(torq_compiler.file_path).parent / "iree-opt"
    src = tmp_path / "model.mlir"
    src.write_text(ir)
    proc = subprocess.run(
        [
            str(iree_opt),
            str(src),
            "--pass-pipeline=builtin.module(func.func(torq-linalg-slicing{slice-count=2}))",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr
    out = proc.stdout
    assert out.count("scf.forall (") == 2, f"expected 2 scf.forall loops (conv + rescale):\n{out}"
    assert f"tensor<1x{expected_slice_ch}x{h}x{w}xi32>" in out, (
        f"expected sliced conv chunk {expected_slice_ch}:\n{out}"
    )
    assert f"tensor<1x{expected_slice_ch}x{h}x{w}xi8>" in out, (
        f"expected sliced rescale chunk {expected_slice_ch}:\n{out}"
    )
    assert f"tensor<1x{expected_rem_ch}x{h}x{w}xi32>" in out, (
        f"expected peeled conv remainder {expected_rem_ch}:\n{out}"
    )
    assert f"tensor<1x{expected_rem_ch}x{h}x{w}xi8>" in out, (
        f"expected peeled rescale remainder {expected_rem_ch}:\n{out}"
    )
