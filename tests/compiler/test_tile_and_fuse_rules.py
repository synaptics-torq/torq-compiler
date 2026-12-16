import json
import re
import subprocess

import pytest

from torq.testing.iree import MODELS_DIR

# IR checks for fusion and slicing decisions that otherwise only show up as
# compile-time profile regressions. Each test compiles a small model and reads
# one pass's IR dump for the real dispatch (not the tile-fit probe copies).

# The rules are tuned for the full LRAM tile budget of constant-loads; stream-schedule
# gives matmul tile loops a smaller budget.
COMMON_FLAGS = [
    "--torq-hw=SL2610",
    "--torq-target-host-triple=native",
    "--torq-disable-host",
    "--torq-disable-css",
    "--torq-prefetch-algorithm=constant-loads",
    "--mlir-disable-threading",
]


def dispatch_dump_after(torq_compiler, tmp_path, mlir, pass_arg, timeout=None, flags=COMMON_FLAGS):
    """Compile `mlir` and return the last IR dump of the dispatch function after
    `pass_arg`. `timeout` (seconds) stops a compile that hangs."""
    model = tmp_path / "model.mlir"
    model.write_text(mlir)
    cmd = [
        str(torq_compiler.file_path),
        str(model),
        "-o",
        str(tmp_path / "model.vmfb"),
        f"--mlir-print-ir-after={pass_arg}",
        *flags,
    ]
    print("Compiling with:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"

    dumps = [d for d in proc.stderr.split("// -----// IR Dump After") if "func.func @main_dispatch" in d]
    assert dumps, f"no dump of the dispatch after {pass_arg}"
    return dumps[-1]


def _two_int8_convs(channels):
    activation = f"tensor<1x112x112x{channels}xi8>"
    accumulator = f"tensor<1x112x112x{channels}xi32>"
    weight = f"tensor<{channels}x3x3x{channels}xi8>"
    bias = f"tensor<{channels}xi32>"
    shift = f"tensor<{channels}xi8>"
    lines = [
        f"func.func @main(%input: {activation}) -> {activation} {{",
        "  %z8 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>",
        "  %zp = tosa.const values(dense<-128> : tensor<1xi8>) : () -> tensor<1xi8>",
        "  %z32 = tosa.const values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>",
        f"  %bias = tosa.const values(dense<0> : {bias}) : () -> {bias}",
        f"  %mult = tosa.const values(dense<1073741824> : {bias}) : () -> {bias}",
        f"  %shift = tosa.const values(dense<36> : {shift}) : () -> {shift}",
    ]
    value = "%input"
    for i in range(2):
        lines += [
            f"  %w{i} = tosa.const values(dense<{i + 1}> : {weight}) : () -> {weight}",
            f"  %c{i} = tosa.conv2d {value}, %w{i}, %bias, %zp, %z8 "
            "pad([1, 1, 1, 1]) stride([1, 1]) dilation([1, 1]) acc_type(i32) "
            f": ({activation}, {weight}, {bias}, tensor<1xi8>, tensor<1xi8>) -> {accumulator}",
            f"  %r{i} = tosa.rescale %c{i}, %mult, %shift, %z32, %zp scale32(true) "
            "rounding_mode<DOUBLE_ROUND> per_channel(true) "
            "input_unsigned(false) output_unsigned(false) "
            f": ({accumulator}, {bias}, {shift}, tensor<1xi32>, tensor<1xi8>) -> {activation}",
        ]
        value = f"%r{i}"
    return "\n".join([*lines, f"  return {value} : {activation}", "}"])


@pytest.mark.ci
@pytest.mark.parametrize("channels, cost_check, fused", [
    (128, True, False),
    (64, True, True),
    (128, False, True),
])
def test_cost_aware_conv_producer_fusion(torq_compiler, tmp_path, channels, cost_check, fused):
    # At 128 channels the tiles are shorter and repeating their halos costs
    # more than materializing the producer. At 64 channels fusion still pays.
    # The recompute cost check alone, without the probe that decides by default.
    flags = ["--torq-hw=SL2610", "--mlir-disable-threading", "--torq-disable-tnf-probe-conv-fusion"]
    if not cost_check:
        flags.append("--torq-disable-tnf-cost-aware-fusion")
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, _two_int8_convs(channels), "torq-tile-and-fuse", flags=flags
    )
    assert _convs_in_one_tile_loop(dump) == fused, dump


def _convs_in_one_tile_loop(dump):
    """True when the two convs of `dump` are in the same outer tile loop."""
    # Compare the outer tile-loop identity, not just the nesting depth: the
    # fused producer can sit in an additional halo-computation loop.
    loops = []
    conv_loops = []
    for i, line in enumerate(dump.splitlines()):
        indent = len(line) - len(line.lstrip())
        while loops and indent <= loops[-1][0]:
            loops.pop()
        if re.search(r"\bscf\.for\s", line):
            loops.append((indent, i))
        if " = linalg.conv_2d_nchw_fchw" in line:
            assert loops, dump
            conv_loops.append(loops[0][1])
    assert len(conv_loops) == 2, dump
    return conv_loops[0] == conv_loops[1]


@pytest.mark.ci
@pytest.mark.parametrize("channels, fused", [(32, True), (128, False)])
def test_probe_conv_producer_fusion(torq_compiler, tmp_path, channels, fused):
    # By default, TileAndFuse tiles the loop with and without each int8 conv
    # producer. At 32 channels it compares both options and keeps the first
    # conv fused. At 128 channels it rejects it without tiling, as the
    # recompute costs more than the round trip through XRAM.
    flags = ["--torq-hw=SL2610", "--mlir-disable-threading"]
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, _two_int8_convs(channels), "torq-tile-and-fuse", flags=flags
    )
    assert _convs_in_one_tile_loop(dump) == fused, dump


# First layer of a CNN: 3 input channels, pad 1. Tile-and-fuse splits the 32
# output channels, so every tile reads the whole input.
CIN3_CONV = """
module {
  func.func @main(%x: tensor<1x224x224x3xi8>) -> tensor<1x224x224x32xi8> {
    %w = "tosa.const"() <{values = dense<3> : tensor<32x3x3x3xi8>}> : () -> tensor<32x3x3x3xi8>
    %b = "tosa.const"() <{values = dense<7> : tensor<32xi32>}> : () -> tensor<32xi32>
    %zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
    %m = "tosa.const"() <{values = dense<1073741824> : tensor<1xi32>}> : () -> tensor<1xi32>
    %s = "tosa.const"() <{values = dense<38> : tensor<1xi8>}> : () -> tensor<1xi8>
    %z32 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
    %c = tosa.conv2d %x, %w, %b, %zp, %zp pad([1, 1, 1, 1]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x224x224x3xi8>, tensor<32x3x3x3xi8>, tensor<32xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x224x224x32xi32>
    %r = tosa.rescale %c, %m, %s, %z32, %zp scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x224x224x32xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x224x224x32xi8>
    return %r : tensor<1x224x224x32xi8>
  }
}
"""


@pytest.mark.ci
def test_whole_input_producers_stay_out_of_tile_loop(torq_compiler, tmp_path):
    """The conv's NHWC->NCHW transpose and pad are in its fuse group. When the
    tiles split output channels, fusing them would redo both over the whole
    input once per tile (resnet50 conv5_block2_1_conv was 2.37x main)."""
    dump = dispatch_dump_after(torq_compiler, tmp_path, CIN3_CONV, "torq-tile-and-fuse")

    loop = dump.find("scf.for")
    assert loop >= 0, f"the conv was not tiled, so this test proves nothing:\n{dump}"
    in_loop = dump[loop:]
    assert not re.search(r"linalg\.transpose ins\([^)]*tensor<1x224x224x3xi8>", in_loop), (
        f"the input transpose is recomputed in the tile loop:\n{dump}"
    )
    assert "tensor.pad" not in in_loop, f"the input pad is recomputed in the tile loop:\n{dump}"


@pytest.mark.ci
def test_shared_transpose_with_padding_side_user_is_tiled(torq_compiler, tmp_path):
    """A padding side user must not keep an untiled 394 KB transpose alive."""
    mlir = (
        CIN3_CONV.replace("224x224x3xi8", "223x223x3xi8")
        .replace("224x224x32", "111x111x32")
        .replace("pad([1, 1, 1, 1])", "pad([0, 0, 0, 0])")
        .replace("stride([1, 1])", "stride([2, 2])")
        .replace(
            "-> tensor<1x111x111x32xi8> {",
            "-> (tensor<1x55x55x32xi8>, tensor<1x56x56x32xi8>) {",
        )
        .replace(
            "return %r : tensor<1x111x111x32xi8>",
            """%valid = tosa.max_pool2d %r kernel([3, 3]) stride([2, 2]) pad([0, 0, 0, 0]) : (tensor<1x111x111x32xi8>) -> tensor<1x55x55x32xi8>
  %padded = tosa.max_pool2d %r kernel([2, 2]) stride([2, 2]) pad([0, 1, 0, 1]) : (tensor<1x111x111x32xi8>) -> tensor<1x56x56x32xi8>
  return %valid, %padded : tensor<1x55x55x32xi8>, tensor<1x56x56x32xi8>""",
        )
    )
    # This helper also requires full compilation, including LRAM assignment.
    dump = dispatch_dump_after(torq_compiler, tmp_path, mlir, "torq-tile-and-fuse", timeout=180)
    assert "linalg.conv_2d_nchw_fchw" in dump, f"shared producer dispatch missing:\n{dump}"
    assert "scf.for" in dump, f"nothing was tiled:\n{dump}"
    assert not re.search(r"linalg\.transpose ins\([^)]*tensor<1x32x111x111xi8>", dump), (
        f"the full-size transpose survived for the padding branch:\n{dump}"
    )


# VGG16 block 3 in small: a 2x2 max pool, then two 3x3 convs to 256 channels.
POOL_CONV_CHAIN = """
module {
  func.func @main(%x: tensor<1x112x112x128xi8>) -> tensor<1x56x56x256xi8> {
    %zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
    %m = "tosa.const"() <{values = dense<1073741824> : tensor<1xi32>}> : () -> tensor<1xi32>
    %s = "tosa.const"() <{values = dense<38> : tensor<1xi8>}> : () -> tensor<1xi8>
    %z32 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
    %b = "tosa.const"() <{values = dense<7> : tensor<256xi32>}> : () -> tensor<256xi32>
    %p = tosa.max_pool2d %x kernel([2, 2]) stride([2, 2]) pad([0, 0, 0, 0]) : (tensor<1x112x112x128xi8>) -> tensor<1x56x56x128xi8>
    %w0 = "tosa.const"() <{values = dense<2> : tensor<256x3x3x128xi8>}> : () -> tensor<256x3x3x128xi8>
    %c0 = tosa.conv2d %p, %w0, %b, %zp, %zp pad([1, 1, 1, 1]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x56x56x128xi8>, tensor<256x3x3x128xi8>, tensor<256xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x56x56x256xi32>
    %r0 = tosa.rescale %c0, %m, %s, %z32, %zp scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x56x56x256xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x56x56x256xi8>
    %w1 = "tosa.const"() <{values = dense<3> : tensor<256x3x3x256xi8>}> : () -> tensor<256x3x3x256xi8>
    %c1 = tosa.conv2d %r0, %w1, %b, %zp, %zp pad([1, 1, 1, 1]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x56x56x256xi8>, tensor<256x3x3x256xi8>, tensor<256xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x56x56x256xi32>
    %r1 = tosa.rescale %c1, %m, %s, %z32, %zp scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x56x56x256xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x56x56x256xi8>
    return %r1 : tensor<1x56x56x256xi8>
  }
}
"""


@pytest.mark.ci
def test_tile_is_not_sized_for_producers_left_unfused(torq_compiler, tmp_path):
    """max-producers sizes the tile for every producer its smallest-tile probe fused, but here
    the tiling then leaves one of them out (it would be recomputed in an enclosing tile loop).
    Fitted again without it, the tiles get larger (8 rows instead of 4 when this was written)."""

    def loop_trips(flags):
        dump = dispatch_dump_after(
            torq_compiler, tmp_path, POOL_CONV_CHAIN, "torq-tile-and-fuse", flags=flags
        )
        return sum(-(-upper // step) for upper, step in _heavy_conv_loop_steps(dump))

    refitted = loop_trips(COMMON_FLAGS)
    sized_for_all = loop_trips([*COMMON_FLAGS, "--torq-disable-tnf-refit-unfused-producers"])
    assert refitted < sized_for_all, (
        f"the tiles did not grow without the unfused producer: {refitted} loop iterations, "
        f"{sized_for_all} when sized for it"
    )


# Two batch matmuls of the same shape. CSE gives them one zero init.
SHARED_INIT_MATMULS = """
module {
  func.func @main(%a: tensor<4x100x32xi8>, %b: tensor<4x32x100xi8>, %c: tensor<4x100x32xi8>, %d: tensor<4x32x100xi8>) -> (tensor<4x100x100xi32>, tensor<4x100x100xi32>) {
    %zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
    %x = tosa.matmul %a, %b, %zp, %zp : (tensor<4x100x32xi8>, tensor<4x32x100xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<4x100x100xi32>
    %y = tosa.matmul %c, %d, %zp, %zp : (tensor<4x100x32xi8>, tensor<4x32x100xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<4x100x100xi32>
    return %x, %y : tensor<4x100x100xi32>, tensor<4x100x100xi32>
  }
}
"""


@pytest.mark.ci
def test_shared_zero_init_is_filled_per_slice(torq_compiler, tmp_path):
    """A zero init that two groups share is filled in each slice. Left out of
    the groups, each tile read it from memory (yolo26s attention 2x DMA)."""
    dump = dispatch_dump_after(torq_compiler, tmp_path, SHARED_INIT_MATMULS, "torq-linalg-slicing")
    assert "scf.forall" in dump, f"nothing was sliced, so this test proves nothing:\n{dump}"
    assert not re.search(r"linalg\.fill .*outs\([^)]*tensor<4x100x100xi32>\)", dump), (
        f"the shared zero init is filled once for all tiles:\n{dump}"
    )


def in_forall(dump, op_name):
    """For each line of `dump` that contains `op_name`, True when an scf.forall
    encloses that line."""
    result = []
    open_foralls = []
    for line in dump.splitlines():
        indent = len(line) - len(line.lstrip())
        stripped = line.lstrip()
        if open_foralls and stripped.startswith("}") and indent == open_foralls[-1]:
            open_foralls.pop()
        if op_name in line:
            result.append(bool(open_foralls))
        if "scf.forall (" in line:
            open_foralls.append(indent)
    return result


# yolo26s: 3x3 stride-2 conv, 256 -> 512 channels. Its weight is too large to
# keep one copy per slice, and tile-and-fuse splits its output channels.
HEAVY_CONV = """
module {
  func.func @main(%x: tensor<1x20x20x256xi8>) -> tensor<1x10x10x512xi8> {
    %w = "tosa.const"() <{values = dense<3> : tensor<512x3x3x256xi8>}> : () -> tensor<512x3x3x256xi8>
    %b = "tosa.const"() <{values = dense<7> : tensor<512xi32>}> : () -> tensor<512xi32>
    %zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
    %m = "tosa.const"() <{values = dense<1073741824> : tensor<1xi32>}> : () -> tensor<1xi32>
    %s = "tosa.const"() <{values = dense<38> : tensor<1xi8>}> : () -> tensor<1xi8>
    %z32 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
    %c = tosa.conv2d %x, %w, %b, %zp, %zp pad([1, 0, 1, 0]) stride([2, 2]) dilation([1, 1]) acc_type(i32) : (tensor<1x20x20x256xi8>, tensor<512x3x3x256xi8>, tensor<512xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x10x10x512xi32>
    %r = tosa.rescale %c, %m, %s, %z32, %zp scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x10x10x512xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x10x10x512xi8>
    return %r : tensor<1x10x10x512xi8>
  }
}
"""


@pytest.mark.ci
def test_heavy_conv_tiled_on_channels_uses_both_slices(torq_compiler, tmp_path):
    """Tiles that split only output channels load each weight once, so the conv
    stays dual-sliced, one 64-channel hardware tile per slice. On one slice,
    yolo26s was 3.3% slower than main."""
    dump = dispatch_dump_after(torq_compiler, tmp_path, HEAVY_CONV, "torq-linalg-slicing")
    assert "torq-single-slice" not in dump, f"the conv was kept on one slice:\n{dump}"
    assert any(in_forall(dump, "linalg.conv_2d_nchw_fchw")), f"the conv was not sliced:\n{dump}"
    sizes = re.findall(r"linalg\.conv_2d_nchw_fchw .*?-> tensor<1x(\d+)x10x10xi32>", dump)
    assert sizes and all(int(size) % 64 == 0 for size in sizes), (
        f"a slice computes a partial 64-channel hardware tile: {sizes}\n{dump}"
    )


def _heavy_conv_flags(slices, disable_slicing=False):
    # Pin memory independently of the checkout's default SL2610 configuration.
    flags = [
        f"--torq-hw=0:256:{slices}:coral_v1:nss_v1",
        *COMMON_FLAGS[1:],
        "--verify",
    ]
    if disable_slicing:
        flags.append("--torq-disable-slicing")
    return flags


def _heavy_conv_loop_steps(dump):
    constants = {}
    loops = []
    for line in dump.splitlines():
        for name, value in re.findall(r"(%\w+) = arith.constant (\d+) : index", line):
            constants[name] = int(value)
        for upper, step in re.findall(r"scf.for %\w+ = %\w+ to (%\w+) step (%\w+)", line):
            loops.append((constants[upper], constants[step]))
    assert loops, f"no tile loops in dispatch:\n{dump}"
    return loops


@pytest.mark.ci
def test_heavy_conv_single_slice_fallback_is_hardware_aligned(torq_compiler, tmp_path):
    # Check that the multi-slice target selects single-slice execution with
    # hardware-aligned channel tiles and spatial reuse.
    # A larger spatial domain forces spatial tiling as well as channel tiling,
    # making the single-slice candidate cheaper than keeping two weight copies.
    mlir = HEAVY_CONV.replace("20x20x256", "40x40x256").replace("10x10x512", "20x20x512")
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, mlir, "torq-tile-and-fuse", timeout=180,
        flags=_heavy_conv_flags(2),
    )
    assert re.search(r'linalg\.conv_2d_nchw_fchw .*"torq-single-slice"', dump), dump
    steps = _heavy_conv_loop_steps(dump)
    assert (512, 64) in steps, f"single-slice fallback lost hardware alignment: {steps}"
    assert (20, 3) in steps, f"single-slice fallback lost spatial reuse: {steps}"


@pytest.mark.ci
@pytest.mark.parametrize("input_side", [20, 40])
def test_disabled_slicing_matches_single_slice_tiles(torq_compiler, tmp_path, input_side):
    # Check that disabling slicing gives the same tile plan as native one-slice
    # execution. The larger fixture also checks channel alignment independently,
    # so both paths cannot lose alignment together and still pass.
    mlir = HEAVY_CONV.replace("20x20x256", f"{input_side}x{input_side}x256").replace(
        "10x10x512", f"{input_side // 2}x{input_side // 2}x512"
    )
    dumps = []
    for slices, disabled in [(1, False), (2, True)]:
        dump = dispatch_dump_after(
            torq_compiler, tmp_path, mlir, "torq-tile-and-fuse", timeout=180,
            flags=_heavy_conv_flags(slices, disabled),
        )
        assert "torq-single-slice" not in dump, dump
        dumps.append(dump)
    native_steps = _heavy_conv_loop_steps(dumps[0])
    # The 40x40 input needs spatial tiling and exercises channel alignment to
    # 64-channel hardware blocks. The 20x20 case can select a sub-64 channel
    # tile, so it checks only agreement with disabled slicing below.
    if input_side == 40:
        # Loop entries are (upper bound, step). This conv has 512 output
        # channels; no other loop domain in this fixture has that extent.
        channel_steps = [step for upper, step in native_steps if upper == 512]
        # Require a channel loop so an absent loop cannot make all() pass.
        assert channel_steps, f"no native single-slice channel loop: {native_steps}"
        # A positive step below 512 splits the channels into multiple tiles.
        # Divisibility by 64 checks hardware alignment while allowing larger
        # aligned tiles, such as 128, if tile selection improves.
        assert all(0 < step < 512 and step % 64 == 0 for step in channel_steps), (
            f"native single-slice channel tiles lost hardware alignment: {channel_steps}"
        )
    assert native_steps == _heavy_conv_loop_steps(dumps[1])


# SiLU as torch lowers it: x * sigmoid(x). Both mul inputs are live, but they
# are functions of one value, so this is a gate, not a residual add.
SILU = """
#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module {
  func.func @main(%x: tensor<1x144x56x56xbf16>) -> tensor<1x144x56x56xbf16> {
    %one = arith.constant 1.0 : bf16
    %e = tensor.empty() : tensor<1x144x56x56xbf16>
    %sig = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%x : tensor<1x144x56x56xbf16>) outs(%e : tensor<1x144x56x56xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      %n = arith.negf %in : bf16
      %ex = math.exp %n : bf16
      %d = arith.addf %ex, %one : bf16
      %r = arith.divf %one, %d : bf16
      linalg.yield %r : bf16
    } -> tensor<1x144x56x56xbf16>
    %y = linalg.generic {indexing_maps = [#map, #map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%x, %sig : tensor<1x144x56x56xbf16>, tensor<1x144x56x56xbf16>) outs(%e : tensor<1x144x56x56xbf16>) {
    ^bb0(%a: bf16, %b: bf16, %out: bf16):
      %m = arith.mulf %a, %b : bf16
      linalg.yield %m : bf16
    } -> tensor<1x144x56x56xbf16>
    return %y : tensor<1x144x56x56xbf16>
  }
}
"""


@pytest.mark.ci
def test_silu_gate_is_sliced(torq_compiler, tmp_path):
    """A group whose two-input op gates one value must still be split across
    slices. Treating it as a residual add kept torch efficientnet_b0's SiLU
    layers on one slice, 1.5x main."""
    dump = dispatch_dump_after(torq_compiler, tmp_path, SILU, "torq-linalg-slicing")
    assert "scf.forall" in dump, f"the SiLU group was not sliced:\n{dump}"


@pytest.mark.ci
def test_conv_with_tiled_bias_broadcast_is_sliced(torq_compiler, tmp_path):
    """The two convs share one zero bias. Its broadcast stays out of their fuse
    groups and is tiled in a loop of its own, so each bias add reads a slice of
    that loop's result. Taking it for a residual add kept the convs on one
    slice: VGG16 took 1.24x as long on SL2610."""
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, _two_int8_convs(128), "torq-linalg-slicing"
    )
    assert re.search(r"scf\.for .*-> \(tensor<1x128x112x112xi32>\)", dump), (
        f"the bias broadcast has no loop of its own, so this test proves nothing:\n{dump}"
    )
    convs = in_forall(dump, "linalg.conv_2d_nchw_fchw")
    assert convs and all(convs), f"a conv was not sliced:\n{dump}"


# Ops that read a table with tensor.extract. "i8-table" is the lookup that ExtractOpPattern lowers
# to an int8 torq_hl.table: index_cast(x) + 128 into a constant int8 table, on a shape with a
# dimension that the slices divide evenly. "no-divisible-dim" changes the shape, and "i16-table"
# the table type (I16ExtractTableOpPattern). "dynamic-gather" is the existing tosa.gather test of a
# table argument (a torq_hl.gather).
def table_extract(variant):
    if variant == "dynamic-gather":
        return (MODELS_DIR / "tosa_ops" / "gather-i32.mlir").read_text()
    shape = "1x3x10x10" if variant == "no-divisible-dim" else "1x32x8x8"
    out_type = "i16" if variant == "i16-table" else "i8"
    lut_values = ", ".join(str((i * 37) % 256 - 128) for i in range(256))
    return f"""
#map = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
module {{
  func.func @main(%x: tensor<{shape}xi8>) -> tensor<{shape}x{out_type}> {{
    %cst = arith.constant dense<[{lut_values}]> : tensor<256x{out_type}>
    %c128 = arith.constant 128 : index
    %e = tensor.empty() : tensor<{shape}x{out_type}>
    %y = linalg.generic {{indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}} ins(%x : tensor<{shape}xi8>) outs(%e : tensor<{shape}x{out_type}>) {{
    ^bb0(%in: i8, %out: {out_type}):
      %i = arith.index_cast %in : i8 to index
      %j = arith.addi %i, %c128 : index
      %v = tensor.extract %cst[%j] : tensor<256x{out_type}>
      linalg.yield %v : {out_type}
    }} -> tensor<{shape}x{out_type}>
    return %y : tensor<{shape}x{out_type}>
  }}
}}
"""


@pytest.mark.ci
@pytest.mark.parametrize(
    "variant,sliced",
    [
        ("i8-table", True),
        ("no-divisible-dim", False),
        ("i16-table", False),
        ("dynamic-gather", False),
    ],
)
def test_table_lookup_slicing(torq_compiler, tmp_path, variant, sliced):
    """A lookup that becomes an int8 torq_hl.table is split across the slices: its LUT is in the
    slice configuration, not in LRAM. A gather reads its table from memory and an int16 lookup
    has its own lowering, so they stay on one slice, and so does a lookup with no dimension that
    the slices divide evenly. A constant gather has no NSS lowering, so it is not in the test."""
    dump = dispatch_dump_after(torq_compiler, tmp_path, table_extract(variant), "torq-linalg-slicing")
    assert ("scf.forall" in dump) == sliced, (
        f"the {variant} op is {'not ' if sliced else ''}sliced:\n{dump}"
    )


RECIPROCAL = """
module {
  func.func @main(%x: tensor<1x144x56x56xbf16>) -> tensor<1x144x56x56xbf16> {
    %e = tensor.empty() : tensor<1x144x56x56xbf16>
    %y = linalg.elementwise <reciprocal> ins(%x : tensor<1x144x56x56xbf16>) outs(%e : tensor<1x144x56x56xbf16>) -> tensor<1x144x56x56xbf16>
    return %y : tensor<1x144x56x56xbf16>
  }
}
"""


@pytest.mark.ci
@pytest.mark.parametrize("executor,sliced", [("nss", True), ("css", False), ("host", False)])
def test_op_assigned_off_the_slices_is_not_sliced(torq_compiler, tmp_path, executor, sliced):
    """An op that the executor map sends to CSS or the host is not split across
    the slices. Only Host ops were skipped, so a CSS op was sliced."""
    lines = RECIPROCAL.split("\n")
    line = next(i for i, text in enumerate(lines) if "linalg.elementwise <reciprocal>" in text)
    column = lines[line].index("linalg.elementwise <reciprocal>") + 1
    executor_map = tmp_path / "executor_map.json"
    executor_map.write_text(
        json.dumps({"op_assignments": {f"{line + 1}:{column}": {"executor": executor}}})
    )
    # CSS and host ops need their back ends.
    flags = [f for f in COMMON_FLAGS if not f.startswith("--torq-disable-")]
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, RECIPROCAL, "torq-linalg-slicing",
        flags=[*flags, f"--torq-executor-map={executor_map}"],
    )
    assert any(in_forall(dump, "linalg.elementwise <reciprocal>")) == sliced, (
        f"the reciprocal on {executor} was {'not ' if sliced else ''}sliced:\n{dump}"
    )


SOFTMAX = """
module {
  func.func @main(%x: tensor<1x8x64x64xbf16>) -> tensor<1x8x64x64xbf16> {
    %e = tensor.empty() : tensor<1x8x64x64xbf16>
    %y = linalg.softmax dimension(3) ins(%x : tensor<1x8x64x64xbf16>) outs(%e : tensor<1x8x64x64xbf16>) -> tensor<1x8x64x64xbf16>
    return %y : tensor<1x8x64x64xbf16>
  }
}
"""


@pytest.mark.ci
def test_softmax_is_sliced_on_whole_rows(torq_compiler, tmp_path):
    """A softmax is split across the slices on a dimension other than its
    softmax dimension, so each slice reduces whole rows. On one slice, the
    Moonshine encoder softmaxes left the other slice idle."""
    dump = dispatch_dump_after(torq_compiler, tmp_path, SOFTMAX, "torq-linalg-slicing")
    assert any(in_forall(dump, "linalg.softmax")), f"the softmax was not sliced:\n{dump}"
    assert re.search(r"linalg\.softmax .*-> tensor<1x4x64x64xbf16>", dump), (
        f"the softmax was not sliced on dimension 1:\n{dump}"
    )


def transpose(in_shape, out_shape):
    return f"""
module {{
  func.func @main(%x: tensor<{in_shape}xbf16>) -> tensor<{out_shape}xbf16> {{
    %e = tensor.empty() : tensor<{out_shape}xbf16>
    %y = linalg.transpose ins(%x : tensor<{in_shape}xbf16>) outs(%e : tensor<{out_shape}xbf16>) permutation = [0, 2, 1, 3]
    return %y : tensor<{out_shape}xbf16>
  }}
}}
"""


@pytest.mark.ci
@pytest.mark.parametrize(
    "in_shape,out_shape,slices",
    [
        # No dimension splits evenly into long runs: 207 is split unevenly, 2 x 100
        # on the slices and a remainder of 7 (Moonshine encoder Transpose_114).
        ("1x8x207x36", "1x207x8x36", ["1x100x8x36", "1x7x8x36"]),
        # 16 splits evenly, so it is taken over the outer 100, which does not.
        ("1x16x100x64", "1x100x16x64", ["1x100x8x64"]),
        # 50 does not split evenly but is at least 4 chunks: 2 x 24 and a remainder of 2.
        ("1x8x50x36", "1x50x8x36", ["1x24x8x36", "1x2x8x36"]),
        # 30 does not split evenly and is too short for an uneven split.
        ("1x8x30x36", "1x30x8x36", None),
    ],
)
def test_transpose_slicing_dimension(torq_compiler, tmp_path, in_shape, out_shape, slices):
    """A transpose that keeps its innermost dimension is sliced on a dimension that
    splits evenly if there is one, and otherwise on a long uneven dimension."""
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, transpose(in_shape, out_shape), "torq-linalg-slicing"
    )
    sliced = in_forall(dump, "linalg.transpose")
    if slices is None:
        assert sliced and not any(sliced), f"the transpose was sliced:\n{dump}"
        return
    assert any(sliced), f"the transpose was not sliced:\n{dump}"
    for shape in slices:
        assert re.search(rf"linalg\.transpose .*outs\([^)]*tensor<{shape}xbf16>\)", dump), (
            f"no transpose writes a {shape} slice:\n{dump}"
        )


def depthwise_block(h, cin, c, with_conv):
    """TOSA i8 block: optional 1x1 conv cin -> c with its rescale, then a 3x3
    depthwise conv on c channels with its rescale, at h x h."""
    x = "%r" if with_conv else "%x"
    conv = f"""
    %w = "tosa.const"() <{{values = dense<3> : tensor<{c}x1x1x{cin}xi8>}}> : () -> tensor<{c}x1x1x{cin}xi8>
    %c = tosa.conv2d %x, %w, %b, %zp, %zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x{h}x{h}x{cin}xi8>, tensor<{c}x1x1x{cin}xi8>, tensor<{c}xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x{h}x{h}x{c}xi32>
    %r = tosa.rescale %c, %m, %s, %z32, %zp scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x{h}x{h}x{c}xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x{h}x{h}x{c}xi8>"""
    return f"""
module {{
  func.func @main(%x: tensor<1x{h}x{h}x{cin if with_conv else c}xi8>) -> tensor<1x{h}x{h}x{c}xi8> {{
    %b = "tosa.const"() <{{values = dense<7> : tensor<{c}xi32>}}> : () -> tensor<{c}xi32>
    %dw = "tosa.const"() <{{values = dense<2> : tensor<3x3x{c}x1xi8>}}> : () -> tensor<3x3x{c}x1xi8>
    %zp = "tosa.const"() <{{values = dense<0> : tensor<1xi8>}}> : () -> tensor<1xi8>
    %m = "tosa.const"() <{{values = dense<1073741824> : tensor<1xi32>}}> : () -> tensor<1xi32>
    %s = "tosa.const"() <{{values = dense<38> : tensor<1xi8>}}> : () -> tensor<1xi8>
    %z32 = "tosa.const"() <{{values = dense<0> : tensor<1xi32>}}> : () -> tensor<1xi32>{conv if with_conv else ""}
    %d = tosa.depthwise_conv2d {x}, %dw, %b, %zp, %zp pad([1, 1, 1, 1]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x{h}x{h}x{c}xi8>, tensor<3x3x{c}x1xi8>, tensor<{c}xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x{h}x{h}x{c}xi32>
    %y = tosa.rescale %d, %m, %s, %z32, %zp scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x{h}x{h}x{c}xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x{h}x{h}x{c}xi8>
    return %y : tensor<1x{h}x{h}x{c}xi8>
  }}
}}
"""


@pytest.mark.ci
@pytest.mark.parametrize(
    "h,cin,c",
    [
        # TileAndFuse puts the conv and the depthwise in one tile loop.
        (56, 24, 144),
        # 60 channels: the conv is sliced with a peeled remainder of 4.
        (28, 64, 60),
    ],
)
def test_depthwise_after_conv_stays_whole(torq_compiler, tmp_path, h, cin, c):
    """A depthwise conv whose input a conv in the same block computes stays on
    one slice. Slicing it on channels made MobileNet V2 slower than one slice."""
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, depthwise_block(h, cin, c, True), "torq-linalg-slicing"
    )
    assert any(in_forall(dump, "linalg.conv_2d_nchw_fchw")), (
        f"the conv was not sliced, so this test proves nothing:\n{dump}"
    )
    dw = in_forall(dump, "linalg.depthwise_conv_2d_nchw_chw")
    assert dw and not any(dw), f"the depthwise conv was sliced:\n{dump}"


@pytest.mark.ci
def test_depthwise_on_tiled_input_is_sliced(torq_compiler, tmp_path):
    """A depthwise conv that reads an extract_slice of a value from outside its
    tile loop is still sliced."""
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, depthwise_block(112, 0, 96, False), "torq-linalg-slicing"
    )
    assert "scf.for " in dump, f"the depthwise conv was not tiled, so this test proves nothing:\n{dump}"
    assert any(in_forall(dump, "linalg.depthwise_conv_2d_nchw_chw")), (
        f"the depthwise conv was not sliced:\n{dump}"
    )


# 1x1 conv and rescale, then the two H halves swap with slice + insert_slice. The
# trailing NHWC transpose reads the rescale output only through the fixed
# halves, which feed tensor.insert_slice outside its tile loop (issue #2673).
# tosa.concat would not do: tosa-to-tensor lowers it to tensor.concat, which
# gives each half a transpose of its own.
CONV_SLICE_CONCAT = """
module {
  func.func @main(%x: tensor<1x120x160x16xi8>) -> tensor<1x120x160x64xi8> {
    %w = "tosa.const"() <{values = dense<1> : tensor<64x1x1x16xi8>}> : () -> tensor<64x1x1x16xi8>
    %b = "tosa.const"() <{values = dense<0> : tensor<64xi32>}> : () -> tensor<64xi32>
    %z = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
    %z32 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
    %m = "tosa.const"() <{values = dense<1073741824> : tensor<1xi32>}> : () -> tensor<1xi32>
    %sh = "tosa.const"() <{values = dense<36> : tensor<1xi8>}> : () -> tensor<1xi8>
    %c = tosa.conv2d %x, %w, %b, %z, %z pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x120x160x16xi8>, tensor<64x1x1x16xi8>, tensor<64xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x120x160x64xi32>
    %r = tosa.rescale %c, %m, %sh, %z32, %z scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x120x160x64xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x120x160x64xi8>
    %s0 = tosa.const_shape values(dense<[0, 0, 0, 0]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %s1 = tosa.const_shape values(dense<[0, 60, 0, 0]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %sz = tosa.const_shape values(dense<[1, 60, 160, 64]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %lo = tosa.slice %r, %s0, %sz : (tensor<1x120x160x64xi8>, !tosa.shape<4>, !tosa.shape<4>) -> tensor<1x60x160x64xi8>
    %hi = tosa.slice %r, %s1, %sz : (tensor<1x120x160x64xi8>, !tosa.shape<4>, !tosa.shape<4>) -> tensor<1x60x160x64xi8>
    %e = tensor.empty() : tensor<1x120x160x64xi8>
    %cat0 = tensor.insert_slice %hi into %e[0, 0, 0, 0] [1, 60, 160, 64] [1, 1, 1, 1] : tensor<1x60x160x64xi8> into tensor<1x120x160x64xi8>
    %cat = tensor.insert_slice %lo into %cat0[0, 60, 0, 0] [1, 60, 160, 64] [1, 1, 1, 1] : tensor<1x60x160x64xi8> into tensor<1x120x160x64xi8>
    return %cat : tensor<1x120x160x64xi8>
  }
}
"""


@pytest.mark.ci
def test_fixed_slices_outside_tile_loop_are_not_charged(torq_compiler, tmp_path):
    """The LRAM fit probe charged the fixed concat halves at every tile size, so
    no tile fit and the transpose got a 1x1x1x1 tile. The compile then hung in
    UnrollLoop."""
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, CONV_SLICE_CONCAT, "torq-tile-and-fuse", timeout=300
    )
    transpose_loop = (
        r"scf\.for %\w+ = %\w+ to %c120(_\d+)? step %c24(_\d+)? "
        r"iter_args\([^)]*\) -> \(tensor<1x120x160x64xi8>\)"
    )
    assert re.search(transpose_loop, dump), (
        f"the transpose is not tiled in rows of 24:\n{dump}"
    )


# A 3x3 conv, the int8 rescale of its output, and an int8 table lookup of that output: the SiLU
# after each conv of YOLO. "second-use" also returns the rescale output, so the lookup is not its
# only user.
LOOKUP_LUT_I8 = ", ".join(str((i * 37) % 256 - 128) for i in range(256))


def conv_lookup(variant):
    results = "%t, %r" if variant == "second-use" else "%t"
    result_types = (
        "tensor<1x8x8x16xi8>, tensor<1x8x8x16xi8>" if variant == "second-use" else "tensor<1x8x8x16xi8>"
    )
    return f"""
module {{
  func.func @main(%x: tensor<1x8x8x16xi8>) -> ({result_types}) {{
    %w = tosa.const values(dense<1> : tensor<16x3x3x16xi8>) : () -> tensor<16x3x3x16xi8>
    %b = tosa.const values(dense<5> : tensor<16xi32>) : () -> tensor<16xi32>
    %zp8 = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
    %zp32 = tosa.const values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
    %m = tosa.const values(dense<1073741824> : tensor<16xi32>) : () -> tensor<16xi32>
    %s = tosa.const values(dense<38> : tensor<16xi8>) : () -> tensor<16xi8>
    %lut = tosa.const values(dense<[{LOOKUP_LUT_I8}]> : tensor<256xi8>) : () -> tensor<256xi8>
    %c = tosa.conv2d %x, %w, %b, %zp8, %zp8 pad([1, 1, 1, 1]) stride([1, 1]) dilation([1, 1]) acc_type(i32) local_bound(false) : (tensor<1x8x8x16xi8>, tensor<16x3x3x16xi8>, tensor<16xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x8x8x16xi32>
    %r = tosa.rescale %c, %m, %s, %zp32, %zp8 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(true) input_unsigned(false) output_unsigned(false) : (tensor<1x8x8x16xi32>, tensor<16xi32>, tensor<16xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x8x8x16xi8>
    %t = tosa.table %r, %lut : (tensor<1x8x8x16xi8>, tensor<256xi8>) -> tensor<1x8x8x16xi8>
    return {results} : {result_types}
  }}
}}
"""


def lookup_in_conv_group(dump):
    """True when the table lookup (the linalg.generic that reads with tensor.extract) is in the
    fuse group of the conv."""
    conv = re.search(r'linalg\.conv_2d\S* .*"torq-fuse-group-id" = (\d+)', dump)
    assert conv, f"no marked conv in the dump:\n{dump}"
    lines = dump.split("\n")
    lookups = []
    for i, line in enumerate(lines):
        if "= linalg.generic" not in line:
            continue
        end = i
        while not lines[end].lstrip().startswith("} ->"):
            end += 1
        if any("tensor.extract" in body for body in lines[i : end + 1]):
            lookups.append(line)
    assert len(lookups) == 1, f"expected one table lookup, found {len(lookups)}:\n{dump}"
    group = re.search(r'"torq-fuse-group" = \[([0-9, ]*)\]', lookups[0])
    return bool(group) and conv.group(1) in [g.strip() for g in group.group(1).split(",")]


@pytest.mark.ci
@pytest.mark.parametrize("variant,joins", [("single-use", True), ("second-use", False)])
def test_lookup_after_conv_fuse_group(torq_compiler, tmp_path, variant, joins):
    """An int8 table lookup that is the only user of the conv output joins the fuse group of the
    conv, so it is tiled and sliced with the conv and reads the conv output from LRAM. A lookup
    with a second user of its input stays out."""
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, conv_lookup(variant), "torq-mark-patterns-for-tile-and-fuse"
    )
    assert lookup_in_conv_group(dump) == joins, (
        f"the {variant} lookup {'is not' if joins else 'is'} in the fuse group of the conv:\n{dump}"
    )


def batch_matmul(batch, m, k, n):
    return f"""
module {{
  func.func @main(%a: tensor<{batch}x{m}x{k}xbf16>, %b: tensor<{batch}x{k}x{n}xbf16>) -> tensor<{batch}x{m}x{n}xbf16> {{
    %c = arith.constant 0.0 : bf16
    %e = tensor.empty() : tensor<{batch}x{m}x{n}xbf16>
    %i = linalg.fill ins(%c : bf16) outs(%e : tensor<{batch}x{m}x{n}xbf16>) -> tensor<{batch}x{m}x{n}xbf16>
    %r = linalg.batch_matmul ins(%a, %b : tensor<{batch}x{m}x{k}xbf16>, tensor<{batch}x{k}x{n}xbf16>) outs(%i : tensor<{batch}x{m}x{n}xbf16>) -> tensor<{batch}x{m}x{n}xbf16>
    return %r : tensor<{batch}x{m}x{n}xbf16>
  }}
}}
"""


@pytest.mark.ci
@pytest.mark.parametrize(
    "shape,lhs,out",
    [
        # Moonshine encoder MatMul_111: the batch tile splits evenly, so each slice takes whole
        # matrices; no M split peels 207 rows into 200 + 7.
        ((8, 207, 36, 207), "2x207x36", "2x207x207"),
        # RT-DETR MatMul_877: one matrix per tile, split along M so each slice stores whole rows.
        ((8, 400, 32, 400), "1x200x32", "1x200x400"),
    ],
)
def test_batched_matmul_is_sliced_evenly(torq_compiler, tmp_path, shape, lhs, out):
    """A batched matmul tile is split between the slices along the first of batch and M that
    splits evenly, with no peeled remainder."""
    dump = dispatch_dump_after(
        torq_compiler, tmp_path, batch_matmul(*shape), "torq-linalg-slicing"
    )
    sliced = in_forall(dump, "linalg.batch_matmul")
    assert sliced and all(sliced), f"a batch_matmul runs outside the slice loop:\n{dump}"
    assert re.search(
        rf"linalg\.batch_matmul .*ins\(%\S+, %\S+ : tensor<{lhs}xbf16>, .*-> tensor<{out}xbf16>",
        dump,
    ), f"no slice computes a {out} tile from a {lhs} LHS:\n{dump}"

