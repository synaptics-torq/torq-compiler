import re
import subprocess

import numpy as np
import pytest

from torq.testing.iree import MODELS_DIR
from torq.testing.versioned_fixtures import versioned_cached_data_fixture

# Large integer downsamples: the compile must tile them, and the selected runtime must give the
# strided input.
DOWNSAMPLE_CASES = [
    (512, "i8", 2, 256),
    (511, "i16", 3, 255),
]


def _downsample_module(input_size, dtype, scale_w, output_width):
    input_width = output_width * scale_w - (input_size % 2) * (scale_w - 1)
    return f"""module {{
    func.func @main(%input: tensor<1x8x{input_size}x{input_width}x{dtype}>) -> tensor<1x8x256x{output_width}x{dtype}> {{
        %init = tensor.empty() : tensor<1x8x256x{output_width}x{dtype}>
        %result = linalg.generic {{
            indexing_maps = [
                affine_map<(n, c, h, w) -> (n, c, h * 2, w * {scale_w})>,
                affine_map<(n, c, h, w) -> (n, c, h, w)>],
            iterator_types = ["parallel", "parallel", "parallel", "parallel"]
        }} ins(%input : tensor<1x8x{input_size}x{input_width}x{dtype}>) outs(%init : tensor<1x8x256x{output_width}x{dtype}>) {{
        ^bb0(%in: {dtype}, %out: {dtype}):
            linalg.yield %in : {dtype}
        }} -> tensor<1x8x256x{output_width}x{dtype}>
        return %result : tensor<1x8x256x{output_width}x{dtype}>
    }}
}}"""


_DOWNSAMPLE_OPTIONS = ["--torq-disable-host", "--torq-disable-css", "--mlir-disable-threading"]


@pytest.fixture(params=DOWNSAMPLE_CASES, ids=lambda case: f"{case[0]}-{case[1]}")
def case_config(request, tmp_path_factory):
    source = tmp_path_factory.mktemp("downsample") / "downsample.mlir"
    source.write_text(_downsample_module(*request.param))
    return {
        "mlir_model_file": "static_mlir_model_file",
        "static_mlir_model_file": source,
        "input_data": "full_range_input_data",
        "scale_w": request.param[2],
        "torq_compiler_options": list(_DOWNSAMPLE_OPTIONS),
    }


@versioned_cached_data_fixture
def full_range_input_data(request, mlir_io_spec):
    spec = mlir_io_spec.inputs[0]
    dtype = np.int8 if spec.fmt == "i8" else np.int16
    limits = np.iinfo(dtype)
    return [np.random.default_rng(0).integers(limits.min, limits.max + 1, size=spec.shape, dtype=dtype)]


@pytest.mark.ci
def test_large_integer_downsample_is_tiled(case_config, chip_config, torq_compiler, tmp_path,
                                           input_data, torq_results):
    # the tiling is checked on the IR of a compile-only run, the output on the selected runtime
    proc = subprocess.run([
        str(torq_compiler.file_path), str(case_config["static_mlir_model_file"]),
        "-o", str(tmp_path / "model.vmfb"), f"--torq-hw={chip_config.data['target']}",
        "--torq-target-host-triple=native", *_DOWNSAMPLE_OPTIONS,
        "--mlir-print-ir-after=torq-tile-and-fuse",
    ], capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"
    assert re.search(r"scf\.(for|forall)\b", proc.stderr), proc.stderr

    data = input_data.data[0]
    np.testing.assert_array_equal(torq_results.data[0], data[:, :, ::2, ::case_config["scale_w"]])


# An LRAM much smaller than any real chip: 8KB is 1/64 of an SL2610.
# `hw_id` is a number, not a name (SL2610 is 0).
TIGHT_LRAM_HW = "0:8:2:coral_v1:nss_v1"

# fitTileToMemory once reported "no tile fits" as a failure that the caller read
# as "this op cannot be tiled" (synaptics-torq/torq-compiler-dev#2305). The
# pooling cases show that the symptom is not specific to convolution.
NO_FIT_MODELS = [
    "linalg_ops/conv1d-ncw-fcw-multichannel-kw3-bias-bf16",
    "linalg_ops/conv1d-ncw-fcw-multichannel-kw3-f32out-bf16",
    "linalg_ops/conv1d-ncw-fcw-nnnr3-convtranspose-im2col-bf16",
    "linalg_ops/conv1d-ncw-fcw-pointwise-bias-bf16",
    "tosa_ops/maxpool2d-stride1-k3x3-32x32x4",
    "tosa_ops/maxpool2d-stride2-k3x3-mixed-phase-pad-32x32x8",
    "tosa_ops/maxpool_int16_batch1_3x3_stride1x1_16x4",
]


@pytest.mark.ci
@pytest.mark.parametrize("model_name", NO_FIT_MODELS)
def test_tight_lram_tile_compiles(model_name, torq_compiler, tmp_path):
    """A tile that fits the memory probe must also fit the real pipeline.

    The probe once took a runtime weight for a compile-time constant and dropped
    its NPU layout transform, so at 8KB it accepted tiles the real pipeline
    could not place.
    """
    model = MODELS_DIR / f"{model_name}.mlir"
    vmfb = tmp_path / f"{model.stem}.vmfb"

    cmd = [
        str(torq_compiler.file_path),
        str(model),
        "-o",
        str(vmfb),
        f"--torq-hw={TIGHT_LRAM_HW}",
        "--torq-target-host-triple=native",
        "--torq-disable-host",
        "--torq-disable-css",
    ]
    print("Compiling with:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)

    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"
    assert vmfb.stat().st_size > 0, "compile produced an empty binary"


# Smaller than the minimum tile of every model below, in the probe and in the real pipeline.
NO_FIT_HW = "0:6:2:coral_v1:nss_v1"

# At 6KB the mixed-phase maxpool compiles for over ten minutes.
MIN_TILE_MODELS = [m for m in NO_FIT_MODELS if "mixed-phase" not in m]


@pytest.mark.parametrize("model_name", MIN_TILE_MODELS)
def test_no_probe_tile_fits_uses_minimum_tile(model_name, torq_compiler, tmp_path):
    """When no tile fits the memory probe, tile-and-fuse must use the minimum
    tile and let the real pipeline decide, not leave the op untiled.

    An untiled op is never smaller than the minimum tile, so leaving it untiled
    only moves the failure. The probe is exact for these models, so the real
    pipeline must then fail on the minimum tile with its own allocation error.
    """
    model = MODELS_DIR / f"{model_name}.mlir"

    cmd = [
        str(torq_compiler.file_path),
        str(model),
        "-o",
        str(tmp_path / f"{model.stem}.vmfb"),
        f"--torq-hw={NO_FIT_HW}",
        "--torq-target-host-triple=native",
        "--torq-disable-host",
        "--torq-disable-css",
        "--mlir-disable-threading",
        "--mlir-elide-elementsattrs-if-larger=16",
        "--mlir-print-ir-after=torq-tile-and-fuse",
    ]
    print("Compiling with:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)

    # The point of the test is this path, so fail loudly if a later change stops
    # reaching it.
    assert "no tile fits the memory probe" in proc.stderr, (
        f"the no-fit path was never taken, so this test proves nothing:\n{proc.stderr}"
    )
    assert "can't be tiled" not in proc.stderr, proc.stderr

    # The probe prints its own runs as @fit_tile_to_memory_*; keep the dispatch.
    dumps = [
        dump
        for dump in proc.stderr.split("// -----// IR Dump After")
        if re.search(r"func\.func @\w*_dispatch_", dump)
    ]
    assert dumps, "no dump of the dispatch after torq-tile-and-fuse"
    assert "scf.for" in dumps[-1], f"the op was left untiled:\n{dumps[-1]}"

    assert proc.returncode != 0, (
        "the minimum tile now fits, so this test proves nothing: lower the LRAM in NO_FIT_HW"
    )
    assert "error: failed to allocate LRAM addresses" in proc.stderr, proc.stderr


# Even the minimum tile of this maxpool needs more than 4KB of LRAM.
NO_PLACEMENT_HW = "0:4:2:coral_v1:nss_v1"
NO_PLACEMENT_MODEL = MODELS_DIR / "tosa_ops" / "maxpool2d-stride1-k3x3-32x32x4.mlir"


@pytest.mark.ci
def test_lram_failure_names_the_op(torq_compiler, tmp_path):
    """When no LRAM placement exists, the error must say at which op, in every build."""
    cmd = [
        str(torq_compiler.file_path),
        str(NO_PLACEMENT_MODEL),
        "-o",
        str(tmp_path / "model.vmfb"),
        f"--torq-hw={NO_PLACEMENT_HW}",
        "--torq-target-host-triple=native",
        "--torq-disable-host",
        "--torq-disable-css",
    ]
    print("Compiling with:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)

    assert proc.returncode != 0, "the model now fits, so this test proves nothing"
    assert "error: failed to allocate LRAM addresses" in proc.stderr, proc.stderr
    # The error is at the function (line 2); the note points at the maxpool (line 3).
    assert re.search(
        r"\.mlir:3:\d+: note: no LRAM placement exists at this '[\w.]+': cannot place a \d+-byte",
        proc.stderr,
    ), f"no note at the op that cannot be placed:\n{proc.stderr}"


# On SR200, the largest tile of the block 1 group of this model fits only if the LRAM
# plan relocates buffers. A relocation stores them to XRAM and loads them straight back,
# so each relocated buffer gets an XRAM copy.
RELOCATION_MODEL = MODELS_DIR / "tiling" / "mbv2-block1-relocation-i8.mlir"
SR200_HW = "SR200"


def count_xram_copies(torq_compiler, tmp_path, extra_flags):
    """Count the XRAM allocations in the dispatch after LRAM address assignment."""
    cmd = [
        str(torq_compiler.file_path),
        str(RELOCATION_MODEL),
        "-o",
        str(tmp_path / "model.vmfb"),
        f"--torq-hw={SR200_HW}",
        "--torq-target-host-triple=native",
        "--torq-disable-host",
        "--torq-disable-css",
        "--mlir-disable-threading",
        "--mlir-elide-elementsattrs-if-larger=16",
        "--mlir-print-ir-after=torq-assign-lram-addresses",
    ] + extra_flags
    print("Compiling with:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"

    # The probe prints its own runs as @fit_tile_to_memory_*; keep the dispatch.
    dumps = [
        dump
        for dump in proc.stderr.split("// -----// IR Dump After")
        if re.search(r"func\.func @main_dispatch", dump)
    ]
    assert dumps, "no dump of the dispatch after torq-assign-lram-addresses"
    return len(re.findall(r"memref\.alloc\(\) : memref<[^>]*mem_space = xram", dumps[-1]))


@pytest.mark.ci
def test_probe_avoids_cheap_relocation(torq_compiler, tmp_path):
    """The probe must prefer one more tile to a tile that fits only with a relocation."""
    relocated = count_xram_copies(
        torq_compiler, tmp_path, ["--torq-probe-avoid-relocation=false"]
    )
    # Without this, the test would pass even if the model stopped relocating.
    assert relocated > 0, "the model no longer relocates, so this test proves nothing"

    # Compare with the count above: an unrelated XRAM buffer must not fail the test.
    assert count_xram_copies(torq_compiler, tmp_path, []) < relocated


@pytest.mark.ci
def test_probe_keeps_relocation_without_tile_budget(torq_compiler, tmp_path):
    """Without a budget for more tiles, the probe must keep the tile that relocates."""
    relocated = count_xram_copies(
        torq_compiler, tmp_path, ["--torq-probe-avoid-relocation=false"]
    )
    assert relocated > 0, "the model no longer relocates, so this test proves nothing"

    no_budget = count_xram_copies(
        torq_compiler, tmp_path, ["--torq-probe-relocation-max-tile-growth=0"]
    )
    assert no_budget == relocated

    # A relocation smaller than the minimum is not worth an extra tile.
    below_minimum = count_xram_copies(
        torq_compiler, tmp_path, [f"--torq-probe-relocation-min-bytes={1 << 30}"]
    )
    assert below_minimum == relocated


def tile_loop_step(torq_compiler, tmp_path, model, hw, extra_flags, extent):
    """Compile `model` and return the step of the last tiled loop over `extent`.

    The last loop is the group of the model output. A producer group can also loop over
    `extent` before it.
    """
    cmd = [
        str(torq_compiler.file_path),
        str(model),
        "-o",
        str(tmp_path / "model.vmfb"),
        f"--torq-hw={hw}",
        "--torq-target-host-triple=native",
        "--mlir-disable-threading",
        "--mlir-elide-elementsattrs-if-larger=16",
        "--mlir-print-ir-after=torq-tile-and-fuse",
    ] + extra_flags
    print("Compiling with:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"

    steps = re.findall(rf"scf\.for %\S+ = %\S+ to %c{extent}(?:_\d+)? step %c(\d+)", proc.stderr)
    assert steps, f"no tiled loop over {extent}"
    return int(steps[-1])


@pytest.mark.ci
def test_scalar_bias_does_not_increase_conv_tile_count(torq_compiler, tmp_path):
    # Growing width first picks 1x320 and leaves height at 1; relocation avoidance
    # then cuts width to 216, producing 18 copies of the fused kernels. A 6x214
    # tile fits without relocation and needs only three copies.
    model = MODELS_DIR / "tosa_ops" / "conv_s2_dw_w_subview-bf16.mlir"
    step = tile_loop_step(
        torq_compiler, tmp_path, model, "SL2610",
        ["--torq-disable-host", "--torq-disable-css", "--torq-disable-slicing=true"], 640,
    )
    assert step >= 214, f"expected at most three width tiles, got step {step}"
    # The width alone does not detect height tiling; the duplicated kernels make
    # the 18-tile model exceed this bound even though its width step is 216.
    size = (tmp_path / "model.vmfb").stat().st_size
    assert size < 65_000, f"unexpectedly large model: {size} bytes"


# The resnet50 conv5_block2_1_conv layer: 4 tiles of 128 output channels relocate a buffer
# on SL2610, and the only relocation-free tile within the budget has 103 channels.
CHANNEL_MODEL = MODELS_DIR / "tiling" / "resnet50-conv5-block2-1-conv-i8.mlir"


@pytest.mark.ci
def test_relocation_free_search_keeps_output_channels(torq_compiler, tmp_path):
    """The search must not cut the output channels of the principal op to avoid a relocation."""
    flags = ["--torq-disable-host", "--torq-disable-css"]
    default = tile_loop_step(torq_compiler, tmp_path, CHANNEL_MODEL, "SL2610", flags, 512)
    disabled = tile_loop_step(
        torq_compiler,
        tmp_path,
        CHANNEL_MODEL,
        "SL2610",
        flags + ["--torq-probe-avoid-relocation=false"],
        512,
    )
    assert default == disabled


# A bf16 3x3 stride-2 stem conv (1x3x224x224 to 32 channels) on SR200: 16-row tiles of its
# 112 output rows relocate a buffer, and the relocation-free tile has 12 rows.
ALIGNMENT_MODEL = MODELS_DIR / "tiling" / "conv3x3-s2-1x3x224x224-to-32-bf16.mlir"


@pytest.mark.ci
def test_relocation_free_search_keeps_alignment(torq_compiler, tmp_path):
    """The relocation-free tile must keep the alignment of the original tile, up to 4."""
    disabled = tile_loop_step(
        torq_compiler,
        tmp_path,
        ALIGNMENT_MODEL,
        SR200_HW,
        ["--torq-probe-avoid-relocation=false"],
        112,
    )
    default = tile_loop_step(torq_compiler, tmp_path, ALIGNMENT_MODEL, SR200_HW, [], 112)
    # Without this, the test would pass even if the search stopped changing the tile.
    assert default != disabled, "the tile no longer relocates, so this test proves nothing"
    assert default % 4 == 0, f"tile of {default} columns is not a multiple of 4"


# The tanh GELU on 1x4096x64 bf16 on SR200: the largest tile that fits, 456 rows, spills a buffer
# computed in the tile, which 344-row tiles avoid. Only elementwise groups count spills: the
# conv of SPILL_CONV_MODEL also spills a computed buffer, and keeps its tile.
SPILL_MODEL = MODELS_DIR / "tiling" / "gelu-tanh-1x4096x64-bf16.mlir"


@pytest.mark.ci
def test_probe_avoids_spilling_computed_buffers(torq_compiler, tmp_path):
    """The probe must prefer one more tile to a tile that spills a buffer computed in it."""
    flags = ["--torq-disable-host", "--torq-disable-css"]
    spilling = tile_loop_step(
        torq_compiler,
        tmp_path,
        SPILL_MODEL,
        SR200_HW,
        flags + ["--torq-probe-avoid-spills=false"],
        4096,
    )
    default = tile_loop_step(torq_compiler, tmp_path, SPILL_MODEL, SR200_HW, flags, 4096)
    # Without this, the test would pass even if the model stopped spilling.
    assert default != spilling, "the tile no longer spills, so this test proves nothing"
    assert default < spilling


# A bf16 3x3 stride-2 conv (1x64x56x56 to 128 channels) on SR200: its 4-row tiles of the 28
# output rows spill a buffer computed in the tile. Counting that spill would cut the tile to 2 rows.
SPILL_CONV_MODEL = MODELS_DIR / "tiling" / "conv3x3-s2-1x64x56x56-to-128-bf16.mlir"


@pytest.mark.ci
def test_probe_keeps_spills_of_non_elementwise_groups(torq_compiler, tmp_path):
    """A conv must keep its tile when it spills: a smaller tile reads its weights again."""
    disabled = tile_loop_step(
        torq_compiler,
        tmp_path,
        SPILL_CONV_MODEL,
        SR200_HW,
        ["--torq-probe-avoid-spills=false"],
        28,
    )
    default = tile_loop_step(torq_compiler, tmp_path, SPILL_CONV_MODEL, SR200_HW, [], 28)
    assert default == disabled


# The tanh GELU on 1x7168x40 bf16 on SL2610: the largest tile that fits, 1792 rows (4 tiles),
# spills, and the first tiles that don't are 7 tiles of 1024 rows, more than 50% more tiles.
SPILL_MODEL_SL2610 = MODELS_DIR / "tiling" / "gelu-tanh-1x7168x40-bf16.mlir"


@pytest.mark.ci
def test_elementwise_group_may_double_its_tiles_to_avoid_spills(torq_compiler, tmp_path):
    """An elementwise group must accept up to twice the tiles to avoid a spill."""
    flags = ["--torq-disable-host", "--torq-disable-css"]
    spilling = tile_loop_step(
        torq_compiler,
        tmp_path,
        SPILL_MODEL_SL2610,
        "SL2610",
        flags + ["--torq-probe-avoid-spills=false"],
        7168,
    )
    default = tile_loop_step(torq_compiler, tmp_path, SPILL_MODEL_SL2610, "SL2610", flags, 7168)
    # 50% more tiles than 4 would be 6 tiles of 1195 rows
    assert default < 1195, f"tile of {default} rows (spilling tile: {spilling} rows)"


# Tile-and-fuse must not fuse a producer that a tiled loop would recompute on every
# iteration, and must keep fusing it when nothing would be recomputed. Both cases feed a
# matmul's LHS from an elementwise producer (arith.negf).
PRODUCER_N_TILED_MODEL = MODELS_DIR / "tiling" / "matmul-lhs-producer-n-tiled-bf16.mlir"
PRODUCER_M_TILED_MODEL = MODELS_DIR / "tiling" / "matmul-lhs-producer-m-tiled-bf16.mlir"


def outer_loop_nests(torq_compiler, tmp_path, model, extra_flags):
    """For each outermost scf.for nest of the dispatch after tile-and-fuse, whether it
    contains the producer (arith.negf) and the matmul."""
    cmd = [
        str(torq_compiler.file_path),
        str(model),
        "-o",
        str(tmp_path / "model.vmfb"),
        "--torq-hw=SL2610",
        "--torq-disable-host",
        "--torq-disable-css",
        "--mlir-disable-threading",
        "--mlir-print-ir-after=torq-tile-and-fuse",
    ] + extra_flags
    print("Compiling with:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"

    dumps = [
        dump
        for dump in proc.stderr.split("// -----// IR Dump After")
        if re.search(r"func\.func @main_dispatch", dump) and "linalg.matmul" in dump
    ]
    assert dumps, "no dump of the matmul dispatch after torq-tile-and-fuse"

    nests, stack = [], []
    for line in dumps[-1].splitlines():
        text = line.strip()
        if text.startswith("}") and stack:
            stack.pop()
        if "scf.for" in stack:
            nests[-1]["negf"] |= "arith.negf" in text
            nests[-1]["matmul"] |= "linalg.matmul" in text
        if text.endswith("{"):
            if "scf.for" in text and "scf.for" not in stack:
                nests.append({"negf": False, "matmul": False})
            stack.append("scf.for" if "scf.for" in text else "other")
    return nests


def producer_fused(nests):
    return any(nest["negf"] and nest["matmul"] for nest in nests)


@pytest.mark.ci
def test_producer_not_recomputed_in_n_tiled_matmul(torq_compiler, tmp_path):
    """The LHS slice does not index N: fusing the producer would recompute it per N tile."""
    hatch = outer_loop_nests(
        torq_compiler,
        tmp_path,
        PRODUCER_N_TILED_MODEL,
        ["--torq-disable-tnf-avoid-producer-recompute"],
    )
    # Without this, the test would pass even if the matmul stopped being tiled along N.
    assert producer_fused(hatch), "control: the producer is not fused even without the check"

    nests = outer_loop_nests(torq_compiler, tmp_path, PRODUCER_N_TILED_MODEL, [])
    assert not producer_fused(nests), f"the producer is recomputed per N tile: {nests}"
    assert any(nest["negf"] and not nest["matmul"] for nest in nests), (
        f"the producer is not computed once in its own loop: {nests}"
    )


@pytest.mark.ci
def test_producer_fused_in_m_tiled_matmul(torq_compiler, tmp_path):
    """Near miss: tiled along M only, the LHS slice follows the tile, so nothing is
    recomputed and the producer must stay fused."""
    nests = outer_loop_nests(torq_compiler, tmp_path, PRODUCER_M_TILED_MODEL, [])
    assert any(nest["matmul"] for nest in nests), f"the matmul is no longer tiled: {nests}"
    assert producer_fused(nests), f"the producer is not fused although nothing is recomputed: {nests}"


# The probe cut the FFN-up loop to one tile whose write-back into an empty tensor looked like
# a concat, so it kept the whole 3200x162 intermediate in LRAM and the conv fell to 7x1 tiles.
FFN_MODEL = MODELS_DIR / "tosa_ops" / "conv1x1-ffn-lram-filling-intermediate-i8.mlir"


# 162 and 170 tokens straddle the SL2610 KeepConcat budget (lram-size 523008, 518,400 B vs 544,000 B).
def ffn_up_tile_count(torq_compiler, tmp_path, tokens):
    """Compile the FFN with `tokens` tokens and return the tile count of the FFN-up loop nest."""
    model = tmp_path / f"ffn-{tokens}.mlir"
    model.write_text(FFN_MODEL.read_text().replace("162", str(tokens)))
    cmd = [
        str(torq_compiler.file_path),
        str(model),
        "-o",
        str(tmp_path / f"ffn-{tokens}.vmfb"),
        "--torq-hw=SL2610",
        "--torq-target-host-triple=native",
        "--torq-disable-host",
        "--torq-disable-css",
        "--mlir-disable-threading",
        "--mlir-elide-elementsattrs-if-larger=16",
        "--mlir-print-ir-after=torq-tile-and-fuse",
    ]
    print("Compiling with:", " ".join(cmd))

    # The FFN-up loops are the ones that carry the 3200-channel intermediate. Stop the
    # compile at that dump: with too many tiles, the rest of it takes very long.
    up_type = f"tensor<1x3200x{tokens}x1xi8>"
    dump = None
    with subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True) as proc:
        lines = None
        for line in proc.stderr:
            if line.startswith("// -----// IR Dump After TileAndFuse"):
                lines = []
            elif lines is not None:
                lines.append(line)
                if line.rstrip() == "}":
                    text = "".join(lines)
                    if re.search(r"func\.func @\w*_dispatch_", text) and up_type in text:
                        dump = text
                        break
                    lines = None
        proc.kill()
    assert dump, "no dump of the FFN dispatch after torq-tile-and-fuse"

    tiles = 1
    loops = 0
    for extent, step in re.findall(
        rf"scf\.for %\S+ = %\S+ to %c(\d+)(?:_\d+)? step %c(\d+)(?:_\d+)? .*-> \({re.escape(up_type)}\)",
        dump,
    ):
        tiles *= -(-int(extent) // int(step))
        loops += 1
    assert loops, f"no FFN-up loop matched in:\n{dump}"
    return tiles


@pytest.mark.ci
def test_probe_tile_write_back_is_not_a_concat(torq_compiler, tmp_path):
    """More tokens never need fewer tiles: 162 tokens must not tile finer than 170."""
    assert ffn_up_tile_count(torq_compiler, tmp_path, 162) <= ffn_up_tile_count(
        torq_compiler, tmp_path, 170
    )


# KeepConcatInLram must still keep these in LRAM: the probe fix stops only the cut loop's
# write-back from looking like a concat. Values are the LRAM-destination inserts expected.
KEEP_CONCAT_MODELS = {
    "keep-concat-three-inserts-i8": 3,
    "keep-concat-duplicate-operand-i8": 3,
    # the conv's padded input: one partial insert below the pad row
    "keep-concat-partial-pad-insert-i8": 1,
}


@pytest.mark.ci
@pytest.mark.parametrize("model_name", sorted(KEEP_CONCAT_MODELS))
def test_keep_concat_in_lram(model_name, torq_compiler, tmp_path):
    model = MODELS_DIR / "tosa_ops" / f"{model_name}.mlir"
    cmd = [
        str(torq_compiler.file_path),
        str(model),
        "-o",
        str(tmp_path / f"{model_name}.vmfb"),
        "--torq-hw=SL2610",
        "--torq-target-host-triple=native",
        "--torq-disable-host",
        "--torq-disable-css",
        "--mlir-disable-threading",
        "--mlir-elide-elementsattrs-if-larger=16",
        "--mlir-print-ir-after=torq-fold-convert",
    ]
    print("Compiling with:", " ".join(cmd))
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"

    # The probe prints its own runs too; keep the dispatch's last FoldConvert.
    dumps = [
        dump
        for dump in proc.stderr.split("// -----// IR Dump After")
        if re.search(r"func\.func @\w*_dispatch_", dump)
    ]
    assert dumps, "no dump of the dispatch after torq-fold-convert"
    lram_inserts = re.findall(
        r"= tensor\.insert_slice .* into tensor<[^>]*mem_space = lram>>$", dumps[-1], re.M
    )
    assert len(lram_inserts) == KEEP_CONCAT_MODELS[model_name], dumps[-1]
