# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import re
import subprocess
import zipfile

import ml_dtypes
import numpy as np
import pytest

from torq.lab.pipeline.io import MlirIoSpec, TensorType
from torq.testing.versioned_fixtures import versioned_cached_data_fixture, versioned_hashable_object_fixture

# A feed-forward block with constant weights too large for LRAM, compiled with --torq-batch-sizes and
# split constants: every size tiles the weights, and on its own each size would cut them into
# different pieces. The exports reuse the weight tiles of the largest size, so each piece is stored
# once, as the whole weights are without split constants (ADR0012).

H, F = 256, 1024
SIZES = (1, 64, 128)

_RNG = np.random.default_rng(0)
_W1 = (_RNG.standard_normal((H, F)) * 0.05).astype(ml_dtypes.bfloat16)
_W2 = (_RNG.standard_normal((F, H)) * 0.05).astype(ml_dtypes.bfloat16)


def _dense(w):
    return f'dense<"0x{w.view(np.uint16).astype("<u2").tobytes().hex().upper()}"> : tensor<{w.shape[0]}x{w.shape[1]}xbf16>'


_FFN = f"""
func.func @main(%x: tensor<?x{H}xbf16>) -> tensor<?x{H}xbf16> {{
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : bf16
  %w1 = arith.constant {_dense(_W1)}
  %w2 = arith.constant {_dense(_W2)}
  %s = tensor.dim %x, %c0 : tensor<?x{H}xbf16>
  %e1 = tensor.empty(%s) : tensor<?x{F}xbf16>
  %f1 = linalg.fill ins(%zero : bf16) outs(%e1 : tensor<?x{F}xbf16>) -> tensor<?x{F}xbf16>
  %a = linalg.matmul ins(%x, %w1 : tensor<?x{H}xbf16>, tensor<{H}x{F}xbf16>) outs(%f1 : tensor<?x{F}xbf16>) -> tensor<?x{F}xbf16>
  %b = linalg.generic {{indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
                        iterator_types = ["parallel", "parallel"]}}
       ins(%a : tensor<?x{F}xbf16>) outs(%e1 : tensor<?x{F}xbf16>) {{
  ^bb0(%in: bf16, %out: bf16):
    %r = arith.maxnumf %in, %zero : bf16
    linalg.yield %r : bf16
  }} -> tensor<?x{F}xbf16>
  %e2 = tensor.empty(%s) : tensor<?x{H}xbf16>
  %f2 = linalg.fill ins(%zero : bf16) outs(%e2 : tensor<?x{H}xbf16>) -> tensor<?x{H}xbf16>
  %y = linalg.matmul ins(%b, %w2 : tensor<?x{F}xbf16>, tensor<{F}x{H}xbf16>) outs(%f2 : tensor<?x{H}xbf16>) -> tensor<?x{H}xbf16>
  return %y : tensor<?x{H}xbf16>
}}
"""

# The stream schedule, as in the LLM flag sets, fits a matmul whose weights do not fit in LRAM
# against a smaller budget, unless its tile then also splits the rows. With the budget below, the
# largest size splits its rows and fits its weight tiles against the whole LRAM, while the smaller
# sizes keep the budget: they must take the whole LRAM with the tiles.
_OPTIONS = ["--iree-input-type=none", "--torq-enable-split-constants-optimization",
            "--torq-disable-slicing", "--torq-prefetch-algorithm=stream-schedule",
            "--torq-prefetch-matmul-tile-budget-percent=15"]


@pytest.fixture(scope="module")
def ffn_mlir(tmp_path_factory):
    path = tmp_path_factory.mktemp("shared_weight_tiles") / "ffn.mlir"
    path.write_text(_FFN)
    return path


@pytest.fixture(params=SIZES, ids=lambda m: f"rows{m}")
def case_config(request, ffn_mlir):
    return {
        "mlir_model_file": "static_mlir_model_file",
        "static_mlir_model_file": ffn_mlir,
        "input_data": "ffn_input_data",
        "rows": request.param,
        "torq_compiler_options": [*_OPTIONS, "--torq-batch-sizes=" + ",".join(map(str, SIZES))],
    }


@versioned_hashable_object_fixture
def mlir_io_spec(case_config):
    m = case_config["rows"]
    return MlirIoSpec(inputs=[TensorType([m, H], "bf16")], outputs=[TensorType([m, H], "bf16")])


@versioned_cached_data_fixture
def ffn_input_data(request, mlir_io_spec):
    return [np.random.default_rng(1).standard_normal(mlir_io_spec.inputs[0].shape).astype(ml_dtypes.bfloat16)]


@pytest.mark.ci
def test_sizes_with_shared_weight_tiles_run(case_config, torq_results, input_data):
    x = input_data.data[0].astype(np.float32)
    ref = np.maximum(x @ _W1.astype(np.float32), 0) @ _W2.astype(np.float32)
    y = torq_results.data[0].astype(np.float32)
    assert np.abs(y - ref).max() <= 0.02 * np.abs(ref).max()


@pytest.mark.ci
def test_split_weights_are_stored_once(torq_compiler, runtime_hw_type, chip_config, ffn_mlir, tmp_path):
    if runtime_hw_type.data not in ("sim", "host_sim"):
        pytest.skip("compile-only check, run with the C model runtimes")

    def image_size(options):
        vmfb = tmp_path / f"ffn_{len(options)}.vmfb"
        result = subprocess.run(
            [str(torq_compiler.file_path), str(ffn_mlir), "-o", str(vmfb), *options,
             f"--torq-hw={chip_config.data['target']}", "--torq-target-host-triple=native",
             "--torq-batch-sizes=" + ",".join(map(str, SIZES))],
            check=True, capture_output=True, text=True, timeout=1200,
        )
        # Every export must end up with the shared tiles: the compiler warns, after tiling, when
        # an export keeps its own.
        assert "stores its own pieces" not in result.stderr
        return vmfb.stat().st_size

    # Whole weights are stored once. Split, each export would store its own pieces of a weight
    # without the shared tiles.
    whole = image_size([o for o in _OPTIONS if o != "--torq-enable-split-constants-optimization"])
    assert image_size(_OPTIONS) - whole < (_W1.nbytes + _W2.nbytes) / 4


# A Gemma3 decoder MLP as the ONNX importer sees it: int4 weights, blockwise dequantized, and a
# dynamic sequence. On the torch path the whole MLP is one dispatch, so the down projection reads
# the GELU*mul result inside its dispatch. On its own, the largest size would refit the down
# projection's tile around that row-tiled producer to 64 rows x 32 columns; the smaller sizes then
# take the 32-column weight tile with all their rows and reload their whole input per weight tile.
# With shared weight tiles the largest size must keep the 64-column tile.

D, FF, QBLOCK = 640, 2048, 32


def _resource(rng, shape, dtype):
    n = int(np.prod(shape))
    if dtype == "bf16":  # scales in a plausible range; random bits would be NaNs
        data = rng.uniform(0.005, 0.2, n).astype(ml_dtypes.bfloat16).tobytes()
    else:  # si4, two per byte
        data = rng.integers(0, 256, n // 2, dtype=np.uint8).tobytes()
    return data


_META = ('torch.onnx_meta.ir_version = 10 : si64, torch.onnx_meta.opset_version = 22 : si64, '
         'torch.onnx_meta.producer_name = "pytorch", torch.onnx_meta.producer_version = "2.14.1"')


class _OnnxModule:
    """Builds an ONNX-dialect module with seeded int4 weights, as the importer emits them."""

    def __init__(self):
        self.rng = np.random.default_rng(0)
        self.ops, self.resources, self.data = [], [], {}

    def constant(self, name, shape, dtype):
        vtype = f"!torch.vtensor<[{','.join(map(str, shape))}],{dtype}>"
        self.data[name] = _resource(self.rng, shape, dtype)
        self.resources.append(f'      {name}: "0x08000000{self.data[name].hex().upper()}"')
        self.ops.append(f'    %{name} = torch.operator "onnx.Constant"() {{torch.onnx.value = dense_resource<{name}> : '
                        f'tensor<{"x".join(map(str, shape))}x{dtype}>}} : () -> {vtype}')
        return vtype

    def weight(self, name, k, n):
        q = self.constant(f"{name}_q", (k, n), "si4")
        s = self.constant(f"{name}_s", (k // QBLOCK, n), "bf16")
        z = self.constant(f"{name}_z", (k // QBLOCK, n), "si4")
        self.ops.append(f'    %{name} = torch.operator "onnx.DequantizeLinear"(%{name}_q, %{name}_s, %{name}_z) '
                        f'{{torch.onnx.axis = 0 : si64, torch.onnx.block_size = {QBLOCK} : si64}} : '
                        f'({q}, {s}, {z}) -> !torch.vtensor<[{k},{n}],bf16>')

    def text(self, arg, results):
        types = ", ".join(t for _, t in results)
        values = ", ".join(f"%{v}" for v, _ in results)
        return "\n".join(["module {", f"  func.func @main(%x: {arg}) -> ({types}) attributes {{{_META}}} {{",
                          *self.ops, f"    return {values} : {types}", "  }", "}", "{-#", "  dialect_resources: {",
                          "    builtin: {", ",\n".join(self.resources), "    }", "  }", "#-}", ""])


def _gemma_mlp():
    """The MLIR, and the raw bytes of each weight resource by name."""
    m = _OnnxModule()
    m.weight("gate", D, FF)
    m.weight("up", D, FF)
    m.weight("down", FF, D)
    x, h = f"!torch.vtensor<[1,?,{D}],bf16>", f"!torch.vtensor<[1,?,{FF}],bf16>"
    w_in, w_out = f"!torch.vtensor<[{D},{FF}],bf16>", f"!torch.vtensor<[{FF},{D}],bf16>"
    m.ops += [
        f'    %g = torch.operator "onnx.MatMul"(%x, %gate) : ({x}, {w_in}) -> {h}',
        f'    %u = torch.operator "onnx.MatMul"(%x, %up) : ({x}, {w_in}) -> {h}',
        f'    %a = torch.operator "onnx.Gelu"(%g) {{torch.onnx.approximate = "tanh"}} : ({h}) -> {h}',
        f'    %m = torch.operator "onnx.Mul"(%a, %u) : ({h}, {h}) -> {h}',
        f'    %y = torch.operator "onnx.MatMul"(%m, %down) : ({h}, {w_out}) -> {x}',
    ]
    return m.text(x, [("y", x)]), m.data


@pytest.mark.ci
def test_shared_weight_tile_skips_the_producer_refit(torq_compiler, runtime_hw_type, chip_config, tmp_path):
    if runtime_hw_type.data not in ("sim", "host_sim"):
        pytest.skip("compile-only check, run with the C model runtimes")
    if chip_config.data["target"] != "SL2610":
        pytest.skip("on SR200 the tile has 32 columns with or without the refit")
    mlir = tmp_path / "mlp.mlir"
    mlir.write_text(_gemma_mlp()[0])
    result = subprocess.run(
        [str(torq_compiler.file_path), str(mlir), "-o", str(tmp_path / "mlp.vmfb"), "--torq-hw=SL2610",
         "--torq-target-host-triple=native", "--torq-disable-slicing", "--torq-batch-sizes=1,128",
         "--mlir-print-ir-after=torq-tile-and-fuse", "--mlir-elide-resource-strings-if-larger=16"],
        check=True, capture_output=True, text=True, timeout=600,
    )
    # The down projection's column loops, in both exports.
    assert re.findall(rf"to %c{D} step %c(\d+)", result.stderr) == ["64", "64"]


# Consider an attention input projection: Q, K and V matmuls with int4 weights and a bias each. The
# largest size reads the K and V weights whole, while a smaller size would tile them. It must keep
# them whole too, or each would store its own pieces next to the whole weights.

QD, KVD = 896, 128


def _whole_weight_qkv():
    m = _OnnxModule()
    x = f"!torch.vtensor<[1,?,{QD}],bf16>"
    results = []
    for name, n in (("q", QD), ("k", KVD), ("v", KVD)):
        m.weight(name, QD, n)
        bias = m.constant(f"{name}_b", (n,), "bf16")
        y = f"!torch.vtensor<[1,?,{n}],bf16>"
        m.ops += [
            f'    %{name}_mm = torch.operator "onnx.MatMul"(%x, %{name}) : ({x}, !torch.vtensor<[{QD},{n}],bf16>) -> {y}',
            f'    %{name}_y = torch.operator "onnx.Add"(%{name}_b, %{name}_mm) : ({bias}, {y}) -> {y}',
        ]
        results.append((f"{name}_y", y))
    return m.text(x, results)


@pytest.mark.ci
def test_weight_the_largest_size_reads_whole_stays_whole(torq_compiler, runtime_hw_type, chip_config, tmp_path):
    if runtime_hw_type.data not in ("sim", "host_sim"):
        pytest.skip("compile-only check, run with the C model runtimes")
    if chip_config.data["target"] != "SL2610":
        pytest.skip("on SR200 every size tiles the K and V weights the same way")
    mlir = tmp_path / "qkv.mlir"
    mlir.write_text(_whole_weight_qkv())
    result = subprocess.run(
        [str(torq_compiler.file_path), str(mlir), "-o", str(tmp_path / "qkv.vmfb"), "--torq-hw=SL2610",
         "--torq-target-host-triple=native", "--torq-disable-slicing",
         "--torq-enable-split-constants-optimization", "--torq-prefetch-algorithm=stream-schedule",
         "--torq-batch-sizes=1,4,126", "--mlir-print-ir-after=torq-tile-and-fuse",
         "--mlir-elide-resource-strings-if-larger=16"],
        check=True, capture_output=True, text=True, timeout=600,
    )
    # One IR dump per size, plus the dynamic fallback export, whose body is emptied (ADR0011).
    assert result.stderr.count("IR Dump After TileAndFuse") == 4
    # Every size tiles the Q weight, and none the K and V weights.
    assert re.findall(rf"to %c{QD} step %c(\d+)", result.stderr) == ["128"] * 3
    assert not re.findall(rf"to %c{KVD}\w* step", result.stderr)


@pytest.mark.ci
def test_decode_mixed_quant_matmul_shares_scales(torq_compiler, runtime_hw_type, chip_config, tmp_path):
    # The size-1 export lowers the int4 matmuls to torq_hl.mixed_quant_matmul, which reads the same
    # tile windows of the scales and of the -zp bias (i8, one byte per zero point) as the prefill
    # export's expand_weights, so it adds code but no weight data: every run of scale and zero-point
    # bytes occurs as often in the image as without the size-1 export. Image sizes cannot show it,
    # the size-1 code alone outgrows the zero points on SR200.
    if runtime_hw_type.data not in ("sim", "host_sim"):
        pytest.skip("compile-only check, run with the C model runtimes")
    text, data = _gemma_mlp()
    mlir = tmp_path / "mlp.mlir"
    mlir.write_text(text)

    scale_runs, bias_runs = [], []
    for name in ("gate", "up", "down"):
        scales = np.frombuffer(data[f"{name}_s"], np.uint8).reshape(-1, 2 * (FF if name != "down" else D))
        zp = np.frombuffer(data[f"{name}_z"], np.uint8)
        zp = np.stack([zp & 15, zp >> 4], -1).astype(np.int8).reshape(scales.shape[0], -1)
        bias = -np.where(zp > 7, zp - 16, zp).astype(np.int8)
        # 32-byte runs inside one row, aligned to 64 columns so that they sit inside a tile.
        for runs, rows, step in ((scale_runs, scales, 128), (bias_runs, bias, 64)):
            runs += [rows[r, c:c + 32].tobytes() for r in range(0, rows.shape[0], 3)
                     for c in range(0, rows.shape[1], step)]

    def compile(sizes, *flags):
        vmfb = tmp_path / f"mlp_{sizes}.vmfb"
        result = subprocess.run(
            [str(torq_compiler.file_path), str(mlir), "-o", str(vmfb), f"--torq-hw={chip_config.data['target']}",
             "--torq-target-host-triple=native", "--torq-disable-slicing",
             "--torq-enable-split-constants-optimization", f"--torq-batch-sizes={sizes}", *flags],
            check=True, capture_output=True, text=True, timeout=600,
        )
        with zipfile.ZipFile(vmfb) as image:
            payload = b"".join(image.read(n) for n in image.namelist() if n.endswith("_torq_fb.fb"))
        return [[payload.count(run) for run in runs] for runs in (scale_runs, bias_runs)], result.stderr

    prefill, _ = compile("128")
    # Every run is in the prefill image, so the comparison below checks each of them.
    assert all(n > 0 for counts in prefill for n in counts)
    both, ir = compile("1,128", "--mlir-print-ir-after=torq-linalg-to-torqhl-conversion",
                       "--mlir-elide-resource-strings-if-larger=16")
    # The size-1 export lowers every matmul to a mixed-quant matmul: the generic dequant would share
    # the data as well. The TileAndFuse memory probes (extracted_ops_*) print dumps too.
    exports = [dump for dump in ir.split("IR Dump After")[1:] if "func.func @main_" in dump]
    decode = [dump for dump in exports if '"torq_hl.mixed_quant_matmul"' in dump]
    assert len(decode) == 1 and not re.search(r"linalg\.(generic|matmul|batch_matmul)", decode[0])
    assert both == prefill
