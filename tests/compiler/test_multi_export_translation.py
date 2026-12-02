# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import subprocess

import ml_dtypes
import numpy as np
import pytest

from torq.lab.pipeline.io import MlirIoSpec, TensorType
from torq.testing.versioned_fixtures import versioned_cached_data_fixture, versioned_hashable_object_fixture

# An executable with two exports, as export specialization creates them: the same matmul at two
# sequence lengths, sharing one weight. The host selects the export from the dynamic dim, so
# running both lengths dispatches entry points 0 and 1 of one Torq executable (ADR0010).

K, N = 256, 512
SIZES = (2, 4)

_LAYOUT = (
    '#hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, '
    "#hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>"
)
_COUNT = """count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
        %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
        hal.return %x, %y, %z : index, index, index
      }"""


def _export(m, ordinal, last):
    if last:
        return f"      hal.executable.export public @mm_{m} ordinal({ordinal}) layout(#layout) {_COUNT}\n"
    return f"""      hal.executable.export public @mm_{m} ordinal({ordinal}) layout(#layout) condition(%arg0: !hal.device, %arg1: index) -> i1 {{
        %c = arith.constant {m} : index
        %0 = arith.cmpi eq, %arg1, %c : index
        hal.return %0 : i1
      }} fallback(@mm_{SIZES[ordinal + 1]}) {_COUNT}
"""


def _func(m, weight):
    t_in, t_out = f"tensor<1x{m}x{K}xbf16>", f"tensor<1x{m}x{N}xbf16>"
    return f"""        func.func @mm_{m}() {{
          %cst = arith.constant 0.000000e+00 : bf16
          %w = arith.constant dense<"{weight}"> : tensor<1x{K}x{N}xbf16>
          %c0 = arith.constant 0 : index
          %0 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(4096) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:{t_in}>
          %1 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(4096) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:{t_out}>
          %2 = iree_tensor_ext.dispatch.tensor.load %0, offsets = [0, 0, 0], sizes = [1, {m}, {K}], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:{t_in}> -> {t_in}
          %3 = tensor.empty() : {t_out}
          %4 = linalg.fill ins(%cst : bf16) outs(%3 : {t_out}) -> {t_out}
          %5 = linalg.batch_matmul ins(%2, %w : {t_in}, tensor<1x{K}x{N}xbf16>) outs(%4 : {t_out}) -> {t_out}
          iree_tensor_ext.dispatch.tensor.store %5, %1, offsets = [0, 0, 0], sizes = [1, {m}, {N}], strides = [1, 1, 1] : {t_out} -> !iree_tensor_ext.dispatch.tensor<writeonly:{t_out}>
          return
        }}
"""


def _program(weight):
    exports = "".join(_export(m, i, i == len(SIZES) - 1) for i, m in enumerate(SIZES))
    funcs = "".join(_func(m, weight) for m in SIZES)
    return f"""#target = #hal.executable.target<"torq", "torq-fb">
#layout = {_LAYOUT}
#device = #hal.device.target<"torq", [#target]> : !hal.device
module attributes {{stream.affinity.default = #hal.device.affinity<@__device_0>}} {{
  util.global private @__device_0 = #device
  hal.executable private @mm_exe {{
    hal.executable.variant public @torq_fb target(#target) {{
{exports}      builtin.module {{
{funcs}      }}
    }}
  }}
  util.func public @mm(%arg0: !hal.buffer_view) -> !hal.buffer_view attributes {{iree.abi.stub, iree.reflection = {{iree.abi.declaration = "sync func @mm(%input0: tensor<1x?x{K}xbf16>) -> (%output0: tensor<1x?x{N}xbf16>)"}}}} {{
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %cK = arith.constant {K} : index
    %cin = arith.constant {K * 2} : index
    %cout = arith.constant {N * 2} : index
    %0 = hal.buffer_view.dim<%arg0 : !hal.buffer_view>[1] : index
    %bf16 = hal.element_type<bf16> : i32
    %dense = hal.encoding_type<dense_row_major> : i32
    hal.buffer_view.assert<%arg0 : !hal.buffer_view> message("input0") shape([%c1, %0, %cK]) type(%bf16) encoding(%dense)
    %1 = arith.muli %0, %cin : index
    %2 = arith.muli %0, %cout : index
    %3 = stream.tensor.import on(#hal.device.affinity<@__device_0>) %arg0 : !hal.buffer_view -> tensor<1x?x{K}xbf16>{{%0}} in !stream.resource<external>{{%1}}
    %result, %t = stream.resource.alloca uninitialized on(#hal.device.affinity<@__device_0>) : !stream.resource<external>{{%2}} => !stream.timepoint
    %4 = arith.index_castui %0 : index to i32
    %5 = stream.cmd.execute on(#hal.device.affinity<@__device_0>) await(%t) => with(%3 as %arg1: !stream.resource<external>{{%1}}, %result as %arg2: !stream.resource<external>{{%2}}) {{
      stream.cmd.dispatch @mm_exe::@torq_fb::@mm_{SIZES[0]}[%0](%4 : i32) {{
        ro %arg1[%c0 for %1] : !stream.resource<external>{{%1}},
        wo %arg2[%c0 for %2] : !stream.resource<external>{{%2}}
      }}
    }} => !stream.timepoint
    %6 = stream.timepoint.await %5 => %result : !stream.resource<external>{{%2}}
    %7 = stream.tensor.export on(#hal.device.affinity<@__device_0>) %6 : tensor<1x?x{N}xbf16>{{%0}} in !stream.resource<external>{{%2}} -> !hal.buffer_view
    util.return %7 : !hal.buffer_view
  }}
}}
"""


def _weight():
    return np.random.default_rng(0).standard_normal((K, N)).astype(ml_dtypes.bfloat16)


@pytest.fixture(scope="module")
def two_export_mlir(tmp_path_factory):
    path = tmp_path_factory.mktemp("multi_export") / "two_exports.mlir"
    path.write_text(_program("0x" + _weight().view(np.uint16).astype("<u2").tobytes().hex().upper()))
    return path


# One case per sequence length: both compile the same executable (the compile is shared), and each
# run dispatches the export of its length, so the two cases cover entry points 0 and 1.
@pytest.fixture(params=SIZES, ids=lambda m: f"seq{m}")
def case_config(request, two_export_mlir):
    return {
        "mlir_model_file": "static_mlir_model_file",
        "static_mlir_model_file": two_export_mlir,
        "input_data": "sequence_input_data",
        "sequence_length": request.param,
        # the input is a stream-level program whose executable already has its exports
        "torq_compiler_options": ["--compile-from=executable-configurations"],
        # moving the executable by a page checks the relocations of every entry point
        "torq_runtime_options": ["--torq_rebase=4096"],
    }


# The public function takes a buffer view with a dynamic dim, which the shared parsers don't read:
# give the static shapes of this case and the function name.
@versioned_hashable_object_fixture
def mlir_io_spec(case_config):
    m = case_config["sequence_length"]
    return MlirIoSpec(inputs=[TensorType([1, m, K], "bf16")], outputs=[TensorType([1, m, N], "bf16")])


@versioned_hashable_object_fixture
def torq_mlir_func_name():
    return "mm"


@versioned_cached_data_fixture
def sequence_input_data(request, mlir_io_spec):
    rng = np.random.default_rng(1)
    return [rng.standard_normal(spec.shape).astype(ml_dtypes.bfloat16) for spec in mlir_io_spec.inputs]


@pytest.mark.ci
@pytest.mark.host_sim_smoke
def test_exports_of_one_executable_run_from_one_image(torq_compiled_model, torq_results, input_data):
    # the weight is stored once for both exports
    weight = _weight()
    vmfb_size = torq_compiled_model.data.stat().st_size
    assert vmfb_size < 1.5 * weight.nbytes, vmfb_size

    x = input_data.data[0].astype(np.float32)
    y = torq_results.data[0].astype(np.float32)
    ref = x @ weight.astype(np.float32)
    assert np.abs(y - ref).max() <= 0.01 * np.abs(ref).max()


@pytest.mark.ci
def test_several_exports_need_relocations(torq_compiler, runtime_hw_type, chip_config, two_export_mlir, tmp_path):
    # Compile only: one run per chip is enough. Requesting runtime_hw_type makes the plugin run the
    # test for each chip; the C model runtimes run it, the hardware runtimes would only repeat it.
    if runtime_hw_type.data not in ("sim", "host_sim"):
        pytest.skip("compile-only check, run with the C model runtimes")
    result = subprocess.run(
        [str(torq_compiler.file_path), str(two_export_mlir), "-o", str(tmp_path / "mm.vmfb"),
         "--compile-from=executable-configurations", f"--torq-hw={chip_config.data['target']}",
         "--torq-target-host-triple=native", "--torq-emit-relocations=0"],
        capture_output=True, text=True, timeout=600,
    )
    assert result.returncode != 0
    assert "cannot be emitted with --torq-emit-relocations=false" in result.stderr
