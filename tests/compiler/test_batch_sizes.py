# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

import subprocess

import numpy as np
import pytest

from torq.lab.pipeline.io import MlirIoSpec, TensorType
from torq.testing.versioned_fixtures import versioned_cached_data_fixture, versioned_hashable_object_fixture

# A model with a dynamic batched dim compiled with --torq-batch-sizes: every dispatch gets one static
# export per size in one executable (ADR0011). The host selects the export from the dim of each call;
# a call with another size fails.

K, H, N = 64, 128, 32
SIZES = (1, 4)
UNSUPPORTED_SIZE = 3

_MLP = f"""
func.func @main(%x: tensor<?x{K}xf32>, %w1: tensor<{K}x{H}xf32>, %w2: tensor<{H}x{N}xf32>) -> tensor<?x{N}xf32> {{
  %c0 = arith.constant 0 : index
  %zero = arith.constant 0.0 : f32
  %s = tensor.dim %x, %c0 : tensor<?x{K}xf32>
  %e1 = tensor.empty(%s) : tensor<?x{H}xf32>
  %f1 = linalg.fill ins(%zero : f32) outs(%e1 : tensor<?x{H}xf32>) -> tensor<?x{H}xf32>
  %h = linalg.matmul ins(%x, %w1 : tensor<?x{K}xf32>, tensor<{K}x{H}xf32>) outs(%f1 : tensor<?x{H}xf32>) -> tensor<?x{H}xf32>
  %e2 = tensor.empty(%s) : tensor<?x{N}xf32>
  %f2 = linalg.fill ins(%zero : f32) outs(%e2 : tensor<?x{N}xf32>) -> tensor<?x{N}xf32>
  %y = linalg.matmul ins(%h, %w2 : tensor<?x{H}xf32>, tensor<{H}x{N}xf32>) outs(%f2 : tensor<?x{N}xf32>) -> tensor<?x{N}xf32>
  return %y : tensor<?x{N}xf32>
}}
"""

_BATCH_SIZES_OPTION = "--torq-batch-sizes=" + ",".join(map(str, SIZES))


@pytest.fixture(scope="module")
def mlp_mlir(tmp_path_factory):
    path = tmp_path_factory.mktemp("batch_sizes") / "mlp.mlir"
    path.write_text(_MLP)
    return path


# One case per row count: all compile the same executable (the compile is shared), the compiled
# sizes run their export, and the other size must fail the call.
@pytest.fixture(params=(*SIZES, UNSUPPORTED_SIZE), ids=lambda m: f"rows{m}")
def case_config(request, mlp_mlir):
    return {
        "mlir_model_file": "static_mlir_model_file",
        "static_mlir_model_file": mlp_mlir,
        "input_data": "mlp_input_data",
        "rows": request.param,
        "torq_compiler_options": ["--iree-input-type=none", _BATCH_SIZES_OPTION],
        # moving the executable by a page checks the relocations of every export
        "torq_runtime_options": ["--torq_rebase=4096"],
    }


# The shared parser keeps the dynamic row count of the MLIR signature: give the static shapes of
# this case.
@versioned_hashable_object_fixture
def mlir_io_spec(case_config):
    m = case_config["rows"]
    return MlirIoSpec(
        inputs=[TensorType([m, K], "f32"), TensorType([K, H], "f32"), TensorType([H, N], "f32")],
        outputs=[TensorType([m, N], "f32")],
    )


@versioned_cached_data_fixture
def mlp_input_data(request, mlir_io_spec):
    rng = np.random.default_rng(0)
    w1 = (rng.standard_normal((K, H)) * 0.1).astype(np.float32)
    w2 = (rng.standard_normal((H, N)) * 0.1).astype(np.float32)
    x = rng.standard_normal(mlir_io_spec.inputs[0].shape).astype(np.float32)
    return [x, w1, w2]


@pytest.mark.ci
@pytest.mark.host_sim_smoke
def test_compiled_sizes_run_and_others_fail(request, case_config, input_data, runtime_hw_type, chip_config):
    # torq_results is requested in the body (the unsupported size must fail it), so name the runtime
    # and the chip here for the plugin to run the test for each of them
    if case_config["rows"] not in SIZES:
        with pytest.raises(Exception) as failure:
            request.getfixturevalue("torq_results")
        assert f"is not one of the compiled sizes ({_BATCH_SIZES_OPTION})" in str(failure.value)
        return

    x, w1, w2 = input_data.data
    y = request.getfixturevalue("torq_results").data[0]
    ref = x @ w1 @ w2
    assert np.abs(y - ref).max() <= 0.01 * np.abs(ref).max()


def _compile(torq_compiler, runtime_hw_type, chip_config, mlp_mlir, vmfb, batch_sizes_option):
    # Compile only: one run per chip is enough. Requesting runtime_hw_type makes the plugin run the
    # test for each chip; the C model runtimes run it, the hardware runtimes would only repeat it.
    if runtime_hw_type.data not in ("sim", "host_sim"):
        pytest.skip("compile-only check, run with the C model runtimes")
    return subprocess.run(
        [str(torq_compiler.file_path), str(mlp_mlir), "-o", str(vmfb), "--iree-input-type=none",
         f"--torq-hw={chip_config.data['target']}", "--torq-target-host-triple=native", batch_sizes_option],
        capture_output=True, text=True, timeout=600,
    )


@pytest.mark.ci
def test_sizes_are_in_the_entry_point_reflection(torq_compiler, runtime_hw_type, chip_config, mlp_mlir, tmp_path):
    import iree.runtime as ireert

    vmfb = tmp_path / "mlp.vmfb"
    result = _compile(torq_compiler, runtime_hw_type, chip_config, mlp_mlir, vmfb, _BATCH_SIZES_OPTION)
    assert result.returncode == 0, result.stderr
    module = ireert.VmModule.mmap(ireert.VmInstance(), str(vmfb))
    assert module.lookup_function("main").reflection["torq.batch_sizes"] == ",".join(map(str, SIZES))


@pytest.mark.ci
def test_duplicate_sizes_are_rejected(torq_compiler, runtime_hw_type, chip_config, mlp_mlir, tmp_path):
    result = _compile(torq_compiler, runtime_hw_type, chip_config, mlp_mlir, tmp_path / "mlp.vmfb",
                      "--torq-batch-sizes=4,4")
    assert result.returncode != 0
    assert "--torq-batch-sizes must list distinct positive sizes" in result.stderr
