"""Structural test for the per-channel depthwise conv re-fusion.

The TFLite to TOSA converter 2026.2.0 imports a grouped Conv2D with one group per channel (the
ConvNeXt depthwise conv) as C single-channel tosa.conv2d ops, each reading one channel through
tosa.slice, plus per-channel tosa.rescales and a tosa.concat. For large C this IR makes every
downstream pass scale super-linearly (the ConvNeXt-Tiny stage-3 768-channel conv took 25+ minutes
to compile).

torq-optimize-tosa-for-torq fuses it back into one tosa.depthwise_conv2d and one per-channel
tosa.rescale. The values are checked against TFLite by test_keras_ops.py.
"""

import subprocess

import pytest

from ..ops.keras_ops_models import (  # noqa: F401 (fixtures)
    keras_ops_case_data,
    keras_ops_cases,
    keras_ops_model,
)

# tests/testdata/keras_ops/grouped_conv.py
GROUPED_CONV_CASE = "grouped_conv_k3_groups16_8x8x16"


@pytest.fixture(params=[p for p in keras_ops_cases() if p.values[0].name == GROUPED_CONV_CASE])
def case_config(request):
    """The keras_ops case of GROUPED_CONV_CASE, for the tflite_mlir_model_file fixture."""
    data = request.param.data
    return {
        "_case": data,
        "keras_model": "keras_ops_model",
        "tflite_model_file": "quantized_tflite_model_file",
        "quantize_to_int16": data["quantize_to_int16"],
    }


@pytest.mark.ci
def test_grouped_conv_is_fused_into_one_depthwise_conv(
    torq_compiler, tmp_path, tflite_mlir_model_file
):
    model = tflite_mlir_model_file.file_path
    imported = open(model).read()
    if "tosa.concat" not in imported:
        pytest.skip("the converter imports the grouped conv as one conv: nothing to fuse")

    cmd = [
        str(torq_compiler.file_path),
        str(model),
        "-o",
        str(tmp_path / "model.vmfb"),
        "--torq-hw=SL2610",
        "--torq-target-host-triple=native",
        "--torq-disable-host",
        "--torq-disable-css",
        "--mlir-print-ir-after=torq-optimize-tosa-for-torq",
        "--mlir-elide-elementsattrs-if-larger=16",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"
    after = proc.stderr.split("IR Dump After OptimizeTosaForTorq")[-1]

    assert after.count("tosa.depthwise_conv2d") == 1, after
    assert "tosa.concat" not in after, after
    assert "tosa.conv2d " not in after, after
