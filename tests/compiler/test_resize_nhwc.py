"""NHWC kernels of torq_hl.ResizeNearestNeighbor.

No front end produces an NHWC resize yet (LinalgToTorqHL emits NCHW), so these tests build the op
directly with `nhwc = true`, compile it with the linalg-torq input pipeline and compare the
simulator output with numpy.
"""

import subprocess

import numpy as np
import pytest


@pytest.mark.ci
@pytest.mark.parametrize("input_shape, output_shape, scale_h, scale_w, dtype", [
    # upsample
    ((1, 4, 6, 16), (1, 8, 18, 16), 2, 3, "i8"),
    ((1, 3, 5, 20), (1, 6, 10, 20), 2, 2, "i16"),
    # downsample, including a cropped input and an H-only case
    ((1, 8, 12, 16), (1, 4, 4, 16), 2, 3, "i8"),
    ((1, 9, 7, 20), (1, 5, 3, 20), 2, 3, "i16"),
    ((1, 8, 8, 3), (1, 4, 8, 3), 2, 1, "i8"),
])
def test_resize_nhwc(
    input_shape, output_shape, scale_h, scale_w, dtype, torq_compiler, torq_runtime, tmp_path
):
    input_type = f"tensor<{'x'.join(map(str, input_shape))}x{dtype}>"
    output_type = f"tensor<{'x'.join(map(str, output_shape))}x{dtype}>"
    module = f"""module {{
  func.func @main(%input: {input_type}) -> {output_type} {{
    %init = tensor.empty() : {output_type}
    %out = "torq_hl.ResizeNearestNeighbor"(%init, %input) {{
      scale_h = {scale_h} : i64, scale_w = {scale_w} : i64, nhwc = true
    }} : ({output_type}, {input_type}) -> {output_type}
    return %out : {output_type}
  }}
}}"""
    source = tmp_path / "resize.mlir"
    source.write_text(module)
    vmfb = tmp_path / "model.vmfb"
    proc = subprocess.run([
        str(torq_compiler.file_path), str(source), "-o", str(vmfb),
        "--iree-input-type=linalg-torq", "--torq-hw=SL2610", "--torq-target-host-triple=native",
        "--torq-disable-host", "--torq-disable-css",
    ], capture_output=True, text=True)
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"

    numpy_dtype = np.int8 if dtype == "i8" else np.int16
    limits = np.iinfo(numpy_dtype)
    input_data = np.random.default_rng(0).integers(
        limits.min, limits.max + 1, size=input_shape, dtype=numpy_dtype)
    input_path = tmp_path / "input.npy"
    output_path = tmp_path / "output.npy"
    np.save(input_path, input_data)
    proc = subprocess.run([
        str(torq_runtime.file_path), f"--module={vmfb}", "--function=main", "--torq_hw_type=sim",
        f"--input=@{input_path}", f"--output=@{output_path}",
    ], capture_output=True, text=True, timeout=180)
    assert proc.returncode == 0, f"execution failed:\n{proc.stderr}"

    if output_shape[1] > input_shape[1] or output_shape[2] > input_shape[2]:
        expected = input_data.repeat(scale_h, axis=1).repeat(scale_w, axis=2)
    else:
        expected = input_data[:, ::scale_h, ::scale_w, :][:, :output_shape[1], :output_shape[2], :]
    np.testing.assert_array_equal(np.load(output_path), expected)
