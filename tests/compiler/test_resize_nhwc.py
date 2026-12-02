"""NHWC kernels of torq_hl.ResizeNearestNeighbor.

No front end produces an NHWC resize yet (LinalgToTorqHL emits NCHW), so these tests build the op
directly with `nhwc = true`, compile it with the linalg-torq input pipeline and compare the output
of the selected runtime with numpy.
"""

import numpy as np
import pytest

from torq.testing.versioned_fixtures import versioned_cached_data_fixture

CASES = [
    # upsample
    ((1, 4, 6, 16), (1, 8, 18, 16), 2, 3, "i8"),
    ((1, 3, 5, 20), (1, 6, 10, 20), 2, 2, "i16"),
    # downsample, including a cropped input and an H-only case
    ((1, 8, 12, 16), (1, 4, 4, 16), 2, 3, "i8"),
    ((1, 9, 7, 20), (1, 5, 3, 20), 2, 3, "i16"),
    ((1, 8, 8, 3), (1, 4, 8, 3), 2, 1, "i8"),
]


def _case_id(case):
    input_shape, output_shape, scale_h, scale_w, dtype = case
    return f"{'x'.join(map(str, input_shape))}-to-{'x'.join(map(str, output_shape))}-{dtype}"


def _module(input_shape, output_shape, scale_h, scale_w, dtype):
    input_type = f"tensor<{'x'.join(map(str, input_shape))}x{dtype}>"
    output_type = f"tensor<{'x'.join(map(str, output_shape))}x{dtype}>"
    return f"""module {{
  func.func @main(%input: {input_type}) -> {output_type} {{
    %init = tensor.empty() : {output_type}
    %out = "torq_hl.ResizeNearestNeighbor"(%init, %input) {{
      scale_h = {scale_h} : i64, scale_w = {scale_w} : i64, nhwc = true
    }} : ({output_type}, {input_type}) -> {output_type}
    return %out : {output_type}
  }}
}}"""


@pytest.fixture(params=CASES, ids=_case_id)
def case_config(request, tmp_path_factory):
    source = tmp_path_factory.mktemp("resize_nhwc") / "resize.mlir"
    source.write_text(_module(*request.param))
    return {
        "mlir_model_file": "static_mlir_model_file",
        "static_mlir_model_file": source,
        "input_data": "full_range_input_data",
        "resize_case": request.param,
        "torq_compiler_options": ["--iree-input-type=linalg-torq", "--torq-disable-host",
                                  "--torq-disable-css"],
    }


@versioned_cached_data_fixture
def full_range_input_data(request, mlir_io_spec):
    spec = mlir_io_spec.inputs[0]
    dtype = np.int8 if spec.fmt == "i8" else np.int16
    limits = np.iinfo(dtype)
    return [np.random.default_rng(0).integers(limits.min, limits.max + 1, size=spec.shape, dtype=dtype)]


@pytest.mark.ci
@pytest.mark.host_sim_smoke
def test_resize_nhwc(case_config, input_data, torq_results):
    input_shape, output_shape, scale_h, scale_w, _ = case_config["resize_case"]
    data = input_data.data[0]
    if output_shape[1] > input_shape[1] or output_shape[2] > input_shape[2]:
        expected = data.repeat(scale_h, axis=1).repeat(scale_w, axis=2)
    else:
        expected = data[:, ::scale_h, ::scale_w, :][:, :output_shape[1], :output_shape[2], :]
    np.testing.assert_array_equal(torq_results.data[0], expected)
