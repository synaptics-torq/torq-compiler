# Copyright 2026 Synaptics Inc.
#
# Licensed under the Apache License v2.0 with LLVM Exceptions.
# See https://llvm.org/LICENSE.txt for license information.
# SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

"""Unit tests for the weight-only ONNX quantization module (ModelProto and file I/O)."""

import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from torq.lab.quantization.onnx.fake import onnx_fake_quantize
from torq.lab.quantization.onnx.weights import (
    QuantizationConfig,
    SensitivityResult,
    SensitivityResults,
    onnx_weights_quantize,
    onnx_weights_quantize_file,
)


def _make_matmul_model() -> onnx.ModelProto:
    weight = numpy_helper.from_array(
        np.random.randn(64, 16).astype(np.float32), "weight"
    )
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weight"], ["output"], name="MatMul_0")],
        "weights-quant-matmul",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [2, 64])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 16])],
        [weight],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    return model


def _dql_nodes(model: onnx.ModelProto):
    return [n for n in model.graph.node if n.op_type == "DequantizeLinear"]


def test_onnx_weights_quantize_in_memory():
    """onnx_weights_quantize takes and returns a ModelProto (no files)."""
    quantized = onnx_weights_quantize(_make_matmul_model(), bits=8)
    onnx.checker.check_model(quantized, full_check=True)
    assert isinstance(quantized, onnx.ModelProto)
    assert len(_dql_nodes(quantized)) == 1
    inits = {i.name: i for i in quantized.graph.initializer}
    assert inits["weight_quantized"].data_type == TensorProto.INT8
    assert inits["weight_scales"].data_type == TensorProto.FLOAT
    assert inits["weight_zero_points"].data_type == TensorProto.INT8


def test_onnx_weights_quantize_int4_in_memory():
    quantized = onnx_weights_quantize(_make_matmul_model(), bits=4)
    onnx.checker.check_model(quantized, full_check=True)
    inits = {i.name: i for i in quantized.graph.initializer}
    assert inits["weight_quantized"].data_type == TensorProto.INT4
    assert inits["weight_scales"].data_type == TensorProto.FLOAT
    assert inits["weight_zero_points"].data_type == TensorProto.INT4


def test_onnx_weights_quantize_dequantize_bakes_in_the_error():
    """dequantize_weights writes the quantized round trip back over the weights.

    The model keeps its fp32 dtypes: narrowing is a compile-time choice
    (--torq-convert-dtypes), not something the quantizer rewrites.
    """
    model = _make_matmul_model()
    original = {i.name: numpy_helper.to_array(i) for i in model.graph.initializer}

    quantized = onnx_weights_quantize(model, bits=8, dequantize_weights=True)

    assert not _dql_nodes(quantized)
    weights = {i.name: numpy_helper.to_array(i) for i in quantized.graph.initializer}
    assert not np.array_equal(weights["weight"], original["weight"])
    assert quantized.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT


def test_fake_quantization_rounds_weights_and_keeps_fp32_onnx():
    model = _make_matmul_model()
    weights = np.full((64, 16), 1.00390625, dtype=np.float32)
    model.graph.initializer[0].CopyFrom(numpy_helper.from_array(weights, "weight"))

    rounded = onnx_fake_quantize(model)

    onnx.checker.check_model(rounded, full_check=True)
    init = rounded.graph.initializer[0]
    assert init.data_type == TensorProto.FLOAT
    np.testing.assert_array_equal(numpy_helper.to_array(init), np.ones_like(weights))
    assert rounded.graph.input[0].type.tensor_type.elem_type == TensorProto.FLOAT
    assert rounded.graph.output[0].type.tensor_type.elem_type == TensorProto.FLOAT


def test_weight_quantization_rejects_bf16_source():
    model = _make_matmul_model()
    model.graph.input[0].type.tensor_type.elem_type = TensorProto.BFLOAT16
    with pytest.raises(ValueError, match="require FP32 source ONNX"):
        onnx_weights_quantize(model, bits=8)


@pytest.mark.parametrize("dequantize_weights", [False, True])
def test_sensitivity_config_can_leave_weights_unquantized(tmp_path, dequantize_weights):
    config = SensitivityResults([
        SensitivityResult("MatMul_0", kl_divergence={4: 0.2, 8: 0.3})
    ]).to_config()
    path = tmp_path / "quantization.json"
    config.save(path)
    assert json.loads(path.read_text())["layers"] == {"MatMul_0": None}
    config = QuantizationConfig.load(path)
    assert config.get("MatMul_0") is None
    assert config.get("other_layer").bits == 4

    model = _make_matmul_model()
    weight_values = np.linspace(-1, 1, 64 * 16, dtype=np.float32).reshape(64, 16)
    other_weight = numpy_helper.from_array(weight_values, "other_weight")
    model.graph.initializer.append(other_weight)
    model.graph.node.append(
        helper.make_node("MatMul", ["input", "other_weight"], ["other_output"], name="other_layer")
    )
    model.graph.output.append(
        helper.make_tensor_value_info("other_output", TensorProto.FLOAT, [2, 16])
    )
    original_weight = model.graph.initializer[0].SerializeToString()

    quantized = onnx_weights_quantize(model, config=config, dequantize_weights=dequantize_weights)

    onnx.checker.check_model(quantized, full_check=True)
    assert quantized.graph.initializer[0].SerializeToString() == original_weight
    if dequantize_weights:
        assert not _dql_nodes(quantized)
        assert not np.array_equal(numpy_helper.to_array(quantized.graph.initializer[1]), weight_values)
    else:
        dql, = _dql_nodes(quantized)
        assert dql.name == "other_layer/DequantizeLinear"


def test_quantization_config_rejects_legacy_16_bit_skip(tmp_path):
    path = tmp_path / "quantization.json"
    path.write_text(json.dumps({"layers": {"MatMul_0": {"bits": 16}}}))

    with pytest.raises(ValueError, match="bits must be 4 or 8, got 16.*'layers' to null"):
        QuantizationConfig.load(path)


def test_onnx_weights_quantize_file(tmp_path):
    """onnx_weights_quantize_file takes and writes file paths."""
    model_path = tmp_path / "model.onnx"
    output_path = tmp_path / "model_weights.onnx"
    onnx.save(_make_matmul_model(), model_path)

    returned = onnx_weights_quantize_file(model_path, output_path, bits=8)

    assert returned == output_path
    assert output_path.exists()
    assert _dql_nodes(onnx.load(str(output_path)))


def test_onnx_weights_quantize_matches_file_flow(tmp_path):
    """Both I/O variants run the same core pass and agree on the graph."""
    in_memory = onnx_weights_quantize(_make_matmul_model(), bits=4)
    model_path = tmp_path / "model.onnx"
    output_path = tmp_path / "model_weights.onnx"
    onnx.save(_make_matmul_model(), model_path)
    onnx_weights_quantize_file(model_path, output_path, bits=4)
    from_file = onnx.load(str(output_path))

    assert [n.op_type for n in in_memory.graph.node] == [
        n.op_type for n in from_file.graph.node
    ]
