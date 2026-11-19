"""Small int8 models of a robot's reflex layer, which reacts within milliseconds to touch,
temperature or force events.

Each model is built with Keras, quantized to int8 TFLite, imported to TOSA and compiled for Torq;
the results are compared with the TFLite runtime. They must run on the NPU slices only, so they
are compiled with the host and the CSS disabled.

Usage:
    pytest tests/models/test_keras_reflex.py -m ci --torq-chips sl2610-v1
"""

import hashlib
from pathlib import Path

import pytest
import tensorflow as tf

from torq.testing.cases import Case
from torq.testing.comparison import compare_test_results
from torq.testing.keras_builder import functional
from torq.testing.versioned_fixtures import (
    versioned_hashable_object_fixture,
    versioned_unhashable_object_fixture,
)

L = tf.keras.layers


def _tactile_cnn(x):
    # 16x16 fingertip taxel array, 2 channels (pressure, temperature) -> hot / sharp / slip / normal
    x = L.Conv2D(16, 3, padding="same", activation="relu")(x)
    x = L.Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)
    x = L.Conv2D(32, 3, strides=2, padding="same", activation="relu")(x)
    x = L.GlobalAveragePooling2D()(x)
    return L.Dense(4)(x)


def _temporal_1d(x):
    # 64-sample window (64 ms at 1 kHz) of 8 channels: temperature and its derivative, force,
    # acceleration
    x = L.Conv1D(32, 5, padding="same", activation="relu")(x)
    x = L.Conv1D(32, 5, strides=2, padding="same", activation="relu")(x)
    x = L.Conv1D(64, 3, strides=2, padding="same", activation="relu")(x)
    x = L.GlobalAveragePooling1D()(x)
    return L.Dense(4)(x)


def _mlp_policy(x):
    # reflex policy: 64 features (state and event) -> 12 joint offsets
    x = L.Dense(128, activation="relu")(x)
    x = L.Dense(128, activation="relu")(x)
    return L.Dense(12)(x)


def _tactile_dw(x):
    # 32x32 tactile or thermal image, 3 channels, MobileNet-style blocks
    x = L.Conv2D(16, 3, strides=2, padding="same", activation="relu")(x)
    for filters, strides in ((32, 1), (64, 2), (64, 1), (128, 2)):
        x = L.DepthwiseConv2D(3, strides=strides, padding="same", activation="relu")(x)
        x = L.Conv2D(filters, 1, activation="relu")(x)
    x = L.GlobalAveragePooling2D()(x)
    return L.Dense(4)(x)


def _tiny_transformer(x):
    # 16 tokens (taxel patches or time steps) x 32 features, one encoder block
    a = L.MultiHeadAttention(num_heads=2, key_dim=16)(x, x)
    x = L.LayerNormalization()(x + a)
    f = L.Dense(64, activation="relu")(x)
    f = L.Dense(32)(f)
    x = L.LayerNormalization()(x + f)
    x = L.GlobalAveragePooling1D()(x)
    return L.Dense(4)(x)


MODELS = {
    "tactile_cnn": functional((16, 16, 2), _tactile_cnn),
    "temporal_1d": functional((64, 8), _temporal_1d),
    "mlp_policy": functional((64,), _mlp_policy),
    "tactile_dw": functional((32, 32, 3), _tactile_dw),
    "tiny_transformer": functional((16, 32), _tiny_transformer),
}

# --torq-convert-dtypes: the int8 LayerNorm has an f32 part, which runs on the NPU in bf16
COMPILER_OPTIONS = ["--torq-convert-dtypes", "--torq-disable-host", "--torq-disable-css"]

# the hash of this file versions the cached results: it changes with the models
_SRC_HASH = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


@versioned_hashable_object_fixture
def reflex_case_data(case_config):
    return case_config["_case"]


@versioned_unhashable_object_fixture
def reflex_model(request, reflex_case_data):
    name = reflex_case_data["model"]
    request.getfixturevalue("record_property")("compiler_input", f"keras:test_keras_reflex.{name}")
    return MODELS[name]()


@pytest.fixture(params=[Case(f"full_model_{name}", {"model": name, "src_hash": _SRC_HASH})
                        for name in MODELS])
def case_config(request, runtime_hw_type, chip_config):
    return {
        "_case": request.param.data,
        "keras_model": "reflex_model",
        "mlir_model_file": "tflite_mlir_model_file",
        "tflite_model_file": "quantized_tflite_model_file",
        "input_data": "tweaked_random_input_data",
        "quantize_to_int16": False,
        "torq_compiler_options": list(COMPILER_OPTIONS),
    }


@pytest.mark.ci
@pytest.mark.astra_machina_sl_ci
def test_keras_reflex_tflite_torq(request, torq_results, tflite_reference_results, case_config):
    compare_test_results(request, torq_results, tflite_reference_results, case_config)


def test_keras_reflex_llvmcpu_tflite(request, llvmcpu_reference_results, tflite_reference_results,
                                     case_config):
    compare_test_results(request, llvmcpu_reference_results, tflite_reference_results, case_config)
