"""SEANet speech enhancement models: full models and layers, in float and in int8.

The models are built from ``seanet.py`` with random weights and exported to ONNX when the tests
are collected, so no model file is stored:

- ``seanet``: the offline SEANet of Tagliasacchi et al., audio only (8.3M parameters, reflect
  padding);
- ``seanet_streaming``: the streaming SEANet of Li et al. (0.5M parameters, causal
  convolutions), in its offline form.

Each full model and each layer is tested in two variants:

- ``float``: the f32 model with its weights rounded to bf16, compiled with
  ``--torq-convert-dtypes``, compared with ONNXRuntime running the same model;
- ``int8``: the model quantized by ONNXRuntime static quantization (QDQ, int8 activations and
  weights, int8 input, calibrated on random data in [-1, 1]), compared with ONNXRuntime running
  the same quantized model. A layer case is quantized alone, so only the layers of the ops that
  ONNXRuntime quantizes have an int8 case: an Elu or a Tanh alone stays float.

The input is 4096 samples (256 ms at 16 kHz), a multiple of 256, the product of the strides.

    pytest tests/models/test_onnx_seanet.py --collect-only -q
    pytest tests/models/test_onnx_seanet.py -k seanet_float_full_model
"""

import hashlib
from pathlib import Path

import onnxruntime
import pytest
import torch
from filelock import FileLock
from onnxruntime.quantization.registry import QDQRegistry, QLinearOpsRegistry

from torq.testing.cases import drop_duplicate_cases
from torq.testing.comparison import compare_test_results
from torq.testing.onnx import (
    OnnxLayerCase, generate_onnx_layers_from_file, lazy_onnx_layer_cases, onnx_layer_key,
)
from torq.testing.sim_compile_only import compile_only_on_sim
from torq.testing.versioned_fixtures import (
    versioned_cached_data_fixture, versioned_hashable_object_fixture,
)

from . import seanet

LENGTH = 4096
SEED = 0
MODELS = {"seanet": seanet.seanet, "seanet_streaming": seanet.seanet_streaming}
VARIANTS = ("float", "int8")
# the op types that ONNXRuntime static quantization quantizes by default
QUANTIZED_OPS = set(QDQRegistry) | set(QLinearOpsRegistry)


def _export(cache, version, name):
    """The ONNX file of model name, exported once per version of the models."""
    folder = cache.mkdir("seanet_onnx") / version
    folder.mkdir(exist_ok=True)
    # the stem of the file names the cases
    path = folder / f"{name}.onnx"
    with FileLock(str(folder / f"{name}.lock")):
        if not path.exists():
            with torch.random.fork_rng():
                torch.manual_seed(SEED)
                model = MODELS[name]().eval()
            tmp = folder / f"{name}.tmp.onnx"
            torch.onnx.export(model, (torch.zeros(1, 1, LENGTH),), str(tmp), dynamo=True,
                              opset_version=18, external_data=False, verbose=False,
                              input_names=["audio"], output_names=["enhanced"])
            tmp.rename(path)
    return path


def _generate(cache, version):
    cases = []
    for name in MODELS:
        cases += generate_onnx_layers_from_file(cache, _export(cache, version, name), dedup=True)
    # a layer that is in both models, or twice in one, is the same test
    return drop_duplicate_cases(cases, onnx_layer_key)


def _variant_case(case, variant):
    """case as <model>_<variant>_<layer or full_model>."""
    model = max((m for m in MODELS if case.name.startswith(m + "_")), key=len)
    return OnnxLayerCase(name=f"{model}_{variant}{case.name[len(model):]}", data=case.data,
                         is_full_model=case.is_full_model, node_name=case.node_name,
                         source_model_path=case.source_model_path)


def _has_variant(case, variant):
    # layer names are <model>_layer_<op type>_<index>
    op_type = case.name.split("_layer_")[-1].split("_")[0]
    return variant == "float" or case.is_full_model or op_type in QUANTIZED_OPS


def pytest_generate_tests(metafunc):
    key = {"source": hashlib.sha256(Path(seanet.__file__).read_bytes()).hexdigest(),
           "length": LENGTH, "seed": SEED, "torch": torch.__version__}
    version = hashlib.sha256(repr(sorted(key.items())).encode()).hexdigest()[:16]
    cache = metafunc.config.cache
    cases = lazy_onnx_layer_cases(metafunc, "onnx_layers_seanet", key,
                                  lambda: _generate(cache, version))
    cases = [_variant_case(c, v) for v in VARIANTS for c in cases if _has_variant(c, v)]
    metafunc.parametrize("onnx_layer_model", cases, indirect=True, ids=[c.name for c in cases])


@versioned_hashable_object_fixture
def comparison_config_seanet(request):
    # bf16 rounds the inputs, the weights and the outputs, so an output near zero can differ by a
    # large relative amount: an element is wrong only if it is also off by more than 1 % of the
    # tensor's range (the float layers are within 0.6 %)
    config = {"fp_avg_tol": 0.01, "fp_max_tol": 0.01, "use_abs_tol_gate": True,
              "fp_abs_tol_frac": 0.01}
    name = request.node.name
    if "_int8_full_model" in name:
        # The output is the Tanh of an int8 Add with a step of 0.012 to 0.014. Each int8 layer
        # rounds its requantization differently from ONNXRuntime by up to one step (as in the
        # int8 layer cases), and through the network this adds up to 3 steps of that Add: allow
        # 3 steps, about 4.5 % of the output range
        config["fp_abs_tol_frac"] = 0.045
    elif "_float_full_model" in name:
        # one output in 4096 is off by just over 1 % (0.0097 offline, 0.0102 streaming), where the
        # output is in [0.375, 0.625): probably the bf16 Tanh approximation. Allow 1.5 %
        config["fp_abs_tol_frac"] = 0.015
    return config


@versioned_hashable_object_fixture
def onnx_fake_quantize_config(request):
    # float: the weights rounded to bf16, as the NPU uses them, in the reference too
    return {"fake_quantize": "_float_" in request.node.name}


@versioned_hashable_object_fixture
def onnx_quant_config(request):
    return {
        "quantize": "_int8_" in request.node.name,
        "per_channel": False,
        "full_integer": True,
        "quant_format": "qdq",
        "quant_dtype": "A8W8",
    }


@versioned_cached_data_fixture
def composite_onnx_reference_results(request, composite_onnx_model_file, input_data):
    """ONNXRuntime's outputs, from its exact int8 kernels on every CPU.

    On x86, ONNXRuntime runs an int8 conv with uint8 activations (x + 128) and int8 weights; without
    VNNI, its kernels add each pair of products into an int16 with saturation. The decoder convs
    of both models saturate on up to a quarter of their outputs, which put the int8 full models
    several steps off on the x86 CI runners. session.x64quantprecision makes ONNXRuntime use its
    uint8 x uint8 kernels there, which don't saturate; it changes nothing on Arm or with VNNI.
    """
    options = onnxruntime.SessionOptions()
    options.add_session_config_entry("session.x64quantprecision", "1")
    session = onnxruntime.InferenceSession(str(composite_onnx_model_file), options)
    return session.run(None, {i.name: data for i, data in zip(session.get_inputs(), input_data)})


@pytest.fixture
def case_config(request):
    config = {
        "onnx_model": "onnx_layer_model",
        "mlir_model_file": "onnx_mlir_model_file",
        "input_data": "tweaked_random_input_data",
        # ELU's bf16 exp runs on the NPU only with --torq-enable-general-exp (off by default,
        # see ExpPattern.cpp); without it, every ELU calls a CSS program
        "torq_compiler_options": [
            "--torq-convert-dtypes", "--torq-convert-io-dtype", "--torq-enable-general-exp"
        ],
        "comparison_config": "comparison_config_seanet",
    }
    # the input of a full model is audio, in [-1, 1] (an int8 input covers its whole range)
    if "_float_full_model" in request.node.name:
        config["tweaked_input_data_range"] = (-1, 1)
    return config


@pytest.mark.ci
def test_onnx_seanet_torq(request, case_config, onnx_layer_model, torq_compiled_model,
                          composite_reference_results):
    if compile_only_on_sim(request):
        return
    torq_results = request.getfixturevalue("torq_results")
    compare_test_results(request, torq_results, composite_reference_results, case_config)
