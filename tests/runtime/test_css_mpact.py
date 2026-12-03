import pytest

from torq.testing.iree import MODELS_DIR
from torq.testing.comparison import compare_test_results
from .keras_models import conv_act_model

from torq.testing.cases import Case

from .keras_models import conv_act_model

from torq.testing.versioned_fixtures import versioned_hashable_object_fixture


def get_test_cases():

    test_cases = []

    for name in ["matmul-notile", "softmax-1x1000xi8"]:
        test_cases.append(Case("tosa_" + name, {
            "mlir_model_file": "static_mlir_model_file",
            "static_mlir_model_file": MODELS_DIR / (
                "tosa_ops_host_css" if name == "softmax-1x1000xi8" else "tosa_ops"
            ) / (name + ".mlir")
        }))

    for name in ["tensor_pad"]:
        test_cases.append(Case("linalg_" + name, {
            "mlir_model_file": "static_mlir_model_file",
            "static_mlir_model_file": MODELS_DIR / "linalg_ops" / (name + ".mlir")
        }))

    # operations that the CSS program tiles to fit its stack
    for name in [
        "matmul-dtcm-tile",
        "matmul-dtcm-tile-partial",
        "matmul-lram-tile",
        "elementwise-inplace-dtcm-tile",
    ]:
        test_cases.append(Case("css_" + name, {
            "mlir_model_file": "static_mlir_model_file",
            "static_mlir_model_file": MODELS_DIR / "css_ops" / (name + ".mlir")
        }))

    test_cases.append(Case("keras_conv_act_model", {
        "keras_model": "conv_act_model",
        "mlir_model_file": "tflite_mlir_model_file",
        "tflite_model_file": "quantized_tflite_model_file"
    }))

    return test_cases


@pytest.fixture(params=get_test_cases())
def case_config(request):

    return {        
        "input_data": "tweaked_random_input_data",
        "torq_compiler_options": ["--torq-disable-slices"],
        **request.param.data
    }


@pytest.mark.ci
@pytest.mark.host_sim_smoke
def test_mlir_files(request, torq_results, llvmcpu_reference_results, case_config):    
    compare_test_results(request, torq_results, llvmcpu_reference_results, case_config)
