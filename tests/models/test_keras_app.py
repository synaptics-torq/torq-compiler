import pytest

from torq.testing.comparison import compare_test_results
from torq.testing.tensorflow import generate_layers_from_model
from torq.testing.iree import llvmcpu_reference_results
from torq.testing.cases import Case, drop_duplicate_cases, get_test_cases_from_tf_model, keras_layer_key
from torq.testing.versioned_fixtures import collection_data, versioned_hashable_object_fixture

import tensorflow as tf

@versioned_hashable_object_fixture
def comparison_config_for_keras_full_models():
    # int8 rounding differences add up through the layers of a full model: the largest is 11
    # (resnet50 on sr200-v1, #3171), see MODELS. Part of it is the NPU rescale rounding once where
    # the CSS rounds twice, so moving channels between the two changes the result:
    # https://github.com/synaptics-torq/torq-compiler-dev/issues/3270
    return {'int_tol': 11, 'int_thld': 11}

def get_model_cases(model_name, input_shape, include_top=False, full_model=False):
    cases = []
    tf.keras.utils.set_random_seed(21321)
    inputs = tf.keras.Input(shape=input_shape, batch_size=1)

    model_class = {
        "resnet50": tf.keras.applications.ResNet50,
        "vgg16": tf.keras.applications.VGG16,
        "xception": tf.keras.applications.Xception,
        "inceptionv3": tf.keras.applications.InceptionV3,
        "inceptionresnetv2": tf.keras.applications.InceptionResNetV2,
        "densenet121": tf.keras.applications.DenseNet121,
        "nasnetmobile": tf.keras.applications.NASNetMobile,
        "efficientnetb0": tf.keras.applications.EfficientNetB0,
        "convnext_tiny": tf.keras.applications.ConvNeXtTiny
    }.get(model_name.lower())

    if model_class is None:
        raise ValueError(f"Unsupported model name: {model_name}")

    model = model_class(weights=None, input_tensor=inputs, include_top=include_top)

    return get_test_cases_from_tf_model(model, model_name, full_model)


# (name, input shape, test the full model instead of its layers)
#
# Only the full models are tested: testing every layer cost much more CI time. Set the flag to False
# to test the layers of a model instead (for example to find which layer of a failing full model is
# wrong).
#
# Largest difference with TFLite on main df31c0e7, the same on sl2610-v1 and sr200-v1, with no
# value outside the tolerance (see comparison_config_for_keras_full_models).
MODELS = [
    ("resnet50", (224, 224, 3), True),           # 11 on sr200-v1 (#3171, #3270), 10 on sl2610-v1
    ("vgg16", (224, 224, 3), True),              # 5
    ("xception", (299, 299, 3), True),           # 8
    ("inceptionv3", (299, 299, 3), True),        # 5 (sl2610-v1 only, see the xfails file)
    ("inceptionresnetv2", (299, 299, 3), True),  # 9
    ("densenet121", (224, 224, 3), True),        # 4
    ("nasnetmobile", (224, 224, 3), True),       # 7
    ("efficientnetb0", (224, 224, 3), True),     # 3
    ("convnext_tiny", (224, 224, 3), True),      # 2
]

# Full models too slow to run on the C model in CI: VGG16 and Xception didn't end in the 40 minutes
# of the job, ConvNeXt-Tiny and InceptionResNetV2 took 5 to 9 minutes. The C model job only compiles
# them (test_keras_app_compile). The Astra Machina board runs them and compares its outputs with
# TFLite only, as there are no C model outputs to compare with (no_cmodel_run).
NOT_RUN_ON_CMODEL = ("vgg16", "xception", "convnext_tiny", "inceptionresnetv2")


def _compute_test_cases():
    # the names of the layers, part of the test names, are numbered per process (conv2d_6): count
    # from 0 whatever was built before
    tf.keras.backend.clear_session()
    cases = []
    for model_name, input_shape, full_model in MODELS:
        cases += get_model_cases(model_name, input_shape, full_model=full_model)
    # a layer with the same configuration and input shapes as an earlier one (in the same model or
    # another one) is the same test
    cases = drop_duplicate_cases(cases, keras_layer_key)
    return [{"name": c.name, "data": c.data} for c in cases]


# the cases of this process, computed once for all the test functions
_test_cases = None


def pytest_generate_tests(metafunc):
    global _test_cases
    if "case_config" not in metafunc.fixturenames:
        return
    if _test_cases is None:
        # building the models takes about 20 s: cached across sessions (see collection_data)
        _test_cases = [Case(c["name"], c["data"]) for c in
                       collection_data(metafunc, "keras_app_cases", MODELS, _compute_test_cases)]
    test = metafunc.function.__name__
    params = []
    for case in _test_cases:
        full_model = case.name.startswith("full_model_")
        not_on_cmodel = full_model and case.name[len("full_model_"):] in NOT_RUN_ON_CMODEL
        if test == "test_keras_app_compile":
            if not_on_cmodel:
                params.append(pytest.param(case, marks=(pytest.mark.ci,)))
        elif test == "test_keras_app_tflite_torq":
            marks = (pytest.mark.no_cmodel_run,) if not_on_cmodel else (pytest.mark.ci,)
            # Only the full models run on the Astra Machina board
            if full_model:
                marks += (pytest.mark.astra_machina_sl_ci,)
            params.append(pytest.param(case, marks=marks))
        else:
            params.append(case)
    metafunc.parametrize("case_config", params, indirect=True)


@pytest.fixture
def case_config(request, runtime_hw_type, chip_config):

  extra_args = {}
  if "full_model" in request.param.name.lower():
    extra_args["comparison_config"] = "comparison_config_for_keras_full_models"

  if request.param.name.lower() == "layer_resnet50_conv3_block1_3_conv" and chip_config.data.get("target") == "SL2610":
    # Tiling this layer splits the large conv inputs into 64-element chunks
    # addressed through chained subviews; the buffer then no longer fits
    # alongside its neighbors, so the LRAM plan swaps it out and back in.
    # Regression for the fatal "LRAM plan: a view is used while its buffer is
    # swapped out" (synaptics-torq/torq-compiler-dev#2697).
    extra_args["torq_compiler_options"] = [
        "--torq-hl-tile-input-size-threshold=40000",
        "--torq-hl-tile-dim-size=64",
    ]

  aws_fpga = (runtime_hw_type.data == "aws_fpga")
  if aws_fpga:
    # Only run full model tests on AWS FPGA
    if "full_model" not in request.param.name.lower():
        pytest.skip("AWS FPGA only runs full model tests")

  # the largest full models (vgg16, convnext_tiny) take about 4 minutes on a local run
  compile_timeout = 60 * 20
  runtime_timeout = 60 * 20

  if "layer_" in request.param.name:
    compile_timeout = 60 * 5
    runtime_timeout = 60

  longer_test_timeout = [
      'inceptionv3_conv2d_6',
      'inceptionv3_conv2d_8',
      'layer_vgg16_block5_conv1',
      # Big VGG16 conv layers: the 1.9-2.5 GMAC block*_conv2 3x3 convs take
      # ~36-39s of single-threaded sim alone, leaving no headroom for the 60s
      # layer budget when CI's 18 workers oversubscribe the 16-vCPU runner.
      # The ~0.95 GMAC block*_conv1 convs take ~16-18s: same no-margin class.
      'layer_vgg16_block1_conv2',
      'layer_vgg16_block2_conv2',
      'layer_vgg16_block3_conv2',
      'xception_block2_sepconv2',
      'vgg16_block2_conv1',
      'vgg16_block2_conv2',
      'vgg16_block1_conv2',
      'vgg16_block3_conv1',
      'vgg16_block3_conv2',
      'vgg16_block4_conv2',
      'inceptionv3_conv2d_30',
      'inceptionresnetv2_conv2d_173',
      'inceptionresnetv2_conv2d_170',
      'resnet50_conv3_block1_1_conv',
      'resnet50_conv3_block1_0_conv',
      'xception_conv2d',
  ]
  if any(s in request.param.name.lower() for s in longer_test_timeout):
    compile_timeout = compile_timeout * 2
    runtime_timeout = runtime_timeout * 3

  keras_model = request.param.data

  return {
            "keras_model": "layer_model",
            "keras_layer_data": keras_model,
            "mlir_model_file": "tflite_mlir_model_file",
            "tflite_model_file": "quantized_tflite_model_file",
            "input_data": "tweaked_random_input_data",
            "quantize_to_int16": False,
            "torq_compiler_timeout": compile_timeout,
            "torq_runtime_timeout": runtime_timeout,
            **extra_args
        }

def test_keras_app_compile(torq_compiled_model):
    pass


# ci and astra_machina_sl_ci per case: see pytest_generate_tests
def test_keras_app_tflite_torq(request, tflite_reference_results, torq_results, case_config):
    compare_test_results(request, torq_results, tflite_reference_results, case_config)


def test_keras_app_llvmcpu_torq(request, llvmcpu_reference_results, torq_results, case_config):
    compare_test_results(request, torq_results, llvmcpu_reference_results, case_config)


def test_keras_app_llvmcpu_tflite(request, tflite_reference_results, llvmcpu_reference_results, case_config):
    compare_test_results(request, tflite_reference_results, llvmcpu_reference_results, case_config)
