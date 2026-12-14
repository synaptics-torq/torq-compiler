import pytest
from torq.testing.cases import get_test_cases_from_files
from torq.testing.iree import list_mlir_files
from torq.testing.comparison import compare_test_results
from torq.testing.cases import Case
from torq.testing.versioned_fixtures import versioned_generated_file_fixture, VersionedUncachedData, _hash_data
from ..models.test_tflite_mbv2 import download_mobilenetv2_model, mbv2_compile_options, mbv2_input_data, _compare_full_model_pair


@pytest.fixture
def torq_compiler(llvmcpu_compiler):
    return llvmcpu_compiler


@pytest.fixture
def mbv2_model(request, cache):
    return VersionedUncachedData(data=download_mobilenetv2_model(cache), version="mbv2_model")


@pytest.fixture(autouse=True)
def sl2610_only(chip_config):
    # SR200 runs Zephyr on a Cortex-M85, which the emulator and the FPGA don't support yet: their
    # SR200 tests run Linux on the Cortex-A55 of an Astra SL board instead.
    if chip_config.data["target"] != "SL2610":
        pytest.skip("heterogeneous models are only tested on SL2610 until Zephyr runs in the emulator")


@pytest.fixture
def runner_llvmcpu_options(runtime_hw_type, host_target):
    """
    The LLVM-CPU target of the CPU that runs torq-run-module, for the `local` device: this host for
    host_sim and host_aws_fpga, otherwise the Cortex-A55 of the SL2610 board or its emulator.
    """
    if runtime_hw_type.data in ('host_sim', 'host_aws_fpga'):
        options = [f"--iree-llvmcpu-target-cpu={host_target.data['cpu_option']}"]
        return VersionedUncachedData(options, "runner_llvmcpu_options" + _hash_data([options, host_target.version]))

    options = [
        "--iree-llvmcpu-target-triple=aarch64-unknown-linux-gnu",
        "--iree-llvmcpu-target-cpu=cortex-a55",
    ]
    return VersionedUncachedData(options, "runner_llvmcpu_options" + _hash_data(options))


def generate_cases():

    cases = []

    heterogeneous_case = {
        "torq_compiler_options": ["--iree-hal-target-device=torq=torq", "--iree-hal-target-device=local=local", 
                                "--iree-hal-local-target-device-backends=llvm-cpu",
                                "--iree-flow-disable-deduplication", "--mlir-disable-threading"],
        "torq_runtime_options": ["--device=local-task"],
        # the `local` device runs on the CPU of torq-run-module
        "extra_torq_compile_option": "runner_llvmcpu_options"
    }
    
    # add all the options that are required for the torq backend to work
    heterogeneous_case["torq_compiler_options"].extend(["--iree-opt-const-expr-hoisting=false", 
                                                        "--iree-flow-enable-pad-handling",
                                                        "--iree-flow-inline-constants-max-byte-length=100000000",
                                                        "--iree-dispatch-creation-enable-elementwise-fusion=false", 
                                                        "--iree-preprocessing-enable-elementwise-fusion=false"])

    test_files = [x for x in list_mlir_files("tosa_ops_host_css") if "softmax-1x1000xi8.mlir" == x.name]

    for case_data in test_files:
        case_config = heterogeneous_case.copy()

        case_config["mlir_model_file"] = "static_mlir_model_file"
        case_config["static_mlir_model_file"] = str(case_data)
        case_config["input_data"] = "tweaked_random_input_data"
        case_config["comparison_config"] = "comparison_config_from_mlir"
        case_config["affinities"] = [{'index': 13, 'affinity': 'local'}]
        case_config["reference"] = "llvmcpu_reference_results"

        cases.append(Case(case_data.name, case_config))

    mbv2_config = heterogeneous_case.copy()
    mbv2_config["tflite_model_file"] = "mbv2_model"
    mbv2_config["mlir_model_file"] = "tflite_mlir_model_file"
    mbv2_config["input_data"] = "mbv2_input_data"
    mbv2_config["torq_compiler_timeout"] = 1200
    mbv2_config["torq_runtime_timeout"] = 10 * 60
    mbv2_config["affinities"] = [{'index': 286, 'affinity': 'local'}, {'index': 287, 'affinity': 'torq'}]
    mbv2_config["reference"] = "tflite_reference_results"
    mbv2_config["comparison_func"] = "mbv2_comparison"

    cases.append(Case("mbv2_full_model", mbv2_config))

    return cases


@pytest.fixture(params=generate_cases())
def case_config(request):
    return request.param.data


def test_heterogeneous_compile(torq_compiled_model):
    pass


def test_heterogeneous_run(torq_results):
    pass


@pytest.mark.astra_machina_sl_ci
@pytest.mark.ci
def test_heterogeneous_compare(request, torq_results, case_config):

    reference = request.getfixturevalue(case_config["reference"])    
    
    if case_config.get("comparison_func") == "mbv2_comparison":
        _compare_full_model_pair(torq_results, reference, "torq", "tflite")
    else:
        compare_test_results(request, torq_results, reference, case_config)
