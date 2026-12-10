import pytest

from torq.testing.comparison import compare_test_results
from torq.testing.cases import Case, get_test_cases_from_files
from torq.testing.iree import list_mlir_files


# Cases that genuinely need the host/CSS fallback (e.g. an unsupported
# linalg.generic in the function body) live under linalg_ops_host_css/ and are
# exempted from the NSS-only forcing applied to every other linalg_ops case.
HOST_CSS_DIR = "linalg_ops_host_css"


@pytest.fixture(params=get_test_cases_from_files(
    list_mlir_files("linalg_ops") + list_mlir_files(HOST_CSS_DIR)
) + [Case("sub-f32-column-8x4-css.mlir", next(
    p for p in list_mlir_files(HOST_CSS_DIR) if p.name == "sub-f32-column-8x4.mlir"
))])
def case_config(request, runtime_hw_type):

    no_negative_input = [
        'sqrt',
        'pow-half',
        'pow-neg-half',
    ]

    extra_args = {}
    if any(s in request.param.name for s in no_negative_input):
        extra_args["tweaked_input_data_range"]  = (0, 100)

    if any(s in request.param.name for s in ["dot-in-int16", "matvec-in-int16"]):
        # Full-range int16 products overflow the 33-bit ACT input over the
        # 3669-long reduction; keep K * max^2 below 2^31.
        extra_args["tweaked_input_data_range"]  = (-512, 512)

    # The last argument is the offset of a region; [0, 32) keeps it inside the tensor in each case.
    if "dyn-offset" in request.param.name:
        extra_args["tweaked_input_data_range_by_input"] = {-1: (0, 32)}

    # Skip DMA throughput test cases - they require --torq-fake-reduce and are
    # meant to be run only via test_dma_throughput.py.
    if "reducesum-dma-throughput-test" in request.param.name:
        pytest.skip("DMA throughput test file; run via test_dma_throughput.py")

    # Tests that mix linalg and tosa dialects (e.g. tosa.apply_scale inside a
    # linalg.generic) need an explicit input type; auto-detection rejects the
    # mixture.
    need_input_type_tc = ["conv1d-matmul-fc-i8-bias-requant.mlir", "fc-i8-no-rowblock.mlir",
                          "rescale-per-channel-sliced-i32-i8.mlir",
                          "rescale-per-channel-sliced-transpose-i32-i8.mlir",
                          "rescale-per-channel-sliced-shift-only-i32-i8.mlir",
                          "rescale-per-channel-double-round-i32-i8.mlir"]
    # Tensor-only files: auto-detection finds no input type, the reshape stays in place and runs
    # as empty dispatches, which time out on aws_fpga (synaptics-torq/torq-compiler-dev#3157).
    # Same options on every runtime, so the jobs on hardware run the C model job's compile.
    need_input_type_tc += ["reshape-collapse-expand.mlir"]

    extra_args["torq_compiler_options"] = []
    # Two adds in a row: keep them as two dispatches so the runtime sees a command
    # buffer with more than one (fusion would merge them into one). Three operations
    # per NSS block give each add an even block count, so the first dispatch's free
    # LRAM slot matches the second dispatch's entry slot and chaining can occur.
    if "add-two-steps" in request.param.data.name:
        extra_args["torq_compiler_options"].extend([
            "--torq-disable-dispatch-fusion", "--torq-nss-block-size=3",
        ])
        # On the board the two dispatches must actually chain: the flag makes
        # the submission fail when no boundary does, so a silent fallback to
        # separate dispatches cannot pass the numerical comparison.
        if runtime_hw_type.data == "astra_machina":
            extra_args["torq_runtime_options"] = ["--torq_chain_require"]
    if "exp.mlir" in request.param.name:
        extra_args["torq_compiler_options"].append("--torq-enable-general-exp")
    if "reciprocal-inf" in request.param.name:
        extra_args["torq_compiler_options"].append("--torq-enable-reciprocal-inf")
    if any(s in request.param.data.name for s in need_input_type_tc):
        extra_args["torq_compiler_options"].append("--iree-input-type=linalg-torq")
    # Run the same strided input through CSS as well as the host.
    if request.param.name == "sub-f32-column-8x4-css.mlir":
        extra_args["torq_compiler_options"].extend([
            "--torq-disable-host", "--torq-disable-slices",
        ])
    # Force every linalg_ops case onto the NSS/slice path so we fail loudly if a
    # future change silently routes it to the host/CSS fallback. Cases that
    # legitimately require host/CSS live under linalg_ops_host_css/ and are
    # exempted.
    if request.param.data.parent.name != HOST_CSS_DIR:
        extra_args["torq_compiler_options"].extend([
            "--torq-disable-host", "--torq-disable-css",
        ])

    return {
        "mlir_model_file": "static_mlir_model_file",
        "static_mlir_model_file": request.param.data,
        "input_data": "tweaked_random_input_data",
        "comparison_config": "comparison_config_from_mlir",
        **extra_args
    }

def _is_bf16_matmul_case(case_config):
    mlir_file = case_config.get("static_mlir_model_file")
    return mlir_file is not None and "matmul" in mlir_file.name.lower() and "bf16" in mlir_file.name.lower()


def _is_sweepconv_bf16_case(case_config):
    # Decomposed convs that output bf16: the NPU accumulates the conv
    # in fp32 while the llvm-cpu reference accumulates in bf16
    # (order-dependent, and wrong for cancelling taps), so compare
    # against a fp32-accumulating numpy reference instead.
    mlir_file = case_config.get("static_mlir_model_file")
    return mlir_file is not None and "sweepconv-bf16" in mlir_file.name.lower()


@pytest.fixture
def reference_results(request, case_config):
    if _is_bf16_matmul_case(case_config):
        return request.getfixturevalue("numpy_matmul_reference_results")
    if _is_sweepconv_bf16_case(case_config):
        return request.getfixturevalue("numpy_conv_reference_results")
    return request.getfixturevalue("llvmcpu_reference_results")

@pytest.mark.ci
@pytest.mark.fpga_ci
def test_mlir_files(request, torq_results, reference_results, case_config):
    compare_test_results(request, torq_results, reference_results, case_config)
