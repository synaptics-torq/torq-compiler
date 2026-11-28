import subprocess
from pathlib import Path

import pytest

from torq.testing.comparison import compare_test_results

# End-to-end checks of the relocation runtime path (vmfb runtime version 3).
#
# test_relocation: the models are compiled with relocation records and run
# with every XRAM address uniformly translated by one page (--torq_rebase), so
# any consumer reading a baked compiler-assigned address instead of the
# patched one fails loudly. Between them the models cover every relocation
# target kind: sections (constant weights), bindings (runtime input/output
# tensors), scratch allocs, and LRAM descriptors. Numerical agreement with the
# llvmcpu reference is the assertion; a patching or placement bug shows up as
# corrupted outputs.
#
# test_rebase_rejected_without_relocations: a version 2 vmfb carries baked
# addresses and cannot be translated, so the runtime must reject --torq_rebase
# loudly instead of running a silently misplaced image.

TESTDATA = Path(__file__).parent.parent / "testdata"

CASES = [
    TESTDATA / "tosa_ops" / "dw_4x4_stride2_pad21_11x11x8.mlir",
    TESTDATA / "linalg_ops" / "matmul-in-int8-out-int16.mlir",
]


@pytest.fixture(params=CASES, ids=lambda p: p.name)
def case_config(request):
    return {
        "mlir_model_file": "static_mlir_model_file",
        "static_mlir_model_file": request.param,
        "input_data": "tweaked_random_input_data",
        "comparison_config": "comparison_config_from_mlir",
        # keep the cases on the NSS/slice path so a silent host/CSS fallback
        # cannot mask a relocation problem
        "torq_compiler_options": [
            "--torq-emit-relocations",
            "--torq-disable-host",
            "--torq-disable-css",
        ],
        "torq_runtime_options": ["--torq_rebase=4096"],
    }


@pytest.mark.ci
def test_relocation(request, torq_results, llvmcpu_reference_results, case_config):
    compare_test_results(request, torq_results, llvmcpu_reference_results, case_config)


@pytest.mark.ci
def test_rebase_rejected_without_relocations(torq_compiler, torq_runtime, runtime_hw_type, chip_config, tmp_path):
    # runtime_hw_type is unused, but requesting it makes the plugin run the test for each chip.
    vmfb = tmp_path / "model.vmfb"
    proc = subprocess.run(
        [
            str(torq_compiler.file_path),
            str(CASES[0]),
            "-o",
            str(vmfb),
            f"--torq-hw={chip_config.data['target']}",
            "--torq-target-host-triple=native",
            # explicit off: the CI branch flips the default to on, and the
            # test needs a version 2 (baked-address) vmfb either way
            "--torq-emit-relocations=0",
            "--mlir-disable-threading",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr[-4000:]}"

    proc = subprocess.run(
        [
            str(torq_runtime.file_path),
            f"--module={vmfb}",
            "--device=torq",
            "--torq_hw_type=sim",
            "--torq_rebase=4096",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode != 0, "v2 vmfb unexpectedly accepted --torq_rebase"
    assert "relocation-enabled" in proc.stderr
