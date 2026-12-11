from pathlib import Path

import pytest

from torq.testing.comparison import compare_test_results

# A result written into a region of a binding at a runtime offset goes through a staging buffer
# and is copied back to the binding by a host copy after the dispatch. Where that copy has to
# write depends on the runtime: a binding attached on the board is written in place, a binding
# the hardware copies into XRAM is written in XRAM. No job but the host_sim one runs the C model
# in the host runtime, which copies its bindings.

CASE = Path(__file__).parent.parent / "testdata" / "linalg_ops" / "insert-slice-dyn-offset-bf16.mlir"


@pytest.fixture
def case_config():
    return {
        "mlir_model_file": "static_mlir_model_file",
        "static_mlir_model_file": CASE,
        "input_data": "tweaked_random_input_data",
        "comparison_config": "comparison_config_from_mlir",
        "torq_compiler_options": ["--torq-disable-host", "--torq-disable-css"],
        # the last argument is the offset of the region: 512 is the last valid one, where the
        # region ends at the end of the tensor
        "tweaked_input_data_range_by_input": {-1: (512, 513)},
    }


@pytest.mark.ci
@pytest.mark.host_sim_smoke
def test_region_written_at_runtime_offset(request, torq_results, llvmcpu_reference_results, case_config):
    compare_test_results(request, torq_results, llvmcpu_reference_results, case_config)
