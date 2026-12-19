import math
import re
import subprocess

import pytest

from ..ops.torch_ops_models import torch_ops_mlir

# The compile-time cycle estimate of a CDMA copy (LRAM to the CSS's ITCM/DTCM) must use the size
# of the copy in bytes, not its element count: an i32 argument table of 2 elements is 8 bytes.


@pytest.mark.ci
def test_cdma_copies_annotated_in_bytes(torq_compiler, tmp_path, torch_ops_mlir):
    proc = subprocess.run(
        [
            str(torq_compiler.file_path),
            str(torch_ops_mlir("conv1x1_f32_16to1_reshape_4x80.mlir", group="torch_ops_host_css")),
            "-o",
            str(tmp_path / "model.vmfb"),
            "--torq-hw=SL2610",
            "--torq-disable-host",
            "--torq-target-host-triple=native",
            "--mlir-print-ir-before=torq-compile-slice-invocations",
            "--mlir-disable-threading",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]

    # every copy from LRAM to the CSS: (annotated bytes, elements, element bits)
    copies = [
        (int(got), math.prod(int(d) for d in shape.split("x")), int(bits))
        for got, shape, bits in re.findall(
            r'memref\.copy .*"torq-async-bytes" = (\d+) : i64.*: memref<([0-9x]+)x(?:i|f|bf)(\d+), '
            r'.*mem_space = lram.* to memref<.*mem_space = (?:dtcm|itcm)',
            proc.stderr,
        )
    ]
    # at least one copy wider than a byte per element, or the test checks nothing
    assert any(bits > 8 for _, _, bits in copies), copies
    assert all(got == elements * bits // 8 for got, elements, bits in copies), copies
