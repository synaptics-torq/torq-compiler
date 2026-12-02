import json
import re
import subprocess
from pathlib import Path

import pytest

from ..ops.torch_ops_models import torch_ops_mlir


def _latest_phase_with(phases_dir, needle):
    """Return the text of the highest-numbered compilation-phase dump that
    contains `needle`, or None. Phase files are named like
    `<model>.<n>.<phase>.mlir`; picking the latest avoids counting the same op
    across several phase dumps."""
    matches = []
    for p in phases_dir.glob("*.mlir"):
        text = p.read_text()
        if needle not in text:
            continue
        m = re.search(r"\.(\d+)\.", p.name)
        matches.append((int(m.group(1)) if m else -1, text))
    if not matches:
        return None
    return max(matches, key=lambda t: t[0])[1]


@pytest.mark.ci
def test_css_program_code_is_shared_across_invocations(request, torq_compiler, tmp_path, torch_ops_mlir):
    """A CSS program invoked multiple times must share a single torq_hl.program_code
    op, so its binary is placed in XRAM exactly once instead of once per invocation
    (synaptics-torq/torq-compiler-dev#1615).

    NSS covers every op of the depthwise-conv1d model, so the activation is pinned to
    CSS with an executor map to get a CSS program at all. A CSS program gets its data
    in LRAM and tiles it for its stack itself, so one invocation is sufficient for data
    that fits in LRAM. The model is widened from 32 to 4096 columns so that the input
    and the output of the activation (1 MB) do not fit in LRAM: tile-and-fuse then
    invokes the CSS program once per LRAM tile, and those CSS create_invocation ops
    must all reference the same program_code value and the same XRAM address. A
    partial tile at the end has a different shape, thus a program of its own. (Linalg
    slicing does not split ops that run on CSS.)
    """
    source = torch_ops_mlir("depthwise-conv1d-bf16-c64-w32.mlir")
    model = tmp_path / "depthwise-conv1d-bf16-c64-w4096.mlir"
    model.write_text(source.read_text().replace("[1,64,32]", "[1,64,4096]"))
    phases = tmp_path / "phases"

    # Executor-map keys are the op's `line:column` in the model file, so derive the
    # onnx.Clip's location from the text instead of hardcoding it.
    model_lines = model.read_text().splitlines()
    (clip_line,) = [i for i, ln in enumerate(model_lines, start=1) if '"onnx.Clip"' in ln]
    clip_col = model_lines[clip_line - 1].index("torch.operator") + 1
    executor_map = tmp_path / "executor_map.json"
    executor_map.write_text(
        json.dumps({"op_assignments": {f"{clip_line}:{clip_col}": {"executor": "css"}}})
    )

    cmd = [
        str(torq_compiler.file_path),
        str(model),
        "-o",
        str(tmp_path / "model.vmfb"),
        "--torq-hw=SL2610",
        f"--torq-executor-map={executor_map}",
        "--torq-target-host-triple=native",
        f"--dump-compilation-phases-to={phases}",
    ]
    print("Compiling with:", " ".join(cmd))
    subprocess.check_call(cmd)

    ir = _latest_phase_with(phases, "torq_hl.program_code")
    assert ir, "no compilation phase contained a torq_hl.program_code op"

    program_code_lines = [ln for ln in ir.splitlines() if "torq_hl.program_code" in ln]
    css_invocations = re.findall(r'create_invocation "(css[^"]*)"', ir)
    css_programs = set(css_invocations)

    # Exactly one program_code per CSS program but more CSS invocations than
    # programs -> the code section is shared, not duplicated.
    assert len(program_code_lines) == len(css_programs), (
        f"expected one program_code for each of the {len(css_programs)} CSS programs, "
        f"got {len(program_code_lines)}"
    )
    assert len(css_invocations) > len(program_code_lines), (
        f"CSS code is not shared: {len(css_invocations)} invocations but "
        f"{len(program_code_lines)} program_code op(s)"
    )

    # Each shared code section is placed in XRAM exactly once: every
    # program_code carries one xram_address.
    xram_assigned = [ln for ln in program_code_lines if "xram_address" in ln]
    assert len(xram_assigned) == len(program_code_lines), (
        f"expected an xram_address on each of the {len(program_code_lines)} program_code "
        f"ops, got {len(xram_assigned)}"
    )

    # A successful compile additionally proves each CSS create_invocation carries
    # only the per-invocation args section: serializeCssInvocation rejects any CSS
    # invocation that still has a code section (it expects exactly one section).


@pytest.mark.ci
def test_program_code_rejects_non_css_program(torq_compiler, tmp_path):
    """torq_hl.program_code only models CSS programs' position-independent code.
    NSS/Slice bitstreams bake in addresses and are not shareable this way, so the
    op verifier must reject a program_code on a non-CSS program
    (synaptics-torq/torq-compiler-dev#1615)."""
    iree_opt = Path(torq_compiler.file_path).parent / "iree-opt"
    assert iree_opt.exists(), f"iree-opt not found next to torq-compile: {iree_opt}"

    mlir = tmp_path / "nss_program_code.mlir"
    mlir.write_text(
        "func.func @f(%p: !torq_hl.program<nss>) -> memref<4xi8> {\n"
        "  %c = torq_hl.program_code %p : !torq_hl.program<nss> -> memref<4xi8>\n"
        "  return %c : memref<4xi8>\n"
        "}\n"
    )

    result = subprocess.run(
        [str(iree_opt), str(mlir)], capture_output=True, text=True
    )
    assert result.returncode != 0, "verifier accepted program_code on a non-CSS program"
    assert "only CSS programs" in result.stderr, result.stderr
