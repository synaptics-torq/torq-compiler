import re
import subprocess
from pathlib import Path

import pytest


def run_iree_opt(torq_compiler, tmp_path, name, ir, pipeline, expect_ok=True):
    iree_opt = Path(torq_compiler.file_path).parent / "iree-opt"
    model = tmp_path / f"{name}.mlir"
    model.write_text(ir)
    cmd = [str(iree_opt), str(model)]
    if pipeline:
        cmd.append(f"--pass-pipeline={pipeline}")
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if expect_ok:
        assert proc.returncode == 0, f"iree-opt failed:\n{proc.stderr}"
    else:
        assert proc.returncode != 0, f"expected iree-opt failure, got:\n{proc.stdout}"
    return proc


@pytest.mark.ci
def test_lower_cdma_copy_strided_and_contiguous(torq_compiler, tmp_path):
    """A strided 2D copy must loop over the outer dim; a contiguous copy emits one call."""
    ir = """
func.func @strided(%src: memref<4x8xi16, strided<[16, 1], offset: ?>>, %dst: memref<4x8xi16>) {
  torq_hl.cdma_copy src(%src : memref<4x8xi16, strided<[16, 1], offset: ?>>) dest(%dst : memref<4x8xi16>)
  return
}
func.func @contiguous(%src: memref<4x8xi16>, %dst: memref<4x8xi16>) {
  torq_hl.cdma_copy src(%src : memref<4x8xi16>) dest(%dst : memref<4x8xi16>)
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "lower-cdma-copy",
        ir,
        "builtin.module(torq-lower-cdma-copy-to-call,canonicalize)",
    )
    assert "torq_hl.cdma_copy" not in proc.stdout, proc.stdout
    assert "llvm.func @cdmaCopy(i32, i32, i32)" in proc.stdout, proc.stdout
    strided_fn, contiguous_fn = proc.stdout.split("func.func @contiguous")
    assert "scf.for" in strided_fn and "%c4" in strided_fn, strided_fn
    assert "%c16_i32" in strided_fn, strided_fn
    assert "llvm.call @cdmaCopy" in strided_fn, strided_fn
    assert "scf.for" not in contiguous_fn, contiguous_fn
    assert "%c64_i32" in contiguous_fn, contiguous_fn
    # Trace the actual operands of llvm.call @cdmaCopy(dst, src, size) back to %arg1 and %arg0.
    call_match = re.search(
        r"llvm\.call @cdmaCopy\((%\w+),\s*(%\w+),\s*(%\w+)\)", contiguous_fn
    )
    assert call_match, contiguous_fn
    dst_i32, src_i32, size_i32 = call_match.groups()
    assert size_i32 == "%c64_i32", contiguous_fn
    dst_cast = re.search(rf"{re.escape(dst_i32)} = arith\.index_cast (%\w+)", contiguous_fn)
    src_cast = re.search(rf"{re.escape(src_i32)} = arith\.index_cast (%\w+)", contiguous_fn)
    assert dst_cast and src_cast, contiguous_fn
    assert (
        f"{dst_cast.group(1)} = memref.extract_aligned_pointer_as_index %arg1" in contiguous_fn
    ), contiguous_fn
    assert (
        f"{src_cast.group(1)} = memref.extract_aligned_pointer_as_index %arg0" in contiguous_fn
    ), contiguous_fn


@pytest.mark.ci
def test_cdma_copy_verifier(torq_compiler, tmp_path):
    """CdmaCopyOp verifier must reject mismatched types, incompatible shapes, index, and sub-byte types."""
    bad_elem = """
func.func @bad(%src: memref<4xi8>, %dst: memref<4xi16>) {
  torq_hl.cdma_copy src(%src : memref<4xi8>) dest(%dst : memref<4xi16>)
  return
}
"""
    proc = run_iree_opt(torq_compiler, tmp_path, "bad-elem", bad_elem, None, expect_ok=False)
    assert "element types must match" in proc.stderr, proc.stderr

    bad_shape = """
func.func @bad(%src: memref<4xi8>, %dst: memref<8xi8>) {
  torq_hl.cdma_copy src(%src : memref<4xi8>) dest(%dst : memref<8xi8>)
  return
}
"""
    proc = run_iree_opt(torq_compiler, tmp_path, "bad-shape", bad_shape, None, expect_ok=False)
    assert "shapes must be compatible" in proc.stderr, proc.stderr

    bad_i1 = """
func.func @bad(%src: memref<4xi1>, %dst: memref<4xi1>) {
  torq_hl.cdma_copy src(%src : memref<4xi1>) dest(%dst : memref<4xi1>)
  return
}
"""
    proc = run_iree_opt(torq_compiler, tmp_path, "bad-i1", bad_i1, None, expect_ok=False)
    assert "byte-sized" in proc.stderr, proc.stderr

    bad_i4 = """
func.func @bad(%src: memref<4xi4>, %dst: memref<4xi4>) {
  torq_hl.cdma_copy src(%src : memref<4xi4>) dest(%dst : memref<4xi4>)
  return
}
"""
    proc = run_iree_opt(torq_compiler, tmp_path, "bad-i4", bad_i4, None, expect_ok=False)
    assert "byte-sized" in proc.stderr, proc.stderr

    bad_index = """
func.func @bad(%src: memref<4xindex>, %dst: memref<4xindex>) {
  torq_hl.cdma_copy src(%src : memref<4xindex>) dest(%dst : memref<4xindex>)
  return
}
"""
    proc = run_iree_opt(torq_compiler, tmp_path, "bad-index", bad_index, None, expect_ok=False)
    assert "integer or float" in proc.stderr, proc.stderr


@pytest.mark.ci
def test_lower_cdma_copy_nested_module_and_nounwind(torq_compiler, tmp_path):
    """LowerCdmaCopyToCallPass must declare cdmaCopy in the enclosing module with nounwind."""
    ir = """
module {
  module @inner {
    func.func @copy(%src: memref<4xi8>, %dst: memref<4xi8>) {
      torq_hl.cdma_copy src(%src : memref<4xi8>) dest(%dst : memref<4xi8>)
      return
    }
  }
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "lower-cdma-nested",
        ir,
        "builtin.module(torq-lower-cdma-copy-to-call)",
    )
    assert "llvm.func @cdmaCopy(i32, i32, i32)" in proc.stdout, proc.stdout
    assert "nounwind" in proc.stdout, proc.stdout
    assert "llvm.call @cdmaCopy" in proc.stdout, proc.stdout


@pytest.mark.ci
def test_compile_nss_invocations_rejects_css_cdma_overlap(torq_compiler, tmp_path):
    """CompileNSSInvocationsPass must reject an NSS CDMA transfer overlapping an active CSS program."""
    ir = """
#lram = #torq_hl<enc mem_space = lram>
#itcm = #torq_hl<enc mem_space = itcm>
#dtcm = #torq_hl<enc mem_space = dtcm>
func.func @main(%css_inv: !torq_hl.invocation<css>) {
  %prog = memref.alloc() : memref<16xi8, #itcm>
  %args = memref.alloc() : memref<4xi32, #dtcm>
  %src = memref.alloc() : memref<16xi8, #lram>
  %dst = memref.alloc() : memref<16xi8, #dtcm>
  %nss_prog = torq_hl.program "nss_prog" {block_sizes = array<i32: 640>} : !torq_hl.program<nss> {
  ^bb0(%a0: !torq_hl.invocation<css>, %a1: memref<16xi8, #itcm>, %a2: memref<4xi32, #dtcm>, %a3: memref<16xi8, #lram>, %a4: memref<16xi8, #dtcm>):
    torq_hw.nss_task {"torq-task-id" = 0 : i64}() {
      torq_hw.css_start %a0 : !torq_hl.invocation<css> program %a1 (%a2 = %a3) {arg_addresses_address = 0 : i32, program_address = 0 : i32} : memref<16xi8, #itcm>, memref<4xi32, #dtcm>, memref<16xi8, #lram>
    }
    torq_hw.nss_task {"torq-task-id" = 1 : i64}() {
      torq_hw.cdma_start from %a3 : memref<16xi8, #lram> to %a4 : memref<16xi8, #dtcm> {dest_address = 0 : i32, src_address = 0 : i32}
      torq_hw.cdma_wait
    }
    torq_hl.return
  }
  %inv = torq_hl.create_invocation "nss_prog" program(%nss_prog : !torq_hl.program<nss>) {executor_code_address = 0 : i64, xram_code_address = 0 : i64} : !torq_hl.invocation<nss>
  torq_hl.start_program %inv : !torq_hl.invocation<nss> args(%css_inv, %prog, %args, %src, %dst : !torq_hl.invocation<css>, memref<16xi8, #itcm>, memref<4xi32, #dtcm>, memref<16xi8, #lram>, memref<16xi8, #dtcm>)
  torq_hl.wait_program %inv : !torq_hl.invocation<nss>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "nss-css-cdma-overlap",
        ir,
        "builtin.module(func.func(torq-compile-nss-invocations))",
        expect_ok=False,
    )
    assert "NSS CDMA transfer cannot overlap an active CSS program" in proc.stderr, proc.stderr
