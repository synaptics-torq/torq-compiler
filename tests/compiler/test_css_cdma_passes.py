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
def test_sink_store_peeled_loop(torq_compiler, tmp_path):
    """Both the main loop and the peeled loop must sink their stores into their bodies."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c10 = arith.constant 10 : index
  %c4 = arith.constant 4 : index
  %c2 = arith.constant 2 : index
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<10x4xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [10, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x4xi16>> -> tensor<10x4xi16>
  %empty = tensor.empty() : tensor<10x4xi16>
  %main = scf.for %iv = %c0 to %c8 step %c4 iter_args(%acc = %empty) -> (tensor<10x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [4, 4] [1, 1] : tensor<10x4xi16> to tensor<4x4xi16>
    %ins = tensor.insert_slice %s into %acc[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<10x4xi16>
    scf.yield %ins : tensor<10x4xi16>
  }
  %rem = scf.for %iv = %c8 to %c10 step %c2 iter_args(%acc = %main) -> (tensor<10x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [2, 4] [1, 1] : tensor<10x4xi16> to tensor<2x4xi16>
    %ins = tensor.insert_slice %s into %acc[%iv, 0] [2, 4] [1, 1] : tensor<2x4xi16> into tensor<10x4xi16>
    scf.yield %ins : tensor<10x4xi16>
  }
  iree_tensor_ext.dispatch.tensor.store %rem, %out_b, offsets = [0, 0], sizes = [10, 4], strides = [1, 1] : tensor<10x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<10x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-peeled",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores,canonicalize))",
    )
    assert "iter_args" not in proc.stdout, proc.stdout
    assert "sizes = [4, 4]" in proc.stdout, proc.stdout
    assert "sizes = [2, 4]" in proc.stdout, proc.stdout
    assert "sizes = [10, 4]" not in proc.stdout, proc.stdout


@pytest.mark.ci
def test_sink_store_nested_loops(torq_compiler, tmp_path):
    """The stores of an outer and an inner tile loop must both sink: only one tile is stored."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c8 = arith.constant 8 : index
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<4x8x4xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0, 0], sizes = [4, 8, 4], strides = [1, 1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8x4xi16>> -> tensor<4x8x4xi16>
  %empty = tensor.empty() : tensor<4x8x4xi16>
  %outer = scf.for %i = %c0 to %c4 step %c1 iter_args(%acc0 = %empty) -> (tensor<4x8x4xi16>) {
    %inner = scf.for %j = %c0 to %c8 step %c4 iter_args(%acc1 = %acc0) -> (tensor<4x8x4xi16>) {
      %s = tensor.extract_slice %in[%i, %j, 0] [1, 4, 4] [1, 1, 1] : tensor<4x8x4xi16> to tensor<1x4x4xi16>
      %ins = tensor.insert_slice %s into %acc1[%i, %j, 0] [1, 4, 4] [1, 1, 1] : tensor<1x4x4xi16> into tensor<4x8x4xi16>
      scf.yield %ins : tensor<4x8x4xi16>
    }
    scf.yield %inner : tensor<4x8x4xi16>
  }
  iree_tensor_ext.dispatch.tensor.store %outer, %out_b, offsets = [0, 0, 0], sizes = [4, 8, 4], strides = [1, 1, 1] : tensor<4x8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<4x8x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-nested",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores,canonicalize))",
    )
    assert "iter_args" not in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.store") == 1, proc.stdout
    assert "sizes = [1, 4, 4]" in proc.stdout, proc.stdout
    assert "sizes = [4, 8, 4]" not in proc.stdout, proc.stdout


@pytest.mark.ci
def test_sink_store_two_users_stays_unsunk(torq_compiler, tmp_path):
    """A loop result with two store users must not sink and corrupt either output."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %out0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %out1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>> -> tensor<8x4xi16>
  %empty = tensor.empty() : tensor<8x4xi16>
  %res = scf.for %iv = %c0 to %c8 step %c4 iter_args(%acc = %empty) -> (tensor<8x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [4, 4] [1, 1] : tensor<8x4xi16> to tensor<4x4xi16>
    %ins = tensor.insert_slice %s into %acc[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<8x4xi16>
    scf.yield %ins : tensor<8x4xi16>
  }
  iree_tensor_ext.dispatch.tensor.store %res, %out0, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  iree_tensor_ext.dispatch.tensor.store %res, %out1, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-two-users",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores))",
    )
    assert "iter_args" in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.store") == 2, proc.stdout
    assert proc.stdout.count("sizes = [8, 4]") == 2, proc.stdout


@pytest.mark.ci
def test_sink_store_multi_result_peeled_loop(torq_compiler, tmp_path):
    """A peeled loop with two results must sink both stores into both loops."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c10 = arith.constant 10 : index
  %c4 = arith.constant 4 : index
  %c2 = arith.constant 2 : index
  %out0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<10x4xi16>>
  %out1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<10x4xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [10, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x4xi16>> -> tensor<10x4xi16>
  %e0 = tensor.empty() : tensor<10x4xi16>
  %e1 = tensor.empty() : tensor<10x4xi16>
  %m:2 = scf.for %iv = %c0 to %c8 step %c4 iter_args(%a0 = %e0, %a1 = %e1) -> (tensor<10x4xi16>, tensor<10x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [4, 4] [1, 1] : tensor<10x4xi16> to tensor<4x4xi16>
    %i0 = tensor.insert_slice %s into %a0[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<10x4xi16>
    %i1 = tensor.insert_slice %s into %a1[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<10x4xi16>
    scf.yield %i0, %i1 : tensor<10x4xi16>, tensor<10x4xi16>
  }
  %r:2 = scf.for %iv = %c8 to %c10 step %c2 iter_args(%a0 = %m#0, %a1 = %m#1) -> (tensor<10x4xi16>, tensor<10x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [2, 4] [1, 1] : tensor<10x4xi16> to tensor<2x4xi16>
    %i0 = tensor.insert_slice %s into %a0[%iv, 0] [2, 4] [1, 1] : tensor<2x4xi16> into tensor<10x4xi16>
    %i1 = tensor.insert_slice %s into %a1[%iv, 0] [2, 4] [1, 1] : tensor<2x4xi16> into tensor<10x4xi16>
    scf.yield %i0, %i1 : tensor<10x4xi16>, tensor<10x4xi16>
  }
  iree_tensor_ext.dispatch.tensor.store %r#0, %out0, offsets = [0, 0], sizes = [10, 4], strides = [1, 1] : tensor<10x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<10x4xi16>>
  iree_tensor_ext.dispatch.tensor.store %r#1, %out1, offsets = [0, 0], sizes = [10, 4], strides = [1, 1] : tensor<10x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<10x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-multi-result",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores,canonicalize))",
    )
    assert "iter_args" not in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.store") == 4, proc.stdout
    assert "sizes = [10, 4]" not in proc.stdout, proc.stdout


@pytest.mark.ci
def test_sink_load_does_not_sink_stored_binding(torq_compiler, tmp_path):
    """A load of a binding that a store writes must not sink into a loop from outside."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %loaded = iree_tensor_ext.dispatch.tensor.load %b0, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>> -> tensor<8x4xi16>
  scf.for %iv = %c0 to %c8 step %c4 {
    %s = tensor.extract_slice %loaded[%iv, 0] [4, 4] [1, 1] : tensor<8x4xi16> to tensor<4x4xi16>
    iree_tensor_ext.dispatch.tensor.store %s, %b0, offsets = [%iv, 0], sizes = [4, 4], strides = [1, 1] : tensor<4x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  }
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-load-aliased",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores))",
    )
    assert "tensor.extract_slice" in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.load") == 1, proc.stdout


@pytest.mark.ci
def test_sink_store_rank_reducing_insert_stays_unsunk(torq_compiler, tmp_path):
    """A loop yielding a rank-reducing insert_slice must not sink a whole-tensor store into the loop."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<4x8xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x8xi16>> -> tensor<4x8xi16>
  %empty = tensor.empty() : tensor<4x8xi16>
  %res = scf.for %iv = %c0 to %c4 step %c1 iter_args(%acc = %empty) -> (tensor<4x8xi16>) {
    %row = tensor.extract_slice %in[%iv, 0] [1, 8] [1, 1] : tensor<4x8xi16> to tensor<8xi16>
    %ins = tensor.insert_slice %row into %acc[%iv, 0] [1, 8] [1, 1] : tensor<8xi16> into tensor<4x8xi16>
    scf.yield %ins : tensor<4x8xi16>
  }
  iree_tensor_ext.dispatch.tensor.store %res, %out_b, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : tensor<4x8xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<4x8xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-rank-reducing",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores))",
    )
    assert "iter_args" in proc.stdout, proc.stdout
    assert "tensor.insert_slice" in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.store") == 1, proc.stdout


@pytest.mark.ci
def test_sink_store_blocked_by_intervening_load(torq_compiler, tmp_path):
    """A load of the target binding between a loop and its store must block sinking."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %out0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %out1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>> -> tensor<8x4xi16>
  %empty = tensor.empty() : tensor<8x4xi16>
  %res = scf.for %iv = %c0 to %c8 step %c4 iter_args(%acc = %empty) -> (tensor<8x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [4, 4] [1, 1] : tensor<8x4xi16> to tensor<4x4xi16>
    %ins = tensor.insert_slice %s into %acc[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<8x4xi16>
    scf.yield %ins : tensor<8x4xi16>
  }
  %old = iree_tensor_ext.dispatch.tensor.load %out0, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>> -> tensor<8x4xi16>
  iree_tensor_ext.dispatch.tensor.store %res, %out0, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  iree_tensor_ext.dispatch.tensor.store %old, %out1, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-intervening-load",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores,canonicalize))",
    )
    assert "iter_args" in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.store") == 2, proc.stdout
    assert proc.stdout.count("sizes = [8, 4]") == 3, proc.stdout
    assert not any(
        "dispatch.tensor.store" in ln and "sizes = [4, 4]" in ln for ln in proc.stdout.splitlines()
    ), proc.stdout


@pytest.mark.ci
def test_sink_store_blocked_by_aliased_subspan_load(torq_compiler, tmp_path):
    """A load from a second subspan of the same binding index must still block store sinking."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %out0_a = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %out0_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %out1 = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>> -> tensor<8x4xi16>
  %empty = tensor.empty() : tensor<8x4xi16>
  %res = scf.for %iv = %c0 to %c8 step %c4 iter_args(%acc = %empty) -> (tensor<8x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [4, 4] [1, 1] : tensor<8x4xi16> to tensor<4x4xi16>
    %ins = tensor.insert_slice %s into %acc[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<8x4xi16>
    scf.yield %ins : tensor<8x4xi16>
  }
  %old = iree_tensor_ext.dispatch.tensor.load %out0_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>> -> tensor<8x4xi16>
  iree_tensor_ext.dispatch.tensor.store %res, %out0_a, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  iree_tensor_ext.dispatch.tensor.store %old, %out1, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-aliased-subspan",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores,canonicalize))",
    )
    assert "iter_args" in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.store") == 2, proc.stdout
    assert not any(
        "dispatch.tensor.store" in ln and "sizes = [4, 4]" in ln for ln in proc.stdout.splitlines()
    ), proc.stdout


@pytest.mark.ci
def test_replace_unread_init_skips_non_permutation_output_map(torq_compiler, tmp_path):
    """A linalg op whose output map does not cover every element must keep its loaded init."""
    ir = """
#in_map = affine_map<(d0) -> (d0)>
#out_map = affine_map<(d0) -> (d0 * 2)>
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0], sizes = [4], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<4xi16>> -> tensor<4xi16>
  %init = iree_tensor_ext.dispatch.tensor.load %out_b, offsets = [0], sizes = [8], strides = [1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8xi16>> -> tensor<8xi16>
  %g = linalg.generic {indexing_maps = [#in_map, #out_map], iterator_types = ["parallel"]}
      ins(%in : tensor<4xi16>) outs(%init : tensor<8xi16>) {
    ^bb0(%x: i16, %y: i16):
      linalg.yield %x : i16
  } -> tensor<8xi16>
  iree_tensor_ext.dispatch.tensor.store %g, %out_b, offsets = [0], sizes = [8], strides = [1] : tensor<8xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "unread-init-non-perm",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores))",
    )
    assert "tensor.empty" not in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.load") == 2, proc.stdout


@pytest.mark.ci
def test_sink_load_blocked_by_same_block_store(torq_compiler, tmp_path):
    """A store to the same binding before extract_slice in the same loop body must block sinking."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %b0 = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(2) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>> -> tensor<8x4xi16>
  scf.for %iv = %c0 to %c8 step %c4 {
    %loaded = iree_tensor_ext.dispatch.tensor.load %b0, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>> -> tensor<8x4xi16>
    %tile = tensor.extract_slice %in[%iv, 0] [4, 4] [1, 1] : tensor<8x4xi16> to tensor<4x4xi16>
    iree_tensor_ext.dispatch.tensor.store %tile, %b0, offsets = [%iv, 0], sizes = [4, 4], strides = [1, 1] : tensor<4x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
    %s = tensor.extract_slice %loaded[%iv, 0] [4, 4] [1, 1] : tensor<8x4xi16> to tensor<4x4xi16>
    iree_tensor_ext.dispatch.tensor.store %s, %out_b, offsets = [%iv, 0], sizes = [4, 4], strides = [1, 1] : tensor<4x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  }
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-same-block-store",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores))",
    )
    assert "tensor.extract_slice" in proc.stdout, proc.stdout
    assert "sizes = [8, 4]" in proc.stdout, proc.stdout


@pytest.mark.ci
def test_sink_store_peeled_loop_drops_unread_init_load(torq_compiler, tmp_path):
    """A peeled loop whose linalg op overwrites its init must not load the output binding."""
    ir = """
#map = affine_map<(d0, d1) -> (d0, d1)>
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c10 = arith.constant 10 : index
  %c4 = arith.constant 4 : index
  %c2 = arith.constant 2 : index
  %c1 = arith.constant 1 : i16
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<10x4xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [10, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<10x4xi16>> -> tensor<10x4xi16>
  %empty = tensor.empty() : tensor<10x4xi16>
  %main = scf.for %iv = %c0 to %c8 step %c4 iter_args(%acc = %empty) -> (tensor<10x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [4, 4] [1, 1] : tensor<10x4xi16> to tensor<4x4xi16>
    %o = tensor.extract_slice %acc[%iv, 0] [4, 4] [1, 1] : tensor<10x4xi16> to tensor<4x4xi16>
    %g = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
        ins(%s : tensor<4x4xi16>) outs(%o : tensor<4x4xi16>) {
      ^bb0(%x: i16, %y: i16):
        %z = arith.addi %x, %c1 : i16
        linalg.yield %z : i16
    } -> tensor<4x4xi16>
    %ins = tensor.insert_slice %g into %acc[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<10x4xi16>
    scf.yield %ins : tensor<10x4xi16>
  }
  %rem = scf.for %iv = %c8 to %c10 step %c2 iter_args(%acc = %main) -> (tensor<10x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [2, 4] [1, 1] : tensor<10x4xi16> to tensor<2x4xi16>
    %o = tensor.extract_slice %acc[%iv, 0] [2, 4] [1, 1] : tensor<10x4xi16> to tensor<2x4xi16>
    %g = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
        ins(%s : tensor<2x4xi16>) outs(%o : tensor<2x4xi16>) {
      ^bb0(%x: i16, %y: i16):
        %z = arith.addi %x, %c1 : i16
        linalg.yield %z : i16
    } -> tensor<2x4xi16>
    %ins = tensor.insert_slice %g into %acc[%iv, 0] [2, 4] [1, 1] : tensor<2x4xi16> into tensor<10x4xi16>
    scf.yield %ins : tensor<10x4xi16>
  }
  iree_tensor_ext.dispatch.tensor.store %rem, %out_b, offsets = [0, 0], sizes = [10, 4], strides = [1, 1] : tensor<10x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<10x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-peeled-unread-init",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores,canonicalize))",
    )
    assert "iter_args" not in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.load") == 2, proc.stdout
    assert "readwrite:tensor<10x4xi16>> -> tensor<2x4xi16>" not in proc.stdout, proc.stdout


@pytest.mark.ci
def test_lower_dispatch_load_dynamic_shape(torq_compiler, tmp_path):
    """Lowering a dynamic-shape dispatch load to cdma_copy must keep valid SSA dominance."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main(%n: index) {
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<?x4xi16>>{%n}
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x4xi16>>{%n}
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [%n, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x4xi16>>{%n} -> tensor<?x4xi16>
  iree_tensor_ext.dispatch.tensor.store %in, %out_b, offsets = [0, 0], sizes = [%n, 4], strides = [1, 1] : tensor<?x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<?x4xi16>>{%n}
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "lower-dynamic-load",
        ir,
        "builtin.module(func.func(torq-lower-dispatch-load-store-to-cdma-copy))",
    )
    assert proc.stdout.count("torq_hl.cdma_copy") == 2, proc.stdout
    assert "tensor.dim" in proc.stdout, proc.stdout


@pytest.mark.ci
def test_dtcm_tile_signals_failure_when_untileable_on_css(torq_compiler, tmp_path):
    """DtcmTilePass without check-only must fail the pass on an untileable large reduction."""
    ir = """
#in_map = affine_map<(d0) -> (d0)>
#out_map = affine_map<(d0) -> ()>
func.func @main(%in: tensor<40000xi16>, %out: tensor<i16>) -> tensor<i16> {
  %r = linalg.generic {
      indexing_maps = [#in_map, #out_map],
      iterator_types = ["reduction"]}
      ins(%in : tensor<40000xi16>) outs(%out : tensor<i16>) {
    ^bb0(%x: i16, %acc: i16):
      %s = arith.addi %x, %acc : i16
      linalg.yield %s : i16
  } -> tensor<i16>
  return %r : tensor<i16>
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "dtcm-tile-fail",
        ir,
        "builtin.module(func.func(torq-dtcm-tile))",
        expect_ok=False,
    )
    assert "unable to tile operation for CSS stack" in proc.stderr, proc.stderr


@pytest.mark.ci
def test_fold_binding_casts_into_generic(torq_compiler, tmp_path):
    """Tensor-level i8/i1 casts at bindings must fold into the body of linalg.generic."""
    ir = """
#map = affine_map<(d0) -> (d0)>
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16xi8>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi8>>
  %in_i8 = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0], sizes = [16], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<16xi8>> -> tensor<16xi8>
  %in_i1 = arith.trunci %in_i8 : tensor<16xi8> to tensor<16xi1>
  %empty = tensor.empty() : tensor<16xi1>
  %res_i1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%in_i1 : tensor<16xi1>) outs(%empty : tensor<16xi1>) {
    ^bb0(%in: i1, %out: i1):
      %true = arith.constant true
      %inv = arith.xori %in, %true : i1
      linalg.yield %inv : i1
  } -> tensor<16xi1>
  %res_i8 = arith.extui %res_i1 : tensor<16xi1> to tensor<16xi8>
  iree_tensor_ext.dispatch.tensor.store %res_i8, %out_b, offsets = [0], sizes = [16], strides = [1] : tensor<16xi8> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<16xi8>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "fold-casts",
        ir,
        "builtin.module(func.func(torq-fold-binding-casts-into-generic,canonicalize))",
    )
    assert "tensor<16xi1>" not in proc.stdout, proc.stdout
    assert "arith.trunci" in proc.stdout and "i8 to i1" in proc.stdout, proc.stdout
    assert "arith.extui" in proc.stdout and "i1 to i8" in proc.stdout, proc.stdout


@pytest.mark.ci
def test_fold_binding_casts_skips_non_i8_i1(torq_compiler, tmp_path):
    """Non-i8/i1 tensor casts (including i32<->i1) must stay outside linalg.generic."""
    ir = """
#map = affine_map<(d0) -> (d0)>
func.func @non_i1(%in_i32: tensor<16xi32>) -> tensor<16xi32> {
  %in_i8 = arith.trunci %in_i32 : tensor<16xi32> to tensor<16xi8>
  %empty = tensor.empty() : tensor<16xi8>
  %res_i8 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%in_i8 : tensor<16xi8>) outs(%empty : tensor<16xi8>) {
    ^bb0(%in: i8, %out: i8):
      %c1 = arith.constant 1 : i8
      %sum = arith.addi %in, %c1 : i8
      linalg.yield %sum : i8
  } -> tensor<16xi8>
  %res_i32 = arith.extui %res_i8 : tensor<16xi8> to tensor<16xi32>
  return %res_i32 : tensor<16xi32>
}
func.func @i32_i1(%in_i32: tensor<16xi32>) -> tensor<16xi32> {
  %in_i1 = arith.trunci %in_i32 : tensor<16xi32> to tensor<16xi1>
  %empty = tensor.empty() : tensor<16xi1>
  %res_i1 = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel"]}
      ins(%in_i1 : tensor<16xi1>) outs(%empty : tensor<16xi1>) {
    ^bb0(%in: i1, %out: i1):
      %true = arith.constant true
      %inv = arith.xori %in, %true : i1
      linalg.yield %inv : i1
  } -> tensor<16xi1>
  %res_i32 = arith.extui %res_i1 : tensor<16xi1> to tensor<16xi32>
  return %res_i32 : tensor<16xi32>
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "fold-casts-non-i8-i1",
        ir,
        "builtin.module(func.func(torq-fold-binding-casts-into-generic))",
    )
    assert "arith.trunci" in proc.stdout and "tensor<16xi32> to tensor<16xi8>" in proc.stdout, proc.stdout
    assert "arith.extui" in proc.stdout and "tensor<16xi8> to tensor<16xi32>" in proc.stdout, proc.stdout
    assert "tensor<16xi32> to tensor<16xi1>" in proc.stdout, proc.stdout
    assert "tensor<16xi1> to tensor<16xi32>" in proc.stdout, proc.stdout


@pytest.mark.ci
def test_fold_binding_casts_named_multi_and_rw_i1(torq_compiler, tmp_path):
    """Named i1 ops, multi-output i1 generics, and read-write i1 inits must fold i8/i1 casts."""
    ir = """
#map = affine_map<(d0) -> (d0)>
func.func @named_fill(%v: i1) -> tensor<16xi8> {
  %empty = tensor.empty() : tensor<16xi1>
  %filled = linalg.fill ins(%v : i1) outs(%empty : tensor<16xi1>) -> tensor<16xi1>
  %out = arith.extui %filled : tensor<16xi1> to tensor<16xi8>
  return %out : tensor<16xi8>
}
func.func @named_transpose(%in_i8: tensor<4x8xi8>) -> tensor<8x4xi8> {
  %in_i1 = arith.trunci %in_i8 : tensor<4x8xi8> to tensor<4x8xi1>
  %empty = tensor.empty() : tensor<8x4xi1>
  %t = linalg.transpose ins(%in_i1 : tensor<4x8xi1>) outs(%empty : tensor<8x4xi1>) permutation = [1, 0]
  %out = arith.extui %t : tensor<8x4xi1> to tensor<8x4xi8>
  return %out : tensor<8x4xi8>
}
func.func @multi_out(%a_i8: tensor<16xi8>, %b_i8: tensor<16xi8>) -> (tensor<16xi8>, tensor<16xi8>) {
  %a = arith.trunci %a_i8 : tensor<16xi8> to tensor<16xi1>
  %b = arith.trunci %b_i8 : tensor<16xi8> to tensor<16xi1>
  %e0 = tensor.empty() : tensor<16xi1>
  %e1 = tensor.empty() : tensor<16xi1>
  %r:2 = linalg.generic {
      indexing_maps = [#map, #map, #map, #map],
      iterator_types = ["parallel"]}
      ins(%a, %b : tensor<16xi1>, tensor<16xi1>)
      outs(%e0, %e1 : tensor<16xi1>, tensor<16xi1>) {
    ^bb0(%x: i1, %y: i1, %o0: i1, %o1: i1):
      %and = arith.andi %x, %y : i1
      %or = arith.ori %x, %y : i1
      linalg.yield %and, %or : i1, i1
  } -> (tensor<16xi1>, tensor<16xi1>)
  %out0 = arith.extui %r#0 : tensor<16xi1> to tensor<16xi8>
  %out1 = arith.extui %r#1 : tensor<16xi1> to tensor<16xi8>
  return %out0, %out1 : tensor<16xi8>, tensor<16xi8>
}
func.func @rw_init(%a_i8: tensor<16xi8>, %init_i8: tensor<16xi8>) -> tensor<16xi8> {
  %a = arith.trunci %a_i8 : tensor<16xi8> to tensor<16xi1>
  %init = arith.trunci %init_i8 : tensor<16xi8> to tensor<16xi1>
  %r = linalg.generic {
      indexing_maps = [#map, #map],
      iterator_types = ["parallel"]}
      ins(%a : tensor<16xi1>) outs(%init : tensor<16xi1>) {
    ^bb0(%x: i1, %acc: i1):
      %and = arith.andi %x, %acc : i1
      linalg.yield %and : i1
  } -> tensor<16xi1>
  %out = arith.extui %r : tensor<16xi1> to tensor<16xi8>
  return %out : tensor<16xi8>
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "fold-casts-named-multi-rw",
        ir,
        "builtin.module(func.func(torq-fold-binding-casts-into-generic,canonicalize))",
    )
    assert "xi1>" not in proc.stdout, proc.stdout
    assert "linalg.fill" not in proc.stdout, proc.stdout
    assert "linalg.transpose" not in proc.stdout, proc.stdout


@pytest.mark.ci
def test_sink_store_blocked_when_target_defined_after_loop(torq_compiler, tmp_path):
    """A store whose binding subspan is defined after scf.for must not sink and break dominance."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %empty = tensor.empty() : tensor<8x4xi16>
  %res = scf.for %iv = %c0 to %c8 step %c4 iter_args(%acc = %empty) -> (tensor<8x4xi16>) {
    %tile = tensor.empty() : tensor<4x4xi16>
    %ins = tensor.insert_slice %tile into %acc[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<8x4xi16>
    scf.yield %ins : tensor<8x4xi16>
  }
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x4xi16>>
  iree_tensor_ext.dispatch.tensor.store %res, %out_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<8x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-target-after-loop",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores))",
    )
    assert "iter_args" in proc.stdout, proc.stdout
    assert "sizes = [8, 4]" in proc.stdout, proc.stdout


@pytest.mark.ci
def test_sink_store_loaded_target_init_removes_redundant_store(torq_compiler, tmp_path):
    """A loop initialized from a load of the target must sink and drop the redundant pre-loop store."""
    ir = """
#map = affine_map<(d0, d1) -> (d0, d1)>
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>,
  #hal.pipeline.binding<storage_buffer, ReadOnly>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %in_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(1) : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>>
  %in = iree_tensor_ext.dispatch.tensor.load %in_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<8x4xi16>> -> tensor<8x4xi16>
  %init = iree_tensor_ext.dispatch.tensor.load %out_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>> -> tensor<8x4xi16>
  %res = scf.for %iv = %c0 to %c8 step %c4 iter_args(%acc = %init) -> (tensor<8x4xi16>) {
    %s = tensor.extract_slice %in[%iv, 0] [4, 4] [1, 1] : tensor<8x4xi16> to tensor<4x4xi16>
    %o = tensor.extract_slice %acc[%iv, 0] [4, 4] [1, 1] : tensor<8x4xi16> to tensor<4x4xi16>
    %g = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
        ins(%s : tensor<4x4xi16>) outs(%o : tensor<4x4xi16>) {
      ^bb0(%x: i16, %y: i16):
        %z = arith.addi %x, %y : i16
        linalg.yield %z : i16
    } -> tensor<4x4xi16>
    %ins = tensor.insert_slice %g into %acc[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<8x4xi16>
    scf.yield %ins : tensor<8x4xi16>
  }
  iree_tensor_ext.dispatch.tensor.store %res, %out_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-loaded-init",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores,canonicalize))",
    )
    assert "iter_args" not in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.store") == 1, proc.stdout
    assert "sizes = [4, 4]" in proc.stdout, proc.stdout
    assert "sizes = [8, 4]" not in proc.stdout, proc.stdout


@pytest.mark.ci
def test_sink_store_empty_init_with_cross_iteration_read(torq_compiler, tmp_path):
    """A loop with tensor.empty init that reads iter_arg must load from target instead of tensor.empty."""
    ir = """
#map = affine_map<(d0, d1) -> (d0, d1)>
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %c1 = arith.constant 1 : i16
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %empty = tensor.empty() : tensor<8x4xi16>
  %res = scf.for %iv = %c0 to %c8 step %c4 iter_args(%acc = %empty) -> (tensor<8x4xi16>) {
    %prev = tensor.extract_slice %acc[0, 0] [4, 4] [1, 1] : tensor<8x4xi16> to tensor<4x4xi16>
    %o = tensor.empty() : tensor<4x4xi16>
    %g = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel"]}
        ins(%prev : tensor<4x4xi16>) outs(%o : tensor<4x4xi16>) {
      ^bb0(%x: i16, %y: i16):
        %z = arith.addi %x, %c1 : i16
        linalg.yield %z : i16
    } -> tensor<4x4xi16>
    %ins = tensor.insert_slice %g into %acc[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<8x4xi16>
    scf.yield %ins : tensor<8x4xi16>
  }
  iree_tensor_ext.dispatch.tensor.store %res, %out_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-empty-cross-iter",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores,canonicalize))",
    )
    assert "iter_args" not in proc.stdout, proc.stdout
    assert proc.stdout.count("dispatch.tensor.store") == 1, proc.stdout
    assert "dispatch.tensor.load" in proc.stdout, proc.stdout
    assert "offsets = [0, 0], sizes = [4, 4]" in proc.stdout, proc.stdout


@pytest.mark.ci
def test_sink_store_blocked_by_load_inside_loop(torq_compiler, tmp_path):
    """A loop whose body reads the target binding must not sink the post-loop store into it."""
    ir = """
#pipeline_layout = #hal.pipeline.layout<bindings = [
  #hal.pipeline.binding<storage_buffer>
]>
func.func @main() {
  %c0 = arith.constant 0 : index
  %c8 = arith.constant 8 : index
  %c4 = arith.constant 4 : index
  %out_b = hal.interface.binding.subspan layout(#pipeline_layout) binding(0) : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  %empty = tensor.empty() : tensor<8x4xi16>
  %res = scf.for %iv = %c0 to %c8 step %c4 iter_args(%acc = %empty) -> (tensor<8x4xi16>) {
    %s = iree_tensor_ext.dispatch.tensor.load %out_b, offsets = [0, 0], sizes = [4, 4], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>> -> tensor<4x4xi16>
    %ins = tensor.insert_slice %s into %acc[%iv, 0] [4, 4] [1, 1] : tensor<4x4xi16> into tensor<8x4xi16>
    scf.yield %ins : tensor<8x4xi16>
  }
  iree_tensor_ext.dispatch.tensor.store %res, %out_b, offsets = [0, 0], sizes = [8, 4], strides = [1, 1] : tensor<8x4xi16> -> !iree_tensor_ext.dispatch.tensor<readwrite:tensor<8x4xi16>>
  return
}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "sink-loop-reads-target",
        ir,
        "builtin.module(func.func(torq-sink-dispatch-load-stores))",
    )
    assert "iter_args" in proc.stdout, proc.stdout
    assert "sizes = [8, 4]" in proc.stdout, proc.stdout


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


@pytest.mark.ci
def test_multi_output_large_generic_compiles_on_css(torq_compiler, tmp_path):
    """A two-output linalg.generic larger than the CSS stack must compile on CSS without host fallback."""
    ir = """
#map = affine_map<(d0, d1) -> (d0, d1)>
module {
  func.func @main(%in: tensor<1000x32xi16>) -> (tensor<1000x32xi16>, tensor<1000x32xi16>) {
    %e0 = tensor.empty() : tensor<1000x32xi16>
    %e1 = tensor.empty() : tensor<1000x32xi16>
    %c1 = arith.constant 1 : i16
    %c2 = arith.constant 2 : i16
    %r:2 = linalg.generic {
        indexing_maps = [#map, #map, #map],
        iterator_types = ["parallel", "parallel"]}
        ins(%in : tensor<1000x32xi16>)
        outs(%e0, %e1 : tensor<1000x32xi16>, tensor<1000x32xi16>) {
      ^bb0(%x: i16, %o0: i16, %o1: i16):
        %y0 = arith.addi %x, %c1 : i16
        %y1 = arith.addi %x, %c2 : i16
        linalg.yield %y0, %y1 : i16, i16
    } -> (tensor<1000x32xi16>, tensor<1000x32xi16>)
    return %r#0, %r#1 : tensor<1000x32xi16>, tensor<1000x32xi16>
  }
}
"""
    model = tmp_path / "multi-out-css.mlir"
    model.write_text(ir)
    proc = subprocess.run(
        [
            str(torq_compiler.file_path),
            str(model),
            "-o",
            str(tmp_path / "model.vmfb"),
            "--torq-hw=SL2610",
            "--torq-target-host-triple=native",
            "--torq-disable-slices",
            "--torq-disable-host",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"


@pytest.mark.ci
def test_large_i1_named_and_multi_output_compile_on_css(torq_compiler, tmp_path):
    """Large i1 linalg.fill and multi-output i1 linalg.generic must compile on CSS."""
    ir = """
#map = affine_map<(d0) -> (d0)>
module {
  func.func @fill_i1(%v: i1) -> tensor<40000xi1> {
    %e = tensor.empty() : tensor<40000xi1>
    %r = linalg.fill ins(%v : i1) outs(%e : tensor<40000xi1>) -> tensor<40000xi1>
    return %r : tensor<40000xi1>
  }
  func.func @multi_i1(%a: tensor<40000xi1>, %b: tensor<40000xi1>) -> (tensor<40000xi1>, tensor<40000xi1>) {
    %e0 = tensor.empty() : tensor<40000xi1>
    %e1 = tensor.empty() : tensor<40000xi1>
    %r:2 = linalg.generic {
        indexing_maps = [#map, #map, #map, #map],
        iterator_types = ["parallel"]}
        ins(%a, %b : tensor<40000xi1>, tensor<40000xi1>)
        outs(%e0, %e1 : tensor<40000xi1>, tensor<40000xi1>) {
      ^bb0(%x: i1, %y: i1, %o0: i1, %o1: i1):
        %and = arith.andi %x, %y : i1
        %or = arith.ori %x, %y : i1
        linalg.yield %and, %or : i1, i1
    } -> (tensor<40000xi1>, tensor<40000xi1>)
    return %r#0, %r#1 : tensor<40000xi1>, tensor<40000xi1>
  }
}
"""
    model = tmp_path / "large-i1-css.mlir"
    model.write_text(ir)
    proc = subprocess.run(
        [
            str(torq_compiler.file_path),
            str(model),
            "-o",
            str(tmp_path / "model.vmfb"),
            "--torq-hw=SL2610",
            "--torq-target-host-triple=native",
            "--torq-disable-host",
        ],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"compile failed:\n{proc.stderr}"

    # Also verify --torq-disable-slices converts input i8->i1 casts to linalg.generic before tiling.
    transpose_ir = """
module {
  func.func @transpose_i1(%a: tensor<200x200xi1>) -> tensor<200x200xi1> {
    %e = tensor.empty() : tensor<200x200xi1>
    %r = linalg.transpose ins(%a : tensor<200x200xi1>) outs(%e : tensor<200x200xi1>) permutation = [1, 0]
    return %r : tensor<200x200xi1>
  }
}
"""
    t_model = tmp_path / "transpose-i1-css.mlir"
    t_model.write_text(transpose_ir)
    t_proc = subprocess.run(
        [
            str(torq_compiler.file_path),
            str(t_model),
            "-o",
            str(tmp_path / "transpose.vmfb"),
            "--torq-hw=SL2610",
            "--torq-target-host-triple=native",
            "--torq-disable-slices",
            "--torq-disable-host",
        ],
        capture_output=True,
        text=True,
    )
    assert t_proc.returncode == 0, f"transpose compile failed:\n{t_proc.stderr}"


@pytest.mark.ci
def test_lower_call_program_signals_failure_on_too_many_css_args(torq_compiler, tmp_path):
    """LowerCallProgramToStartWaitPass must signal pass failure when CSS args exceed css_max_args."""
    num_inputs = 128
    inputs = ", ".join(["%buf"] * num_inputs)
    input_types = ", ".join(["memref<4xi8, #torq_hl.memory_space<lram>>"] * num_inputs)
    ir = f"""
module {{
  hal.executable private @css_prog {{
    hal.executable.binary @code <
      format = "css",
      data = dense<[1, 2, 3, 4]> : vector<4xi8>
    >
  }}
  func.func @main() {{
    %buf = memref.alloc() : memref<4xi8, #torq_hl.memory_space<lram>>
    %prog = "torq_hl.import_program"() <{{name = @css_prog}}> : () -> !torq_hl.program<css>
    torq_hl.call_program %prog inits() inputs({inputs}) : (!torq_hl.program<css>, {input_types}) -> ()
    return
  }}
}}
"""
    proc = run_iree_opt(
        torq_compiler,
        tmp_path,
        "too-many-css-args",
        ir,
        "builtin.module(func.func(torq-lower-css-calls-to-start-wait))",
        expect_ok=False,
    )
    assert "maximum is 127" in proc.stderr, proc.stderr
