// RUN: iree-opt %s --split-input-file --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-fold-convert{lram-size=523008 share-slice-outputs=true}))" | FileCheck %s

// The slices of the forall store their results to XRAM, and a kernel after the forall loads the
// collapsed result back. FoldConvert collects the slices' results in an LRAM tensor and
// collapses it there. A slice's result has 2176 elements, a multiple of the 64 the transpose
// aligns its output to, so it needs no padding.

// CHECK-LABEL: func.func @collapsed_result
// CHECK-NOT:     torq_hl.convert
// CHECK:         %[[R:.+]] = scf.forall
// CHECK-SAME:      -> (tensor<1x8x2x1x17x16xbf16, #torq_hl<enc mem_space = lram>>)
// CHECK-NOT:     torq_hl.convert
// CHECK:         %[[C:.+]] = tensor.collapse_shape %[[R]]
// CHECK-SAME:      into tensor<1x16x17x16xbf16, #torq_hl<enc mem_space = lram>>
// CHECK-NOT:     torq_hl.convert
// CHECK:         "torq_hl.transpose"(%{{.+}}, %[[C]])
func.func @collapsed_result(%x: tensor<1x8x17x2x16x1xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>> {
  %out = tensor.empty() : tensor<1x8x2x1x17x16xbf16>
  %r = scf.forall (%i) = (0) to (8) step (4) shared_outs(%o = %out) -> (tensor<1x8x2x1x17x16xbf16>) {
    %s = tensor.extract_slice %x[0, %i, 0, 0, 0, 0] [1, 4, 17, 2, 16, 1] [1, 1, 1, 1, 1, 1] : tensor<1x8x17x2x16x1xbf16, #torq_hl<enc mem_space = lram>> to tensor<1x4x17x2x16x1xbf16, #torq_hl<enc mem_space = lram>>
    %e = tensor.empty() : tensor<1x4x2x1x17x16xbf16, #torq_hl<enc mem_space = lram>>
    %t = "torq_hl.transpose"(%e, %s) <{perm = array<i64: 0, 1, 3, 5, 2, 4>}> : (tensor<1x4x2x1x17x16xbf16, #torq_hl<enc mem_space = lram>>, tensor<1x4x17x2x16x1xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x4x2x1x17x16xbf16, #torq_hl<enc mem_space = lram>>
    %xe = tensor.empty() : tensor<1x4x2x1x17x16xbf16>
    %stored = torq_hl.convert out(%xe : tensor<1x4x2x1x17x16xbf16>) in(%t : tensor<1x4x2x1x17x16xbf16, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<1x4x2x1x17x16xbf16>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %stored into %o[0, %i, 0, 0, 0, 0] [1, 4, 2, 1, 17, 16] [1, 1, 1, 1, 1, 1] : tensor<1x4x2x1x17x16xbf16> into tensor<1x8x2x1x17x16xbf16>
    }
  }
  %collapsed = tensor.collapse_shape %r [[0], [1, 2, 3], [4], [5]] : tensor<1x8x2x1x17x16xbf16> into tensor<1x16x17x16xbf16>
  %le = tensor.empty() : tensor<1x16x17x16xbf16, #torq_hl<enc mem_space = lram>>
  %loaded = torq_hl.convert out(%le : tensor<1x16x17x16xbf16, #torq_hl<enc mem_space = lram>>) in(%collapsed : tensor<1x16x17x16xbf16>) {encoding = #torq_hl<enc mem_space = lram>} -> tensor<1x16x17x16xbf16, #torq_hl<enc mem_space = lram>>
  %oe = tensor.empty() : tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>>
  %res = "torq_hl.transpose"(%oe, %loaded) <{perm = array<i64: 0, 1, 3, 2>}> : (tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>>, tensor<1x16x17x16xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>>
  return %res : tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>>
}

// -----

// A slice's result has 2040 elements, not a multiple of 64. The transpose would write past its
// part of a shared tensor, so the slices keep storing their results.

// CHECK-LABEL: func.func @padded_result
// CHECK:         scf.forall
// CHECK-SAME:      -> (tensor<1x8x2x1x17x15xbf16>)
// CHECK:         torq_hl.convert {{.*}}encoding = #torq_hl<enc mem_space = xram>
func.func @padded_result(%x: tensor<1x8x17x2x15x1xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x16x15x17xbf16, #torq_hl<enc mem_space = lram>> {
  %out = tensor.empty() : tensor<1x8x2x1x17x15xbf16>
  %r = scf.forall (%i) = (0) to (8) step (4) shared_outs(%o = %out) -> (tensor<1x8x2x1x17x15xbf16>) {
    %s = tensor.extract_slice %x[0, %i, 0, 0, 0, 0] [1, 4, 17, 2, 15, 1] [1, 1, 1, 1, 1, 1] : tensor<1x8x17x2x15x1xbf16, #torq_hl<enc mem_space = lram>> to tensor<1x4x17x2x15x1xbf16, #torq_hl<enc mem_space = lram>>
    %e = tensor.empty() : tensor<1x4x2x1x17x15xbf16, #torq_hl<enc mem_space = lram>>
    %t = "torq_hl.transpose"(%e, %s) <{perm = array<i64: 0, 1, 3, 5, 2, 4>}> : (tensor<1x4x2x1x17x15xbf16, #torq_hl<enc mem_space = lram>>, tensor<1x4x17x2x15x1xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x4x2x1x17x15xbf16, #torq_hl<enc mem_space = lram>>
    %xe = tensor.empty() : tensor<1x4x2x1x17x15xbf16>
    %stored = torq_hl.convert out(%xe : tensor<1x4x2x1x17x15xbf16>) in(%t : tensor<1x4x2x1x17x15xbf16, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<1x4x2x1x17x15xbf16>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %stored into %o[0, %i, 0, 0, 0, 0] [1, 4, 2, 1, 17, 15] [1, 1, 1, 1, 1, 1] : tensor<1x4x2x1x17x15xbf16> into tensor<1x8x2x1x17x15xbf16>
    }
  }
  %collapsed = tensor.collapse_shape %r [[0], [1, 2, 3], [4], [5]] : tensor<1x8x2x1x17x15xbf16> into tensor<1x16x17x15xbf16>
  %le = tensor.empty() : tensor<1x16x17x15xbf16, #torq_hl<enc mem_space = lram>>
  %loaded = torq_hl.convert out(%le : tensor<1x16x17x15xbf16, #torq_hl<enc mem_space = lram>>) in(%collapsed : tensor<1x16x17x15xbf16>) {encoding = #torq_hl<enc mem_space = lram>} -> tensor<1x16x17x15xbf16, #torq_hl<enc mem_space = lram>>
  %oe = tensor.empty() : tensor<1x16x15x17xbf16, #torq_hl<enc mem_space = lram>>
  %res = "torq_hl.transpose"(%oe, %loaded) <{perm = array<i64: 0, 1, 3, 2>}> : (tensor<1x16x15x17xbf16, #torq_hl<enc mem_space = lram>>, tensor<1x16x17x15xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x16x15x17xbf16, #torq_hl<enc mem_space = lram>>
  return %res : tensor<1x16x15x17xbf16, #torq_hl<enc mem_space = lram>>
}

// -----

// The forall result has two views. The store after the forall would keep both as users, so neither
// could take the LRAM result, and the slices keep storing their results.

// CHECK-LABEL: func.func @two_views
// CHECK:         scf.forall
// CHECK-SAME:      -> (tensor<1x8x2x1x17x16xbf16>)
// CHECK:         torq_hl.convert {{.*}}encoding = #torq_hl<enc mem_space = xram>
func.func @two_views(%x: tensor<1x8x17x2x16x1xbf16, #torq_hl<enc mem_space = lram>>) -> (tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>>, tensor<1x8x2x16x17xbf16, #torq_hl<enc mem_space = lram>>) {
  %out = tensor.empty() : tensor<1x8x2x1x17x16xbf16>
  %r = scf.forall (%i) = (0) to (8) step (4) shared_outs(%o = %out) -> (tensor<1x8x2x1x17x16xbf16>) {
    %s = tensor.extract_slice %x[0, %i, 0, 0, 0, 0] [1, 4, 17, 2, 16, 1] [1, 1, 1, 1, 1, 1] : tensor<1x8x17x2x16x1xbf16, #torq_hl<enc mem_space = lram>> to tensor<1x4x17x2x16x1xbf16, #torq_hl<enc mem_space = lram>>
    %e = tensor.empty() : tensor<1x4x2x1x17x16xbf16, #torq_hl<enc mem_space = lram>>
    %t = "torq_hl.transpose"(%e, %s) <{perm = array<i64: 0, 1, 3, 5, 2, 4>}> : (tensor<1x4x2x1x17x16xbf16, #torq_hl<enc mem_space = lram>>, tensor<1x4x17x2x16x1xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x4x2x1x17x16xbf16, #torq_hl<enc mem_space = lram>>
    %xe = tensor.empty() : tensor<1x4x2x1x17x16xbf16>
    %stored = torq_hl.convert out(%xe : tensor<1x4x2x1x17x16xbf16>) in(%t : tensor<1x4x2x1x17x16xbf16, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<1x4x2x1x17x16xbf16>
    scf.forall.in_parallel {
      tensor.parallel_insert_slice %stored into %o[0, %i, 0, 0, 0, 0] [1, 4, 2, 1, 17, 16] [1, 1, 1, 1, 1, 1] : tensor<1x4x2x1x17x16xbf16> into tensor<1x8x2x1x17x16xbf16>
    }
  }
  %collapsed = tensor.collapse_shape %r [[0], [1, 2, 3], [4], [5]] : tensor<1x8x2x1x17x16xbf16> into tensor<1x16x17x16xbf16>
  %le = tensor.empty() : tensor<1x16x17x16xbf16, #torq_hl<enc mem_space = lram>>
  %loaded = torq_hl.convert out(%le : tensor<1x16x17x16xbf16, #torq_hl<enc mem_space = lram>>) in(%collapsed : tensor<1x16x17x16xbf16>) {encoding = #torq_hl<enc mem_space = lram>} -> tensor<1x16x17x16xbf16, #torq_hl<enc mem_space = lram>>
  %oe = tensor.empty() : tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>>
  %res = "torq_hl.transpose"(%oe, %loaded) <{perm = array<i64: 0, 1, 3, 2>}> : (tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>>, tensor<1x16x17x16xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>>
  %collapsed2 = tensor.collapse_shape %r [[0], [1], [2, 3], [4], [5]] : tensor<1x8x2x1x17x16xbf16> into tensor<1x8x2x17x16xbf16>
  %le2 = tensor.empty() : tensor<1x8x2x17x16xbf16, #torq_hl<enc mem_space = lram>>
  %loaded2 = torq_hl.convert out(%le2 : tensor<1x8x2x17x16xbf16, #torq_hl<enc mem_space = lram>>) in(%collapsed2 : tensor<1x8x2x17x16xbf16>) {encoding = #torq_hl<enc mem_space = lram>} -> tensor<1x8x2x17x16xbf16, #torq_hl<enc mem_space = lram>>
  %oe2 = tensor.empty() : tensor<1x8x2x16x17xbf16, #torq_hl<enc mem_space = lram>>
  %res2 = "torq_hl.transpose"(%oe2, %loaded2) <{perm = array<i64: 0, 1, 2, 4, 3>}> : (tensor<1x8x2x16x17xbf16, #torq_hl<enc mem_space = lram>>, tensor<1x8x2x17x16xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x8x2x16x17xbf16, #torq_hl<enc mem_space = lram>>
  return %res, %res2 : tensor<1x16x16x17xbf16, #torq_hl<enc mem_space = lram>>, tensor<1x8x2x16x17xbf16, #torq_hl<enc mem_space = lram>>
}
