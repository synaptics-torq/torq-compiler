// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-optimize-linalg-for-torq))" | FileCheck %s

// BatchMatmulOpPattern input rewrites (synaptics-torq/torq-compiler-dev#2902).
// A [K,N] -> [1,K,N] input generic loses its unit dim: a copy becomes an expand_shape of its
// source, and any other generic (transpose, computation, cast) is rebuilt at rank 2 for all
// its users. The broadcast-generic rewrite (a mulf + addf body) only fires when both inputs
// and the result share one float type.

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A copy: the matmul reads an expand_shape of the source.
// CHECK-LABEL: func.func @unit_batch_copy
// CHECK-NOT:     linalg.generic
// CHECK:         %[[W:.+]] = tensor.expand_shape %arg1 {{\[\[}}0, 1], [2]] {{.*}} : tensor<64x32xbf16> into tensor<1x64x32xbf16>
// CHECK:         linalg.batch_matmul ins(%arg0, %[[W]] :
func.func @unit_batch_copy(%arg0: tensor<1x16x64xbf16>, %arg1: tensor<64x32xbf16>) -> tensor<1x16x32xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<1x16x32xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x16x32xbf16>) -> tensor<1x16x32xbf16>
  %ge = tensor.empty() : tensor<1x64x32xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<64x32xbf16>) outs(%ge : tensor<1x64x32xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    linalg.yield %in : bf16
  } -> tensor<1x64x32xbf16>
  %r = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x64xbf16>, tensor<1x64x32xbf16>) outs(%init : tensor<1x16x32xbf16>) -> tensor<1x16x32xbf16>
  return %r : tensor<1x16x32xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A copy with dynamic dims is still an expand_shape: only the rebuild needs static shapes.
// CHECK-LABEL: func.func @unit_batch_copy_dynamic
// CHECK-NOT:     linalg.generic
// CHECK:         %[[W:.+]] = tensor.expand_shape %arg1 {{\[\[}}0, 1], [2]] {{.*}} : tensor<?x32xbf16> into tensor<1x?x32xbf16>
// CHECK:         linalg.batch_matmul ins(%arg0, %[[W]] :
func.func @unit_batch_copy_dynamic(%arg0: tensor<1x16x?xbf16>, %arg1: tensor<?x32xbf16>) -> tensor<1x16x32xbf16> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.000000e+00 : bf16
  %k = tensor.dim %arg1, %c0 : tensor<?x32xbf16>
  %e = tensor.empty() : tensor<1x16x32xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x16x32xbf16>) -> tensor<1x16x32xbf16>
  %ge = tensor.empty(%k) : tensor<1x?x32xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<?x32xbf16>) outs(%ge : tensor<1x?x32xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    linalg.yield %in : bf16
  } -> tensor<1x?x32xbf16>
  %r = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x?xbf16>, tensor<1x?x32xbf16>) outs(%init : tensor<1x16x32xbf16>) -> tensor<1x16x32xbf16>
  return %r : tensor<1x16x32xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A negation is kept, in a rank-2 generic that the matmul reads through an expand_shape.
// CHECK-LABEL: func.func @unit_batch_negf
// CHECK:         %[[N:.+]] = linalg.generic {{.*}} ins(%arg1 : tensor<64x64xbf16>) outs({{.*}} : tensor<64x64xbf16>)
// CHECK:           arith.negf
// CHECK:         %[[W:.+]] = tensor.expand_shape %[[N]] {{\[\[}}0, 1], [2]]
// CHECK:         linalg.batch_matmul ins(%arg0, %[[W]] :
func.func @unit_batch_negf(%arg0: tensor<1x16x64xbf16>, %arg1: tensor<64x64xbf16>) -> tensor<1x16x64xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<1x16x64xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  %ge = tensor.empty() : tensor<1x64x64xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<64x64xbf16>) outs(%ge : tensor<1x64x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %n = arith.negf %in : bf16
    linalg.yield %n : bf16
  } -> tensor<1x64x64xbf16>
  %r = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x64xbf16>, tensor<1x64x64xbf16>) outs(%init : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  return %r : tensor<1x16x64xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A cast is kept: on main the expand_shape of the i8 source had the wrong element type.
// CHECK-LABEL: func.func @unit_batch_sitofp
// CHECK:         %[[N:.+]] = linalg.generic {{.*}} ins(%arg1 : tensor<64x64xi8>) outs({{.*}} : tensor<64x64xbf16>)
// CHECK:           arith.sitofp
// CHECK:         %[[W:.+]] = tensor.expand_shape %[[N]] {{\[\[}}0, 1], [2]]
// CHECK:         linalg.batch_matmul ins(%arg0, %[[W]] :
func.func @unit_batch_sitofp(%arg0: tensor<1x16x64xbf16>, %arg1: tensor<64x64xi8>) -> tensor<1x16x64xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<1x16x64xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  %ge = tensor.empty() : tensor<1x64x64xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<64x64xi8>) outs(%ge : tensor<1x64x64xbf16>) {
  ^bb0(%in: i8, %out: bf16):
    %n = arith.sitofp %in : i8 to bf16
    linalg.yield %n : bf16
  } -> tensor<1x64x64xbf16>
  %r = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x64xbf16>, tensor<1x64x64xbf16>) outs(%init : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  return %r : tensor<1x16x64xbf16>
}

// -----

#liftT = affine_map<(d0, d1, d2) -> (d2, d1)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A transpose (K == N) is kept at rank 2.
// CHECK-LABEL: func.func @unit_batch_transpose
// CHECK:         %[[T:.+]] = linalg.transpose ins(%arg1 : tensor<64x64xbf16>) {{.*}} permutation = [1, 0]
// CHECK:         %[[W:.+]] = tensor.expand_shape %[[T]] {{\[\[}}0, 1], [2]]
// CHECK:         linalg.batch_matmul ins(%arg0, %[[W]] :
func.func @unit_batch_transpose(%arg0: tensor<1x16x64xbf16>, %arg1: tensor<64x64xbf16>) -> tensor<1x16x64xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<1x16x64xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  %ge = tensor.empty() : tensor<1x64x64xbf16>
  %g = linalg.generic {indexing_maps = [#liftT, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<64x64xbf16>) outs(%ge : tensor<1x64x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    linalg.yield %in : bf16
  } -> tensor<1x64x64xbf16>
  %r = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x64xbf16>, tensor<1x64x64xbf16>) outs(%init : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  return %r : tensor<1x16x64xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A non-copy read by two matmuls (a tied weight): one rank-2 rebuild replaces it for both.
// A rank-3 negf generic left in front of either matmul fails tiling.
// CHECK-LABEL: func.func @unit_batch_negf_two_matmuls
// CHECK:         %[[N:.+]] = linalg.generic {{.*}} outs({{.*}} : tensor<64x64xbf16>)
// CHECK:           arith.negf
// CHECK-NOT:       arith.negf
// CHECK:         %[[W:.+]] = tensor.expand_shape %[[N]]
// CHECK-DAG:     linalg.batch_matmul ins(%arg0, %[[W]] :
// CHECK-DAG:     linalg.batch_matmul ins(%arg2, %[[W]] :
func.func @unit_batch_negf_two_matmuls(%arg0: tensor<1x16x64xbf16>, %arg1: tensor<64x64xbf16>, %arg2: tensor<1x16x64xbf16>) -> (tensor<1x16x64xbf16>, tensor<1x16x64xbf16>) {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<1x16x64xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  %ge = tensor.empty() : tensor<1x64x64xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<64x64xbf16>) outs(%ge : tensor<1x64x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %n = arith.negf %in : bf16
    linalg.yield %n : bf16
  } -> tensor<1x64x64xbf16>
  %r2 = linalg.batch_matmul ins(%arg2, %g : tensor<1x16x64xbf16>, tensor<1x64x64xbf16>) outs(%init : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  %r = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x64xbf16>, tensor<1x64x64xbf16>) outs(%init : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  return %r, %r2 : tensor<1x16x64xbf16>, tensor<1x16x64xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A non-copy used as both operands of one matmul: rebuilt once.
// CHECK-LABEL: func.func @unit_batch_negf_both_operands
// CHECK:         %[[N:.+]] = linalg.generic {{.*}} outs({{.*}} : tensor<64x64xbf16>)
// CHECK:           arith.negf
// CHECK-NOT:       arith.negf
// CHECK:         %[[W:.+]] = tensor.expand_shape %[[N]]
// CHECK:         linalg.batch_matmul ins(%[[W]], %[[W]] :
func.func @unit_batch_negf_both_operands(%arg1: tensor<64x64xbf16>) -> tensor<1x64x64xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<1x64x64xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x64x64xbf16>) -> tensor<1x64x64xbf16>
  %ge = tensor.empty() : tensor<1x64x64xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<64x64xbf16>) outs(%ge : tensor<1x64x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %n = arith.negf %in : bf16
    linalg.yield %n : bf16
  } -> tensor<1x64x64xbf16>
  %r = linalg.batch_matmul ins(%g, %g : tensor<1x64x64xbf16>, tensor<1x64x64xbf16>) outs(%init : tensor<1x64x64xbf16>) -> tensor<1x64x64xbf16>
  return %r : tensor<1x64x64xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A non-copy that is also returned: the return reads the expand_shape of the rebuild.
// CHECK-LABEL: func.func @unit_batch_negf_returned
// CHECK:         %[[N:.+]] = linalg.generic {{.*}} outs({{.*}} : tensor<64x64xbf16>)
// CHECK:           arith.negf
// CHECK-NOT:       arith.negf
// CHECK:         %[[W:.+]] = tensor.expand_shape %[[N]]
// CHECK:         %[[R:.+]] = linalg.batch_matmul ins(%arg0, %[[W]] :
// CHECK:         return %[[R]], %[[W]]
func.func @unit_batch_negf_returned(%arg0: tensor<1x16x64xbf16>, %arg1: tensor<64x64xbf16>) -> (tensor<1x16x64xbf16>, tensor<1x64x64xbf16>) {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<1x16x64xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  %ge = tensor.empty() : tensor<1x64x64xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<64x64xbf16>) outs(%ge : tensor<1x64x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %n = arith.negf %in : bf16
    linalg.yield %n : bf16
  } -> tensor<1x64x64xbf16>
  %r = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x64xbf16>, tensor<1x64x64xbf16>) outs(%init : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  return %r, %g : tensor<1x16x64xbf16>, tensor<1x64x64xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A body that reads the loop indices is left alone: the rebuild would renumber them.
// CHECK-LABEL: func.func @unit_batch_index_body_kept
// CHECK:         linalg.generic {{.*}} outs({{.*}} : tensor<1x64x64xbf16>)
// CHECK:           linalg.index
// CHECK-NOT:     tensor.expand_shape
func.func @unit_batch_index_body_kept(%arg0: tensor<1x16x64xbf16>, %arg1: tensor<64x64xbf16>) -> tensor<1x16x64xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<1x16x64xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  %ge = tensor.empty() : tensor<1x64x64xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<64x64xbf16>) outs(%ge : tensor<1x64x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %i = linalg.index 1 : index
    %ii = arith.index_cast %i : index to i32
    %f = arith.sitofp %ii : i32 to bf16
    %s = arith.addf %in, %f : bf16
    linalg.yield %s : bf16
  } -> tensor<1x64x64xbf16>
  %r = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x64xbf16>, tensor<1x64x64xbf16>) outs(%init : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  return %r : tensor<1x16x64xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A body that reads the init is left alone: the rebuild creates a new, empty init.
// CHECK-LABEL: func.func @unit_batch_init_read_kept
// CHECK:         linalg.generic {{.*}} outs({{.*}} : tensor<1x64x64xbf16>)
// CHECK:           arith.addf
// CHECK-NOT:     tensor.expand_shape
func.func @unit_batch_init_read_kept(%arg0: tensor<1x16x64xbf16>, %arg1: tensor<64x64xbf16>, %arg2: tensor<1x64x64xbf16>) -> tensor<1x16x64xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<1x16x64xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg1 : tensor<64x64xbf16>) outs(%arg2 : tensor<1x64x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %s = arith.addf %in, %out : bf16
    linalg.yield %s : bf16
  } -> tensor<1x64x64xbf16>
  %r = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x64xbf16>, tensor<1x64x64xbf16>) outs(%init : tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16>
  return %r : tensor<1x16x64xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// Broadcast-generic gate: a [M,K] -> [B,M,K] broadcast LHS is absorbed into a mulf + addf
// generic only when the inputs and the result share one float type.
// CHECK-LABEL: func.func @broadcast_lhs_bf16
// CHECK-NOT:     linalg.batch_matmul
// CHECK:         torq-broadcast-matmul
// CHECK-NOT:     linalg.batch_matmul
func.func @broadcast_lhs_bf16(%arg0: tensor<32x64xbf16>, %arg1: tensor<4x64x32xbf16>) -> tensor<4x32x32xbf16> {
  %cst = arith.constant 0.000000e+00 : bf16
  %e = tensor.empty() : tensor<4x32x32xbf16>
  %init = linalg.fill ins(%cst : bf16) outs(%e : tensor<4x32x32xbf16>) -> tensor<4x32x32xbf16>
  %ge = tensor.empty() : tensor<4x32x64xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<32x64xbf16>) outs(%ge : tensor<4x32x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    linalg.yield %in : bf16
  } -> tensor<4x32x64xbf16>
  %r = linalg.batch_matmul ins(%g, %arg1 : tensor<4x32x64xbf16>, tensor<4x64x32xbf16>) outs(%init : tensor<4x32x32xbf16>) -> tensor<4x32x32xbf16>
  return %r : tensor<4x32x32xbf16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// i8 x i8 -> i16: the batch_matmul and its materialized broadcast stay (mulf on i8 is invalid).
// CHECK-LABEL: func.func @broadcast_lhs_i8_i16
// CHECK-NOT:     torq-broadcast-matmul
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     torq-broadcast-matmul
func.func @broadcast_lhs_i8_i16(%arg0: tensor<32x64xi8>, %arg1: tensor<4x64x32xi8>) -> tensor<4x32x32xi16> {
  %c0 = arith.constant 0 : i16
  %e = tensor.empty() : tensor<4x32x32xi16>
  %init = linalg.fill ins(%c0 : i16) outs(%e : tensor<4x32x32xi16>) -> tensor<4x32x32xi16>
  %ge = tensor.empty() : tensor<4x32x64xi8>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<32x64xi8>) outs(%ge : tensor<4x32x64xi8>) {
  ^bb0(%in: i8, %out: i8):
    linalg.yield %in : i8
  } -> tensor<4x32x64xi8>
  %r = linalg.batch_matmul ins(%g, %arg1 : tensor<4x32x64xi8>, tensor<4x64x32xi8>) outs(%init : tensor<4x32x32xi16>) -> tensor<4x32x32xi16>
  return %r : tensor<4x32x32xi16>
}

// -----

#lift = affine_map<(d0, d1, d2) -> (d1, d2)>
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// bf16 x bf16 -> f32: the batch_matmul stays (addf of an f32 accumulator and a bf16 product
// is invalid).
// CHECK-LABEL: func.func @broadcast_lhs_bf16_f32
// CHECK-NOT:     torq-broadcast-matmul
// CHECK:         linalg.batch_matmul
// CHECK-NOT:     torq-broadcast-matmul
func.func @broadcast_lhs_bf16_f32(%arg0: tensor<32x64xbf16>, %arg1: tensor<4x64x32xbf16>) -> tensor<4x32x32xf32> {
  %cst = arith.constant 0.000000e+00 : f32
  %e = tensor.empty() : tensor<4x32x32xf32>
  %init = linalg.fill ins(%cst : f32) outs(%e : tensor<4x32x32xf32>) -> tensor<4x32x32xf32>
  %ge = tensor.empty() : tensor<4x32x64xbf16>
  %g = linalg.generic {indexing_maps = [#lift, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<32x64xbf16>) outs(%ge : tensor<4x32x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    linalg.yield %in : bf16
  } -> tensor<4x32x64xbf16>
  %r = linalg.batch_matmul ins(%g, %arg1 : tensor<4x32x64xbf16>, tensor<4x64x32xbf16>) outs(%init : tensor<4x32x32xf32>) -> tensor<4x32x32xf32>
  return %r : tensor<4x32x32xf32>
}
