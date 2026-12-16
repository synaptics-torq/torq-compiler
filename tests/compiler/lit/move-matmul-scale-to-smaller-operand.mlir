// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-optimize-linalg-for-torq))" | FileCheck %s

// MoveMatmulScaleToSmallerOperand: when both operands of a float matmul are multiplied by a
// scalar, only the smaller operand is multiplied, by both scalars.

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#scalar4 = affine_map<(d0, d1, d2, d3) -> (0)>

// The attention scores of a decoder step: the scale of the key cache moves to the query.
// CHECK-LABEL: func.func @scaled_query_and_key_cache
// CHECK-DAG:     %[[S:.+]] = arith.constant dense<{{.+}}> : tensor<1xbf16>
// CHECK-DAG:     %[[K:.+]] = tensor.collapse_shape %arg1 {{\[\[}}0, 1], [2], [3]] : tensor<1x8x36x207xbf16> into tensor<8x36x207xbf16>
// CHECK:         %[[QS:.+]] = linalg.generic {{.*}} ins(%{{.+}}, %[[S]] : tensor<8x1x36xbf16>, tensor<1xbf16>)
// CHECK:         linalg.batch_matmul ins(%[[QS]], %[[K]] : tensor<8x1x36xbf16>, tensor<8x36x207xbf16>)
func.func @scaled_query_and_key_cache(%q: tensor<1x8x1x36xbf16>, %k: tensor<1x8x36x207xbf16>) -> tensor<8x1x207xbf16> {
  %s = arith.constant dense<4.082030e-01> : tensor<1xbf16>
  %zero = arith.constant 0.000000e+00 : bf16
  %qe = tensor.empty() : tensor<1x8x1x36xbf16>
  %qs = linalg.generic {indexing_maps = [#id4, #scalar4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%q, %s : tensor<1x8x1x36xbf16>, tensor<1xbf16>) outs(%qe : tensor<1x8x1x36xbf16>) {
  ^bb0(%in: bf16, %sc: bf16, %out: bf16):
    %m = arith.mulf %in, %sc : bf16
    linalg.yield %m : bf16
  } -> tensor<1x8x1x36xbf16>
  %ke = tensor.empty() : tensor<1x8x36x207xbf16>
  %ks = linalg.generic {indexing_maps = [#id4, #scalar4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%k, %s : tensor<1x8x36x207xbf16>, tensor<1xbf16>) outs(%ke : tensor<1x8x36x207xbf16>) {
  ^bb0(%in: bf16, %sc: bf16, %out: bf16):
    %m = arith.mulf %in, %sc : bf16
    linalg.yield %m : bf16
  } -> tensor<1x8x36x207xbf16>
  %qc = tensor.collapse_shape %qs [[0, 1], [2], [3]] : tensor<1x8x1x36xbf16> into tensor<8x1x36xbf16>
  %kc = tensor.collapse_shape %ks [[0, 1], [2], [3]] : tensor<1x8x36x207xbf16> into tensor<8x36x207xbf16>
  %e = tensor.empty() : tensor<8x1x207xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%e : tensor<8x1x207xbf16>) -> tensor<8x1x207xbf16>
  %r = linalg.batch_matmul ins(%qc, %kc : tensor<8x1x36xbf16>, tensor<8x36x207xbf16>) outs(%init : tensor<8x1x207xbf16>) -> tensor<8x1x207xbf16>
  return %r : tensor<8x1x207xbf16>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>

// A scalar used in the body, not read from an input, moves as well, here to the left operand.
// CHECK-LABEL: func.func @scalar_in_body
// CHECK-DAG:     %[[C:.+]] = arith.constant 5.000000e-01 : bf16
// CHECK-DAG:     %[[AS:.+]] = linalg.generic {{.*}} ins(%arg0 : tensor<4x8xbf16>)
// CHECK:         %[[AS2:.+]] = linalg.generic {{.*}} ins(%[[AS]] : tensor<4x8xbf16>)
// CHECK:           arith.mulf %{{.+}}, %[[C]] : bf16
// CHECK:         linalg.matmul ins(%[[AS2]], %arg1 : tensor<4x8xbf16>, tensor<8x64xbf16>)
func.func @scalar_in_body(%a: tensor<4x8xbf16>, %b: tensor<8x64xbf16>) -> tensor<4x64xbf16> {
  %c = arith.constant 5.000000e-01 : bf16
  %zero = arith.constant 0.000000e+00 : bf16
  %ae = tensor.empty() : tensor<4x8xbf16>
  %as = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%a : tensor<4x8xbf16>) outs(%ae : tensor<4x8xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %m = arith.mulf %in, %c : bf16
    linalg.yield %m : bf16
  } -> tensor<4x8xbf16>
  %be = tensor.empty() : tensor<8x64xbf16>
  %bs = linalg.generic {indexing_maps = [#id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%b : tensor<8x64xbf16>) outs(%be : tensor<8x64xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %m = arith.mulf %in, %c : bf16
    linalg.yield %m : bf16
  } -> tensor<8x64xbf16>
  %e = tensor.empty() : tensor<4x64xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%e : tensor<4x64xbf16>) -> tensor<4x64xbf16>
  %r = linalg.matmul ins(%as, %bs : tensor<4x8xbf16>, tensor<8x64xbf16>) outs(%init : tensor<4x64xbf16>) -> tensor<4x64xbf16>
  return %r : tensor<4x64xbf16>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> (0)>

// Only the larger operand is scaled: the scale stays, so a weight is never multiplied.
// CHECK-LABEL: func.func @only_larger_operand_scaled
// CHECK:         %[[BS:.+]] = linalg.generic {{.*}} ins(%arg1, %{{.+}} : tensor<8x64xbf16>, tensor<1xbf16>)
// CHECK:         linalg.matmul ins(%arg0, %[[BS]] :
func.func @only_larger_operand_scaled(%a: tensor<4x8xbf16>, %b: tensor<8x64xbf16>) -> tensor<4x64xbf16> {
  %s = arith.constant dense<5.000000e-01> : tensor<1xbf16>
  %zero = arith.constant 0.000000e+00 : bf16
  %be = tensor.empty() : tensor<8x64xbf16>
  %bs = linalg.generic {indexing_maps = [#id2, #scalar2, #id2], iterator_types = ["parallel", "parallel"]} ins(%b, %s : tensor<8x64xbf16>, tensor<1xbf16>) outs(%be : tensor<8x64xbf16>) {
  ^bb0(%in: bf16, %sc: bf16, %out: bf16):
    %m = arith.mulf %in, %sc : bf16
    linalg.yield %m : bf16
  } -> tensor<8x64xbf16>
  %e = tensor.empty() : tensor<4x64xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%e : tensor<4x64xbf16>) -> tensor<4x64xbf16>
  %r = linalg.matmul ins(%a, %bs : tensor<4x8xbf16>, tensor<8x64xbf16>) outs(%init : tensor<4x64xbf16>) -> tensor<4x64xbf16>
  return %r : tensor<4x64xbf16>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> (0)>

// Operands of the same size: nothing to save.
// CHECK-LABEL: func.func @same_size
// CHECK:         %[[AS:.+]] = linalg.generic {{.*}} ins(%arg0, %{{.+}} : tensor<8x8xbf16>, tensor<1xbf16>)
// CHECK:         %[[BS:.+]] = linalg.generic {{.*}} ins(%arg1, %{{.+}} : tensor<8x8xbf16>, tensor<1xbf16>)
// CHECK:         linalg.matmul ins(%[[AS]], %[[BS]] :
func.func @same_size(%a: tensor<8x8xbf16>, %b: tensor<8x8xbf16>) -> tensor<8x8xbf16> {
  %s = arith.constant dense<5.000000e-01> : tensor<1xbf16>
  %zero = arith.constant 0.000000e+00 : bf16
  %ae = tensor.empty() : tensor<8x8xbf16>
  %as = linalg.generic {indexing_maps = [#id2, #scalar2, #id2], iterator_types = ["parallel", "parallel"]} ins(%a, %s : tensor<8x8xbf16>, tensor<1xbf16>) outs(%ae : tensor<8x8xbf16>) {
  ^bb0(%in: bf16, %sc: bf16, %out: bf16):
    %m = arith.mulf %in, %sc : bf16
    linalg.yield %m : bf16
  } -> tensor<8x8xbf16>
  %bs = linalg.generic {indexing_maps = [#id2, #scalar2, #id2], iterator_types = ["parallel", "parallel"]} ins(%b, %s : tensor<8x8xbf16>, tensor<1xbf16>) outs(%ae : tensor<8x8xbf16>) {
  ^bb0(%in: bf16, %sc: bf16, %out: bf16):
    %m = arith.mulf %in, %sc : bf16
    linalg.yield %m : bf16
  } -> tensor<8x8xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%ae : tensor<8x8xbf16>) -> tensor<8x8xbf16>
  %r = linalg.matmul ins(%as, %bs : tensor<8x8xbf16>, tensor<8x8xbf16>) outs(%init : tensor<8x8xbf16>) -> tensor<8x8xbf16>
  return %r : tensor<8x8xbf16>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> (0)>

// The scaled larger operand has another user, which still needs the multiply.
// CHECK-LABEL: func.func @scale_with_another_user
// CHECK:         %[[BS:.+]] = linalg.generic {{.*}} ins(%arg1, %{{.+}} : tensor<8x64xbf16>, tensor<1xbf16>)
// CHECK:         linalg.matmul ins(%{{.+}}, %[[BS]] :
func.func @scale_with_another_user(%a: tensor<4x8xbf16>, %b: tensor<8x64xbf16>) -> (tensor<4x64xbf16>, tensor<8x64xbf16>) {
  %s = arith.constant dense<5.000000e-01> : tensor<1xbf16>
  %zero = arith.constant 0.000000e+00 : bf16
  %ae = tensor.empty() : tensor<4x8xbf16>
  %as = linalg.generic {indexing_maps = [#id2, #scalar2, #id2], iterator_types = ["parallel", "parallel"]} ins(%a, %s : tensor<4x8xbf16>, tensor<1xbf16>) outs(%ae : tensor<4x8xbf16>) {
  ^bb0(%in: bf16, %sc: bf16, %out: bf16):
    %m = arith.mulf %in, %sc : bf16
    linalg.yield %m : bf16
  } -> tensor<4x8xbf16>
  %be = tensor.empty() : tensor<8x64xbf16>
  %bs = linalg.generic {indexing_maps = [#id2, #scalar2, #id2], iterator_types = ["parallel", "parallel"]} ins(%b, %s : tensor<8x64xbf16>, tensor<1xbf16>) outs(%be : tensor<8x64xbf16>) {
  ^bb0(%in: bf16, %sc: bf16, %out: bf16):
    %m = arith.mulf %in, %sc : bf16
    linalg.yield %m : bf16
  } -> tensor<8x64xbf16>
  %e = tensor.empty() : tensor<4x64xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%e : tensor<4x64xbf16>) -> tensor<4x64xbf16>
  %r = linalg.matmul ins(%as, %bs : tensor<4x8xbf16>, tensor<8x64xbf16>) outs(%init : tensor<4x64xbf16>) -> tensor<4x64xbf16>
  return %r, %bs : tensor<4x64xbf16>, tensor<8x64xbf16>
}

// -----

#id2 = affine_map<(d0, d1) -> (d0, d1)>
#scalar2 = affine_map<(d0, d1) -> (0)>

// A product with a full-size tensor is not a scale.
// CHECK-LABEL: func.func @not_a_scalar
// CHECK:         %[[BS:.+]] = linalg.generic {{.*}} ins(%arg1, %arg2 : tensor<8x64xbf16>, tensor<8x64xbf16>)
// CHECK:         linalg.matmul ins(%{{.+}}, %[[BS]] :
func.func @not_a_scalar(%a: tensor<4x8xbf16>, %b: tensor<8x64xbf16>, %w: tensor<8x64xbf16>) -> tensor<4x64xbf16> {
  %s = arith.constant dense<5.000000e-01> : tensor<1xbf16>
  %zero = arith.constant 0.000000e+00 : bf16
  %ae = tensor.empty() : tensor<4x8xbf16>
  %as = linalg.generic {indexing_maps = [#id2, #scalar2, #id2], iterator_types = ["parallel", "parallel"]} ins(%a, %s : tensor<4x8xbf16>, tensor<1xbf16>) outs(%ae : tensor<4x8xbf16>) {
  ^bb0(%in: bf16, %sc: bf16, %out: bf16):
    %m = arith.mulf %in, %sc : bf16
    linalg.yield %m : bf16
  } -> tensor<4x8xbf16>
  %be = tensor.empty() : tensor<8x64xbf16>
  %bs = linalg.generic {indexing_maps = [#id2, #id2, #id2], iterator_types = ["parallel", "parallel"]} ins(%b, %w : tensor<8x64xbf16>, tensor<8x64xbf16>) outs(%be : tensor<8x64xbf16>) {
  ^bb0(%in: bf16, %x: bf16, %out: bf16):
    %m = arith.mulf %in, %x : bf16
    linalg.yield %m : bf16
  } -> tensor<8x64xbf16>
  %e = tensor.empty() : tensor<4x64xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%e : tensor<4x64xbf16>) -> tensor<4x64xbf16>
  %r = linalg.matmul ins(%as, %bs : tensor<4x8xbf16>, tensor<8x64xbf16>) outs(%init : tensor<4x64xbf16>) -> tensor<4x64xbf16>
  return %r : tensor<4x64xbf16>
}
