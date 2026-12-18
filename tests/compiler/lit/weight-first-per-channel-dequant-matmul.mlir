// RUN: iree-opt %s --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-optimize-linalg-for-torq))" | FileCheck %s

// Weight-first rewrite for per-channel symmetric i8 dequant matmuls (M > 1):
// the contraction becomes a unit-batch weight-first batch_matmul over the
// transposed i8 weight with a peeled sitofp cast and the per-channel scale
// applied outside the reduction. Both the legacy bf16-compute dequant body and
// the IREE 3.14 f32-compute form (extsi i16, sitofp f32, extf scale, truncf to
// bf16) rewrite, as does the importer's form of a rank-3 input (a
// broadcast-weight batch_matmul accumulating in f32, then a truncf to bf16);
// the swapped subi(zp, w) near-miss is declined.

#id = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>

// CHECK-LABEL:   func.func @legacy_bf16_form(
// CHECK:           arith.sitofp
// CHECK:           linalg.batch_matmul
// CHECK:           arith.mulf
// CHECK-NOT:       arith.extsi
// CHECK-NOT:       arith.subi
func.func @legacy_bf16_form(%arg0: tensor<2x4xbf16>) -> tensor<2x3xbf16> {
    %wq = arith.constant dense<[[1, -2, 3], [4, 5, -6], [7, -8, 9], [0, 1, -1]]> : tensor<4x3xi8>
    %sc = arith.constant dense<[1.000000e-02, 2.000000e-02, 3.000000e-02]> : tensor<3xbf16>
    %zp = arith.constant dense<0> : tensor<3xi8>
    %e = tensor.empty() : tensor<4x3xbf16>
    %dq = linalg.generic {indexing_maps = [#id, #col, #col, #id], iterator_types = ["parallel", "parallel"]} ins(%wq, %sc, %zp : tensor<4x3xi8>, tensor<3xbf16>, tensor<3xi8>) outs(%e : tensor<4x3xbf16>) {
    ^bb0(%w: i8, %s: bf16, %z: i8, %init: bf16):
      %we = arith.extsi %w : i8 to i32
      %ze = arith.extsi %z : i8 to i32
      %sd = arith.subi %we, %ze : i32
      %f = arith.sitofp %sd : i32 to bf16
      %m = arith.mulf %f, %s : bf16
      linalg.yield %m : bf16
    } -> tensor<4x3xbf16>
    %i = tensor.empty() : tensor<2x3xbf16>
    %y = linalg.matmul ins(%arg0, %dq : tensor<2x4xbf16>, tensor<4x3xbf16>) outs(%i : tensor<2x3xbf16>) -> tensor<2x3xbf16>
    return %y : tensor<2x3xbf16>
}

// CHECK-LABEL:   func.func @f32_compute_form(
// CHECK:           arith.sitofp
// CHECK:           linalg.batch_matmul
// CHECK:           arith.mulf
// CHECK-NOT:       arith.extsi
// CHECK-NOT:       arith.subi
// CHECK-NOT:       arith.truncf
func.func @f32_compute_form(%arg0: tensor<2x4xbf16>) -> tensor<2x3xbf16> {
    %wq = arith.constant dense<[[1, -2, 3], [4, 5, -6], [7, -8, 9], [0, 1, -1]]> : tensor<4x3xi8>
    %sc = arith.constant dense<[1.000000e-02, 2.000000e-02, 3.000000e-02]> : tensor<3xbf16>
    %zp = arith.constant dense<0> : tensor<3xi8>
    %e = tensor.empty() : tensor<4x3xbf16>
    %dq = linalg.generic {indexing_maps = [#id, #col, #col, #id], iterator_types = ["parallel", "parallel"]} ins(%wq, %sc, %zp : tensor<4x3xi8>, tensor<3xbf16>, tensor<3xi8>) outs(%e : tensor<4x3xbf16>) {
    ^bb0(%w: i8, %s: bf16, %z: i8, %init: bf16):
      %ze = arith.extsi %z : i8 to i16
      %we = arith.extsi %w : i8 to i16
      %sd = arith.subi %we, %ze : i16
      %f = arith.sitofp %sd : i16 to f32
      %se = arith.extf %s : bf16 to f32
      %m = arith.mulf %f, %se : f32
      %t = arith.truncf %m : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<4x3xbf16>
    %i = tensor.empty() : tensor<2x3xbf16>
    %y = linalg.matmul ins(%arg0, %dq : tensor<2x4xbf16>, tensor<4x3xbf16>) outs(%i : tensor<2x3xbf16>) -> tensor<2x3xbf16>
    return %y : tensor<2x3xbf16>
}

// CHECK-LABEL:   func.func @swapped_subi_declined(
// CHECK:           arith.subi
// CHECK:           linalg.matmul ins({{.*}} : tensor<2x4xbf16>, tensor<4x3xbf16>)
// CHECK-NOT:       tensor<3x4xbf16>
func.func @swapped_subi_declined(%arg0: tensor<2x4xbf16>) -> tensor<2x3xbf16> {
    %wq = arith.constant dense<[[1, -2, 3], [4, 5, -6], [7, -8, 9], [0, 1, -1]]> : tensor<4x3xi8>
    %sc = arith.constant dense<[1.000000e-02, 2.000000e-02, 3.000000e-02]> : tensor<3xbf16>
    %zp = arith.constant dense<0> : tensor<3xi8>
    %e = tensor.empty() : tensor<4x3xbf16>
    %dq = linalg.generic {indexing_maps = [#id, #col, #col, #id], iterator_types = ["parallel", "parallel"]} ins(%wq, %sc, %zp : tensor<4x3xi8>, tensor<3xbf16>, tensor<3xi8>) outs(%e : tensor<4x3xbf16>) {
    ^bb0(%w: i8, %s: bf16, %z: i8, %init: bf16):
      %ze = arith.extsi %z : i8 to i32
      %we = arith.extsi %w : i8 to i32
      %sd = arith.subi %ze, %we : i32
      %f = arith.sitofp %sd : i32 to bf16
      %m = arith.mulf %f, %s : bf16
      linalg.yield %m : bf16
    } -> tensor<4x3xbf16>
    %i = tensor.empty() : tensor<2x3xbf16>
    %y = linalg.matmul ins(%arg0, %dq : tensor<2x4xbf16>, tensor<4x3xbf16>) outs(%i : tensor<2x3xbf16>) -> tensor<2x3xbf16>
    return %y : tensor<2x3xbf16>
}

// The importer's form of a [1, 2, 4] x [4, 3] MatMul: a batch_matmul with a broadcast weight that
// accumulates in f32, then a truncf to bf16. The weight-first result is expanded back to [1, 2, 3].
// CHECK-LABEL:   func.func @rank3_broadcast_weight_form(
// CHECK:           arith.constant dense<{{\[\[\[}}1, 4, 7, 0], [-2, 5, -8, 1], [3, -6, 9, -1]]]> : tensor<1x3x4xi8>
// CHECK:           linalg.batch_matmul ins({{.*}} : tensor<1x3x4xbf16>, tensor<1x4x2xbf16>) outs({{.*}} : tensor<1x3x2xbf16>)
// CHECK:           arith.mulf
// CHECK:           %[[Y:.+]] = tensor.expand_shape {{.*}} into tensor<1x2x3xbf16>
// CHECK-NEXT:      return %[[Y]] : tensor<1x2x3xbf16>
func.func @rank3_broadcast_weight_form(%arg0: tensor<1x2x4xbf16>) -> tensor<1x2x3xbf16> {
    %wq = arith.constant dense<[[1, -2, 3], [4, 5, -6], [7, -8, 9], [0, 1, -1]]> : tensor<4x3xi8>
    %sc = arith.constant dense<[1.000000e-02, 2.000000e-02, 3.000000e-02]> : tensor<3xbf16>
    %zp = arith.constant dense<0> : tensor<3xi8>
    %e = tensor.empty() : tensor<4x3xbf16>
    %dq = linalg.generic {indexing_maps = [#id, #col, #col, #id], iterator_types = ["parallel", "parallel"]} ins(%wq, %sc, %zp : tensor<4x3xi8>, tensor<3xbf16>, tensor<3xi8>) outs(%e : tensor<4x3xbf16>) {
    ^bb0(%w: i8, %s: bf16, %z: i8, %init: bf16):
      %ze = arith.extsi %z : i8 to i16
      %we = arith.extsi %w : i8 to i16
      %sd = arith.subi %we, %ze : i16
      %f = arith.sitofp %sd : i16 to f32
      %se = arith.extf %s : bf16 to f32
      %m = arith.mulf %f, %se : f32
      %t = arith.truncf %m : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<4x3xbf16>
    %c0 = arith.constant 0.000000e+00 : f32
    %i0 = tensor.empty() : tensor<1x2x3xf32>
    %i = linalg.fill ins(%c0 : f32) outs(%i0 : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
    %mm = linalg.batch_matmul indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>, affine_map<(d0, d1, d2, d3) -> (d3, d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2)>] ins(%arg0, %dq : tensor<1x2x4xbf16>, tensor<4x3xbf16>) outs(%i : tensor<1x2x3xf32>) -> tensor<1x2x3xf32>
    %o = tensor.empty() : tensor<1x2x3xbf16>
    %y = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%mm : tensor<1x2x3xf32>) outs(%o : tensor<1x2x3xbf16>) {
    ^bb0(%in: f32, %out: bf16):
      %t = arith.truncf %in : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<1x2x3xbf16>
    return %y : tensor<1x2x3xbf16>
}
