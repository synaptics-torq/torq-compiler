// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-optimize-linalg-for-torq))" | FileCheck %s

// FoldIndexOnlyGeneric: a generic with no inputs whose body computes each element from its
// indices and integer constants folds into a constant, computed at the width of each op. One that
// reads any other value is not folded, nor is one that reads no index.

// An iota, 2 * i + 1, with the constants defined above the generic.
// CHECK-LABEL: func.func @fold_iota
//       CHECK:   arith.constant dense<{{\[\[}}1, 3, 5, 7]]> : tensor<1x4xi32>
//   CHECK-NOT:   linalg.generic
func.func @fold_iota() -> tensor<1x4xi32> {
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %e = tensor.empty() : tensor<1x4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%e : tensor<1x4xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 1 : index
    %ii = arith.index_cast %i : index to i32
    %m = arith.muli %ii, %c2 : i32
    %a = arith.addi %m, %c1 : i32
    linalg.yield %a : i32
  } -> tensor<1x4xi32>
  return %r : tensor<1x4xi32>
}

// -----

// 100 * i in i8, sign-extended to i32: [0, 100, -56, 44].
// CHECK-LABEL: func.func @narrow_wrap
//       CHECK:   arith.constant dense<{{\[\[}}0, 100, -56, 44]]> : tensor<1x4xi32>
//   CHECK-NOT:   linalg.generic
func.func @narrow_wrap() -> tensor<1x4xi32> {
  %c100 = arith.constant 100 : i8
  %e = tensor.empty() : tensor<1x4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%e : tensor<1x4xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 1 : index
    %ii = arith.index_cast %i : index to i8
    %m = arith.muli %ii, %c100 : i8
    %x = arith.extsi %m : i8 to i32
    linalg.yield %x : i32
  } -> tensor<1x4xi32>
  return %r : tensor<1x4xi32>
}

// -----

// A Range whose start is a runtime value: start + i, with start read from a rank-0 tensor.
// CHECK-LABEL: func.func @runtime_start
//       CHECK:   linalg.generic
func.func @runtime_start(%t: tensor<i32>) -> tensor<1x4xi32> {
  %s = tensor.extract %t[] : tensor<i32>
  %e = tensor.empty() : tensor<1x4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%e : tensor<1x4xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 1 : index
    %ii = arith.index_cast %i : index to i32
    %a = arith.addi %ii, %s : i32
    linalg.yield %a : i32
  } -> tensor<1x4xi32>
  return %r : tensor<1x4xi32>
}

// -----

// The same start passed to a dispatch as a push constant.
// CHECK-LABEL: func.func @push_constant
//       CHECK:   linalg.generic
#layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer>]>
func.func @push_constant() -> tensor<1x4xi32> {
  %s = hal.interface.constant.load layout(#layout) ordinal(0) : i32
  %e = tensor.empty() : tensor<1x4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%e : tensor<1x4xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 1 : index
    %ii = arith.index_cast %i : index to i32
    %a = arith.addi %ii, %s : i32
    linalg.yield %a : i32
  } -> tensor<1x4xi32>
  return %r : tensor<1x4xi32>
}

// -----

// i + max(3, 5), the max defined above the generic and not folded yet: [5, 6, 7, 8].
// CHECK-LABEL: func.func @unfolded_above
//   CHECK-NOT:   dense<{{\[\[}}15, 16, 17, 18]]>
func.func @unfolded_above() -> tensor<1x4xi32> {
  %c3 = arith.constant 3 : i32
  %c5 = arith.constant 5 : i32
  %s = arith.maxsi %c3, %c5 : i32
  %e = tensor.empty() : tensor<1x4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%e : tensor<1x4xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 1 : index
    %ii = arith.index_cast %i : index to i32
    %a = arith.addi %ii, %s : i32
    linalg.yield %a : i32
  } -> tensor<1x4xi32>
  return %r : tensor<1x4xi32>
}

// -----

// A generic with no inputs that yields a constant, without an index, is not an iota: it stays on
// the path of the other fills.
// CHECK-LABEL: func.func @no_index
//       CHECK:   linalg.fill
//   CHECK-NOT:   dense<
func.func @no_index() -> tensor<1x4xi32> {
  %c7 = arith.constant 7 : i32
  %e = tensor.empty() : tensor<1x4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%e : tensor<1x4xi32>) {
  ^bb0(%out: i32):
    linalg.yield %c7 : i32
  } -> tensor<1x4xi32>
  return %r : tensor<1x4xi32>
}

// -----

// The iota of an i32 ONNX Range, as torch-mlir builds it: start + step * i, with index_castui.
// CHECK-LABEL: func.func @range_i32
//       CHECK:   arith.constant dense<[1, 3, 5, 7]> : tensor<4xi32>
//   CHECK-NOT:   linalg.generic
func.func @range_i32() -> tensor<4xi32> {
  %c1 = arith.constant 1 : i32
  %c2 = arith.constant 2 : i32
  %e = tensor.empty() : tensor<4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} outs(%e : tensor<4xi32>) {
  ^bb0(%out: i32):
    %i = linalg.index 0 : index
    %ii = arith.index_castui %i : index to i32
    %m = arith.muli %ii, %c2 : i32
    %a = arith.addi %m, %c1 : i32
    linalg.yield %a : i32
  } -> tensor<4xi32>
  return %r : tensor<4xi32>
}
