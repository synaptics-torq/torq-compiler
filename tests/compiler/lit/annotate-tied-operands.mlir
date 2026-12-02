// RUN: iree-opt %s --torq-annotate-tied-operands --split-input-file | FileCheck %s

// A result computed from an argument of the same static type is tied to it.
// CHECK-LABEL: func.func @static_tie
//  CHECK-SAME:   -> (tensor<4x8xf32> {iree.abi.tied = 0 : i64})
func.func @static_tie(%arg0: tensor<4x8xf32>) -> tensor<4x8xf32> {
  %0 = arith.negf %arg0 : tensor<4x8xf32>
  return %0 : tensor<4x8xf32>
}

// -----

// Equal dynamic types do not mean equal sizes: the result has two more rows.
// CHECK-LABEL: func.func @dynamic_no_tie
//   CHECK-NOT:   iree.abi.tied
func.func @dynamic_no_tie(%arg0: tensor<?x8xf32>, %arg1: tensor<2x8xf32>) -> tensor<?x8xf32> {
  %0 = tensor.concat dim(0) %arg1, %arg0 : (tensor<2x8xf32>, tensor<?x8xf32>) -> tensor<?x8xf32>
  return %0 : tensor<?x8xf32>
}
