// RUN: iree-opt %s --split-input-file --pass-pipeline="builtin.module(func.func(torq-linalg-to-torqhl-conversion))" | FileCheck %s

// A scalar multiplication keeps its runtime operand, whichever position the constant takes in
// the generic inputs and in the multiply.
// CHECK-LABEL: func.func @scalar_mul_data_input_first_data_operand_first
// CHECK:         "torq_hl.mul"({{.*}}%arg0
// CHECK-NOT:     torq_hl.mul
func.func @scalar_mul_data_input_first_data_operand_first(%arg0: tensor<1xbf16>) -> tensor<1xbf16> {
  %one = arith.constant dense<1.0> : tensor<1xbf16>
  %empty = tensor.empty() : tensor<1xbf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%arg0, %one : tensor<1xbf16>, tensor<1xbf16>) outs(%empty : tensor<1xbf16>) {
    ^bb0(%data: bf16, %constant: bf16, %out: bf16):
      %v = arith.mulf %data, %constant : bf16
      linalg.yield %v : bf16
  } -> tensor<1xbf16>
  return %r : tensor<1xbf16>
}

// -----

// CHECK-LABEL: func.func @scalar_mul_data_input_first_constant_operand_first
// CHECK:         "torq_hl.mul"({{.*}}%arg0
// CHECK-NOT:     torq_hl.mul
func.func @scalar_mul_data_input_first_constant_operand_first(%arg0: tensor<1xbf16>) -> tensor<1xbf16> {
  %one = arith.constant dense<1.0> : tensor<1xbf16>
  %empty = tensor.empty() : tensor<1xbf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%arg0, %one : tensor<1xbf16>, tensor<1xbf16>) outs(%empty : tensor<1xbf16>) {
    ^bb0(%data: bf16, %constant: bf16, %out: bf16):
      %v = arith.mulf %constant, %data : bf16
      linalg.yield %v : bf16
  } -> tensor<1xbf16>
  return %r : tensor<1xbf16>
}

// -----

// CHECK-LABEL: func.func @scalar_mul_constant_input_first_data_operand_first
// CHECK:         "torq_hl.mul"({{.*}}%arg0
// CHECK-NOT:     torq_hl.mul
func.func @scalar_mul_constant_input_first_data_operand_first(%arg0: tensor<1xbf16>) -> tensor<1xbf16> {
  %one = arith.constant dense<1.0> : tensor<1xbf16>
  %empty = tensor.empty() : tensor<1xbf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%one, %arg0 : tensor<1xbf16>, tensor<1xbf16>) outs(%empty : tensor<1xbf16>) {
    ^bb0(%constant: bf16, %data: bf16, %out: bf16):
      %v = arith.mulf %data, %constant : bf16
      linalg.yield %v : bf16
  } -> tensor<1xbf16>
  return %r : tensor<1xbf16>
}

// -----

// CHECK-LABEL: func.func @scalar_mul_constant_input_first_constant_operand_first
// CHECK:         "torq_hl.mul"({{.*}}%arg0
// CHECK-NOT:     torq_hl.mul
func.func @scalar_mul_constant_input_first_constant_operand_first(%arg0: tensor<1xbf16>) -> tensor<1xbf16> {
  %one = arith.constant dense<1.0> : tensor<1xbf16>
  %empty = tensor.empty() : tensor<1xbf16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%one, %arg0 : tensor<1xbf16>, tensor<1xbf16>) outs(%empty : tensor<1xbf16>) {
    ^bb0(%constant: bf16, %data: bf16, %out: bf16):
      %v = arith.mulf %constant, %data : bf16
      linalg.yield %v : bf16
  } -> tensor<1xbf16>
  return %r : tensor<1xbf16>
}

// -----

// The scalar constant is traced through its sign extension; the runtime operand appears once.
// CHECK-LABEL: func.func @scalar_mul_sign_extended_constant
// CHECK:         %[[C:.*]] = arith.constant dense<3> : tensor<1xi8>
// CHECK:         "torq_hl.mul"(%{{.*}}, %{{.*}}, %[[C]], %arg0)
// CHECK-NOT:     torq_hl.mul
func.func @scalar_mul_sign_extended_constant(%arg0: tensor<4xi8>) -> tensor<4xi16> {
  %empty = tensor.empty() : tensor<4xi16>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%arg0 : tensor<4xi8>) outs(%empty : tensor<4xi16>) {
    ^bb0(%data: i8, %out: i16):
      %c = arith.constant 3 : i8
      %ec = arith.extsi %c : i8 to i16
      %ed = arith.extsi %data : i8 to i16
      %v = arith.muli %ec, %ed : i16
      linalg.yield %v : i16
  } -> tensor<4xi16>
  return %r : tensor<4xi16>
}

// -----

// The input zero point folds into the mul as a negated i8 offset operand, and the subtraction
// disappears. A zero point of 0 adds no operand.
// CHECK-LABEL: func.func @mul_input_zp_m127_rhs_i8
// CHECK:         %[[OFFSET:.*]] = arith.constant dense<127> : tensor<{{[0-9]+}}xi8>
// CHECK:         "torq_hl.mul"(%{{.*}}, %{{.*}}, %arg0, %arg1, %[[OFFSET]])
// CHECK-NOT:     arith.subi
// CHECK-NOT:     torq_hl.mul
func.func @mul_input_zp_m127_rhs_i8(%arg0: tensor<4xi8>, %arg1: tensor<4xi8>) -> tensor<4xi32> {
  %empty = tensor.empty() : tensor<4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<4xi8>, tensor<4xi8>) outs(%empty : tensor<4xi32>) {
    ^bb0(%lhs: i8, %rhs: i8, %out: i32):
      %zp = arith.constant -127 : i32
      %l = arith.extsi %lhs : i8 to i32
      %offset = arith.subi %l, %zp : i32
      %r = arith.extsi %rhs : i8 to i32
      %v = arith.muli %offset, %r : i32
      linalg.yield %v : i32
  } -> tensor<4xi32>
  return %r : tensor<4xi32>
}

// -----

// CHECK-LABEL: func.func @mul_input_zp_0_rhs_i8
// CHECK:         "torq_hl.mul"(%{{.*}}, %{{.*}}, %arg0, %arg1)
// CHECK-NOT:     arith.subi
// CHECK-NOT:     torq_hl.mul
func.func @mul_input_zp_0_rhs_i8(%arg0: tensor<4xi8>, %arg1: tensor<4xi8>) -> tensor<4xi32> {
  %empty = tensor.empty() : tensor<4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<4xi8>, tensor<4xi8>) outs(%empty : tensor<4xi32>) {
    ^bb0(%lhs: i8, %rhs: i8, %out: i32):
      %zp = arith.constant 0 : i32
      %l = arith.extsi %lhs : i8 to i32
      %offset = arith.subi %l, %zp : i32
      %r = arith.extsi %rhs : i8 to i32
      %v = arith.muli %offset, %r : i32
      linalg.yield %v : i32
  } -> tensor<4xi32>
  return %r : tensor<4xi32>
}

// -----

// CHECK-LABEL: func.func @mul_input_zp_127_rhs_i8
// CHECK:         %[[OFFSET:.*]] = arith.constant dense<-127> : tensor<{{[0-9]+}}xi8>
// CHECK:         "torq_hl.mul"(%{{.*}}, %{{.*}}, %arg0, %arg1, %[[OFFSET]])
// CHECK-NOT:     arith.subi
// CHECK-NOT:     torq_hl.mul
func.func @mul_input_zp_127_rhs_i8(%arg0: tensor<4xi8>, %arg1: tensor<4xi8>) -> tensor<4xi32> {
  %empty = tensor.empty() : tensor<4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<4xi8>, tensor<4xi8>) outs(%empty : tensor<4xi32>) {
    ^bb0(%lhs: i8, %rhs: i8, %out: i32):
      %zp = arith.constant 127 : i32
      %l = arith.extsi %lhs : i8 to i32
      %offset = arith.subi %l, %zp : i32
      %r = arith.extsi %rhs : i8 to i32
      %v = arith.muli %offset, %r : i32
      linalg.yield %v : i32
  } -> tensor<4xi32>
  return %r : tensor<4xi32>
}

// -----

// CHECK-LABEL: func.func @mul_input_zp_m127_rhs_i16
// CHECK:         %[[OFFSET:.*]] = arith.constant dense<127> : tensor<{{[0-9]+}}xi8>
// CHECK:         "torq_hl.mul"(%{{.*}}, %{{.*}}, %arg0, %arg1, %[[OFFSET]])
// CHECK-NOT:     arith.subi
// CHECK-NOT:     torq_hl.mul
func.func @mul_input_zp_m127_rhs_i16(%arg0: tensor<4xi8>, %arg1: tensor<4xi16>) -> tensor<4xi32> {
  %empty = tensor.empty() : tensor<4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<4xi8>, tensor<4xi16>) outs(%empty : tensor<4xi32>) {
    ^bb0(%lhs: i8, %rhs: i16, %out: i32):
      %zp = arith.constant -127 : i32
      %l = arith.extsi %lhs : i8 to i32
      %offset = arith.subi %l, %zp : i32
      %r = arith.extsi %rhs : i16 to i32
      %v = arith.muli %offset, %r : i32
      linalg.yield %v : i32
  } -> tensor<4xi32>
  return %r : tensor<4xi32>
}

// -----

// CHECK-LABEL: func.func @mul_input_zp_0_rhs_i16
// CHECK:         "torq_hl.mul"(%{{.*}}, %{{.*}}, %arg0, %arg1)
// CHECK-NOT:     arith.subi
// CHECK-NOT:     torq_hl.mul
func.func @mul_input_zp_0_rhs_i16(%arg0: tensor<4xi8>, %arg1: tensor<4xi16>) -> tensor<4xi32> {
  %empty = tensor.empty() : tensor<4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<4xi8>, tensor<4xi16>) outs(%empty : tensor<4xi32>) {
    ^bb0(%lhs: i8, %rhs: i16, %out: i32):
      %zp = arith.constant 0 : i32
      %l = arith.extsi %lhs : i8 to i32
      %offset = arith.subi %l, %zp : i32
      %r = arith.extsi %rhs : i16 to i32
      %v = arith.muli %offset, %r : i32
      linalg.yield %v : i32
  } -> tensor<4xi32>
  return %r : tensor<4xi32>
}

// -----

// CHECK-LABEL: func.func @mul_input_zp_127_rhs_i16
// CHECK:         %[[OFFSET:.*]] = arith.constant dense<-127> : tensor<{{[0-9]+}}xi8>
// CHECK:         "torq_hl.mul"(%{{.*}}, %{{.*}}, %arg0, %arg1, %[[OFFSET]])
// CHECK-NOT:     arith.subi
// CHECK-NOT:     torq_hl.mul
func.func @mul_input_zp_127_rhs_i16(%arg0: tensor<4xi8>, %arg1: tensor<4xi16>) -> tensor<4xi32> {
  %empty = tensor.empty() : tensor<4xi32>
  %r = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%arg0, %arg1 : tensor<4xi8>, tensor<4xi16>) outs(%empty : tensor<4xi32>) {
    ^bb0(%lhs: i8, %rhs: i16, %out: i32):
      %zp = arith.constant 127 : i32
      %l = arith.extsi %lhs : i8 to i32
      %offset = arith.subi %l, %zp : i32
      %r = arith.extsi %rhs : i16 to i32
      %v = arith.muli %offset, %r : i32
      linalg.yield %v : i32
  } -> tensor<4xi32>
  return %r : tensor<4xi32>
}

