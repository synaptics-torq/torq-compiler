// RUN: iree-opt %s --torq-convert-io-dtype --pass-pipeline="builtin.module(torq-convert-all-dtypes)" | FileCheck %s
// RUN: iree-opt %s --torq-convert-io-dtype --pass-pipeline="builtin.module(torq-convert-all-dtypes)" -o /dev/null 2>&1 | FileCheck %s --check-prefix=DIAG

// ONNX Slice carries INT64_MAX in its 'ends' operand to mean "to the end of the axis", and
// -INT64_MAX for negative-step slices. Narrowing saturates out-of-range values instead of
// truncating them (to -1 and 1) and silently reshaping the graph. Sentinels saturate with a
// remark; any other out-of-range value saturates with a warning since it loses information.

func.func @sentinels_and_overflow(%arg0: tensor<2xi64>) -> tensor<2xi64> {
  %max = arith.constant dense<[9223372036854775807, 0]> : tensor<2xi64>
  %min = arith.constant dense<[-9223372036854775808, 0]> : tensor<2xi64>
  %negmax = arith.constant dense<[-9223372036854775807, 0]> : tensor<2xi64>
  %overflow = arith.constant dense<3000000000> : tensor<2xi64>
  %0 = arith.addi %max, %arg0 : tensor<2xi64>
  %1 = arith.addi %min, %arg0 : tensor<2xi64>
  %2 = arith.addi %negmax, %arg0 : tensor<2xi64>
  %3 = arith.addi %overflow, %arg0 : tensor<2xi64>
  %4 = arith.addi %0, %1 : tensor<2xi64>
  %5 = arith.addi %2, %3 : tensor<2xi64>
  %6 = arith.addi %4, %5 : tensor<2xi64>
  func.return %6 : tensor<2xi64>
}

// CHECK-LABEL: func.func @sentinels_and_overflow
// CHECK: dense<[2147483647, 0]> : tensor<2xi32>
// CHECK: dense<[-2147483648, 0]> : tensor<2xi32>
// CHECK: dense<[-2147483648, 0]> : tensor<2xi32>
// CHECK: dense<2147483647> : tensor<2xi32>

// DIAG-COUNT-3: remark: saturated integer sentinels to 'i32'
// DIAG: warning: narrowing integer constant to 'i32' saturates out-of-range values
