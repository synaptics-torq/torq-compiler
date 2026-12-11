// RUN: iree-opt %s --torq-dtype-report --torq-dtype-max-float=100 --pass-pipeline="builtin.module(torq-convert-all-dtypes)" -o /dev/null 2>&1 | FileCheck %s

// RUN: iree-opt %s --pass-pipeline="builtin.module(torq-convert-all-dtypes)" 2>&1 | FileCheck %s --check-prefix=CLAMP

// --torq-dtype-report emits the rounding error each narrowed float constant contributes, and
// flags constants above --torq-dtype-max-float. 1.00390625 = 1 + 2^-8 sits exactly between two
// bf16 neighbours and rounds to even (1.0); 1000 is exact in bf16.

func.func @report(%arg0: tensor<2xf32>) -> tensor<2xf32> {
  %small = arith.constant dense<[1.00390625, 0xFF800000]> : tensor<2xf32>
  %large = arith.constant dense<[1000.0, 0.0]> : tensor<2xf32>
  %0 = arith.addf %small, %arg0 : tensor<2xf32>
  %1 = arith.addf %large, %0 : tensor<2xf32>
  func.return %1 : tensor<2xf32>
}

// CHECK: remark: constant 'bf16': values=2 max_abs_error=3.906250e-03 mean_abs_error=3.906250e-03 rmse={{[^ ]+}} max_rel_error={{[^ ]+}} non_finite=1
// CHECK-NOT: warning: constant magnitude
// CHECK: remark: constant 'bf16': values=2 max_abs_error=0.000000e+00
// CHECK: warning: constant magnitude 1.000000e+03 exceeds --torq-dtype-max-float=1.000000e+02

func.func @overflow() -> (f32, tensor<2xf32>) {
  %scalar = arith.constant 0xFF7FFFFF : f32
  %dense = arith.constant dense<[0x7F7FFFFF, 0xFF7FFFFF]> : tensor<2xf32>
  return %scalar, %dense : f32, tensor<2xf32>
}

// CLAMP-COUNT-2: warning: narrowing floating-point constant to 'bf16' clamps overflow to the largest finite magnitude
// CLAMP: arith.constant dense<[1.000000e+00, 0xFF80]> : tensor<2xbf16>
// CLAMP-LABEL: func.func @overflow
// CLAMP: arith.constant -3.389530e+38 : bf16
// CLAMP: arith.constant dense<[3.389530e+38, -3.389530e+38]> : tensor<2xbf16>
