// RUN: iree-opt %s --torq-convert-io-dtype --pass-pipeline="builtin.module(torq-convert-all-dtypes)" -o /dev/null 2>&1 | FileCheck %s --implicit-check-not=warning:
// RUN: iree-opt %s --torq-convert-io-dtype --torq-dtype-report --torq-dtype-max-float=0 --pass-pipeline="builtin.module(torq-convert-all-dtypes)" -o /dev/null 2>&1 | FileCheck %s --check-prefix=REPORT

// NaN and infinities are kept as they are, so only constants with clamped values warn: not the
// NaN, nor the -inf that a max reduction starts from. The report counts non-finite values.
func.func @non_finite() -> (f32, f32, f32, tensor<5xf32>, tensor<3xf32>) {
  %finite = arith.constant 3.3e38 : f32 loc("finite")
  %nan = arith.constant 0x7FC00000 : f32 loc("nan")
  %max_init = arith.constant 0xFF800000 : f32 loc("max_init")
  %mixed = arith.constant dense<[3.4e38, -3.4e38, 0x7F800000, 0xFF800000, 1.00390625]> : tensor<5xf32> loc("mixed")
  %splat = arith.constant dense<3.4e38> : tensor<3xf32> loc("splat")
  return %finite, %nan, %max_init, %mixed, %splat : f32, f32, f32, tensor<5xf32>, tensor<3xf32>
}

// CHECK: warning: loc("mixed"): narrowing floating-point constant to 'bf16' clamps overflow to the largest finite magnitude: non-finite source values=2, clamped finite values=2
// CHECK: warning: loc("splat"): narrowing floating-point constant to 'bf16' clamps overflow to the largest finite magnitude: non-finite source values=0, clamped finite values=3
// REPORT: remark: loc("mixed"): constant 'bf16': values=5 max_abs_error={{[0-9.]+}}e+36 {{.*}} non_finite=2
