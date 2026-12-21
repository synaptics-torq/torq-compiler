// RUN: iree-opt %s --split-input-file --torq-enable-general-exp --pass-pipeline="builtin.module(func.func(torq-linalg-to-torqhl-conversion))" | FileCheck %s

// The bf16 LUT lowerings (sigmoid, tanh, exp, GELU, softmax) return the result type of the op
// they replace, not the input's. The tile-fit probe gives the input an LRAM encoding; the result
// has none. The exp lowering is off by default: --torq-enable-general-exp turns it on.
#lram = #torq_hl<enc mem_space = lram>

// CHECK-LABEL: func.func @sigmoid_lram_input
// CHECK:         torq_hl.bitcast{{.*}} -> tensor<1x8x16xbf16>
// CHECK-NEXT:    return
func.func @sigmoid_lram_input(%arg0: tensor<1x8x16xbf16, #lram>) -> tensor<1x8x16xbf16> {
  %cst = arith.constant 1.0 : bf16
  %0 = tensor.empty() : tensor<1x8x16xbf16>
  %1 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<1x8x16xbf16, #lram>) outs(%0 : tensor<1x8x16xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %2 = arith.negf %in : bf16
    %3 = math.exp %2 : bf16
    %4 = arith.addf %3, %cst : bf16
    %5 = arith.divf %cst, %4 : bf16
    linalg.yield %5 : bf16
  } -> tensor<1x8x16xbf16>
  return %1 : tensor<1x8x16xbf16>
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// CHECK-LABEL: func.func @tanh_lram_input
// CHECK:         torq_hl.bitcast{{.*}} -> tensor<1x8x16xbf16>
// CHECK-NEXT:    return
func.func @tanh_lram_input(%arg0: tensor<1x8x16xbf16, #lram>) -> tensor<1x8x16xbf16> {
  %0 = tensor.empty() : tensor<1x8x16xbf16>
  %1 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<1x8x16xbf16, #lram>) outs(%0 : tensor<1x8x16xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %2 = math.tanh %in : bf16
    linalg.yield %2 : bf16
  } -> tensor<1x8x16xbf16>
  return %1 : tensor<1x8x16xbf16>
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// CHECK-LABEL: func.func @exp_lram_input
// CHECK:         torq_hl.bitcast{{.*}} -> tensor<1x8x16xbf16>
// CHECK-NEXT:    return
func.func @exp_lram_input(%arg0: tensor<1x8x16xbf16, #lram>) -> tensor<1x8x16xbf16> {
  %0 = tensor.empty() : tensor<1x8x16xbf16>
  %1 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<1x8x16xbf16, #lram>) outs(%0 : tensor<1x8x16xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %2 = math.exp %in : bf16
    linalg.yield %2 : bf16
  } -> tensor<1x8x16xbf16>
  return %1 : tensor<1x8x16xbf16>
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// The last select picks the input itself for large values.
// CHECK-LABEL: func.func @gelu_lram_input
// CHECK:         torq_hl.select{{.*}}%arg0{{.*}} -> tensor<1x8x16xbf16>
// CHECK-NEXT:    return
func.func @gelu_lram_input(%arg0: tensor<1x8x16xbf16, #lram>) -> tensor<1x8x16xbf16> {
  %c3 = arith.constant 3 : i64
  %cube_coeff = arith.constant 0.044715 : bf16
  %sqrt_2_over_pi = arith.constant 0.7978845608 : bf16
  %one = arith.constant 1.0 : bf16
  %half = arith.constant 0.5 : bf16
  %0 = tensor.empty() : tensor<1x8x16xbf16>
  %1 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<1x8x16xbf16, #lram>) outs(%0 : tensor<1x8x16xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %2 = math.fpowi %in, %c3 : bf16, i64
    %3 = arith.mulf %2, %cube_coeff : bf16
    %4 = arith.addf %in, %3 : bf16
    %5 = arith.mulf %4, %sqrt_2_over_pi : bf16
    %6 = math.tanh %5 : bf16
    %7 = arith.addf %6, %one : bf16
    %8 = arith.mulf %7, %half : bf16
    %9 = arith.mulf %in, %8 : bf16
    linalg.yield %9 : bf16
  } -> tensor<1x8x16xbf16>
  return %1 : tensor<1x8x16xbf16>
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// CHECK-LABEL: func.func @softmax_lram_input
// CHECK:         torq_hl.mul{{.*}} -> tensor<1x8x16xbf16>
// CHECK-NEXT:    return
func.func @softmax_lram_input(%arg0: tensor<1x8x16xbf16, #lram>) -> tensor<1x8x16xbf16> {
  %0 = tensor.empty() : tensor<1x8x16xbf16>
  %1 = linalg.softmax dimension(2) ins(%arg0 : tensor<1x8x16xbf16, #lram>) outs(%0 : tensor<1x8x16xbf16>) -> tensor<1x8x16xbf16>
  return %1 : tensor<1x8x16xbf16>
}
