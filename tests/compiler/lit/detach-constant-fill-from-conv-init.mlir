// RUN: iree-opt %s --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-optimize-linalg-for-torq))" | FileCheck %s

// A conv with a single output channel whose bias IREE left in the init as a constant fill:
// the fill moves to a bias add after the conv, which accumulates into zeros.
// CHECK-LABEL: func.func @conv_nchw_fill_init
// CHECK-DAG:     %[[ZERO:.+]] = arith.constant 0.000000e+00 : bf16
// CHECK-DAG:     %[[BIAS:.+]] = arith.constant dense<5.000000e-01> : tensor<1xbf16>
// CHECK:         %[[INIT:.+]] = linalg.fill ins(%[[ZERO]] : bf16)
// CHECK:         %[[CONV:.+]] = linalg.conv_2d_nchw_fchw {{.*}} outs(%[[INIT]] : tensor<1x1x6x6xbf16>)
// CHECK:         %[[ADD:.+]] = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d1)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>]
// CHECK-SAME:      ins(%[[CONV]], %[[BIAS]] : tensor<1x1x6x6xbf16>, tensor<1xbf16>)
// CHECK:           arith.addf
// CHECK:         return %[[ADD]]
func.func @conv_nchw_fill_init(%input: tensor<1x4x8x8xbf16>, %weights: tensor<1x4x3x3xbf16>) -> tensor<1x1x6x6xbf16> {
  %bias = arith.constant 5.000000e-01 : bf16
  %empty = tensor.empty() : tensor<1x1x6x6xbf16>
  %init = linalg.fill ins(%bias : bf16) outs(%empty : tensor<1x1x6x6xbf16>) -> tensor<1x1x6x6xbf16>
  %conv = linalg.conv_2d_nchw_fchw {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x4x8x8xbf16>, tensor<1x4x3x3xbf16>) outs(%init : tensor<1x1x6x6xbf16>) -> tensor<1x1x6x6xbf16>
  return %conv : tensor<1x1x6x6xbf16>
}

// The same in NHWC: the bias is broadcast along the last dim.
// CHECK-LABEL: func.func @conv_nhwc_fill_init
// CHECK-DAG:     %[[BIAS:.+]] = arith.constant dense<2.500000e-01> : tensor<1xbf16>
// CHECK:         %[[CONV:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>]
// CHECK-SAME:      ins(%[[CONV]], %[[BIAS]] : tensor<1x6x6x1xbf16>, tensor<1xbf16>)
func.func @conv_nhwc_fill_init(%input: tensor<1x8x8x4xbf16>, %weights: tensor<3x3x4x1xbf16>) -> tensor<1x6x6x1xbf16> {
  %bias = arith.constant 2.500000e-01 : bf16
  %empty = tensor.empty() : tensor<1x6x6x1xbf16>
  %init = linalg.fill ins(%bias : bf16) outs(%empty : tensor<1x6x6x1xbf16>) -> tensor<1x6x6x1xbf16>
  %conv = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xbf16>, tensor<3x3x4x1xbf16>) outs(%init : tensor<1x6x6x1xbf16>) -> tensor<1x6x6x1xbf16>
  return %conv : tensor<1x6x6x1xbf16>
}

// A zero fill is the usual init: nothing to detach.
// CHECK-LABEL: func.func @conv_nchw_zero_init
// CHECK:         %[[CONV:.+]] = linalg.conv_2d_nchw_fchw
// CHECK-NOT:     linalg.generic
// CHECK:         return %[[CONV]]
func.func @conv_nchw_zero_init(%input: tensor<1x4x8x8xbf16>, %weights: tensor<1x4x3x3xbf16>) -> tensor<1x1x6x6xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %empty = tensor.empty() : tensor<1x1x6x6xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%empty : tensor<1x1x6x6xbf16>) -> tensor<1x1x6x6xbf16>
  %conv = linalg.conv_2d_nchw_fchw {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x4x8x8xbf16>, tensor<1x4x3x3xbf16>) outs(%init : tensor<1x1x6x6xbf16>) -> tensor<1x1x6x6xbf16>
  return %conv : tensor<1x1x6x6xbf16>
}

// A max pooling keeps its -inf fill: its init is not added to.
// CHECK-LABEL: func.func @max_pool_fill_init
// CHECK:         %[[POOL:.+]] = linalg.pooling_nchw_max
// CHECK-NOT:     linalg.generic
// CHECK:         return %[[POOL]]
func.func @max_pool_fill_init(%input: tensor<1x4x8x8xbf16>) -> tensor<1x4x6x6xbf16> {
  %ninf = arith.constant 0xFF80 : bf16
  %window = tensor.empty() : tensor<3x3xbf16>
  %empty = tensor.empty() : tensor<1x4x6x6xbf16>
  %init = linalg.fill ins(%ninf : bf16) outs(%empty : tensor<1x4x6x6xbf16>) -> tensor<1x4x6x6xbf16>
  %pool = linalg.pooling_nchw_max {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %window : tensor<1x4x8x8xbf16>, tensor<3x3xbf16>) outs(%init : tensor<1x4x6x6xbf16>) -> tensor<1x4x6x6xbf16>
  return %pool : tensor<1x4x6x6xbf16>
}
