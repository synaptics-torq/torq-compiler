// RUN: iree-opt %s --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-decompose-conv-to-space-to-depth))" | FileCheck %s

// A quantized conv1d (as a conv2d with a unit W axis) with kernel 16 and stride 8: the H axis is
// folded by 8 into the channels, giving a kernel-2 stride-1 conv with the same zero points and
// the same result.
// CHECK-LABEL: func.func @qconv_k16_s8
// CHECK:         %[[IN:.+]] = tensor.expand_shape %arg0 {{\[\[}}0], [1], [2, 3], [4, 5]] output_shape [1, 2, 4, 8, 1, 1]
// CHECK:         %[[T:.+]] = linalg.transpose ins(%[[IN]] : tensor<1x2x4x8x1x1xi8>)
// CHECK:         %[[S2D:.+]] = tensor.collapse_shape %[[T]] {{.*}} into tensor<1x16x4x1xi8>
// CHECK:         linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : vector<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[S2D]], %{{.+}}, %c-1_i32, %c3_i32 : tensor<1x16x4x1xi8>, tensor<3x16x2x1xi8>, i32, i32) outs(%{{.+}} : tensor<1x3x3x1xi32>)
func.func @qconv_k16_s8(%x: tensor<1x2x32x1xi8>, %w: tensor<3x2x16x1xi8>) -> tensor<1x3x3x1xi32> {
  %c0_i32 = arith.constant 0 : i32
  %izp = arith.constant -1 : i32
  %wzp = arith.constant 3 : i32
  %empty = tensor.empty() : tensor<1x3x3x1xi32>
  %init = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<1x3x3x1xi32>) -> tensor<1x3x3x1xi32>
  %conv = linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : vector<2xi64>, strides = dense<[8, 1]> : vector<2xi64>} ins(%x, %w, %izp, %wzp : tensor<1x2x32x1xi8>, tensor<3x2x16x1xi8>, i32, i32) outs(%init : tensor<1x3x3x1xi32>) -> tensor<1x3x3x1xi32>
  return %conv : tensor<1x3x3x1xi32>
}

// QConv2DConvert takes a quantized conv whose kernel fits the HW, whatever its stride.
// CHECK-LABEL: func.func @qconv_k7_s4
// CHECK-NOT:     linalg.transpose
// CHECK:         linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : vector<2xi64>, strides = dense<[4, 1]> : vector<2xi64>} ins(%arg0, %arg1
func.func @qconv_k7_s4(%x: tensor<1x2x31x1xi8>, %w: tensor<3x2x7x1xi8>) -> tensor<1x3x7x1xi32> {
  %c0_i32 = arith.constant 0 : i32
  %izp = arith.constant -1 : i32
  %empty = tensor.empty() : tensor<1x3x7x1xi32>
  %init = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<1x3x7x1xi32>) -> tensor<1x3x7x1xi32>
  %conv = linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : vector<2xi64>, strides = dense<[4, 1]> : vector<2xi64>} ins(%x, %w, %izp, %c0_i32 : tensor<1x2x31x1xi8>, tensor<3x2x7x1xi8>, i32, i32) outs(%init : tensor<1x3x7x1xi32>) -> tensor<1x3x7x1xi32>
  return %conv : tensor<1x3x7x1xi32>
}

// An input of 30 rows would be padded to 32 by the fold, with zeros instead of the input zero
// point: the quantized conv is left as it is.
// CHECK-LABEL: func.func @qconv_k16_s8_unaligned
// CHECK-NOT:     linalg.transpose
// CHECK:         linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : vector<2xi64>, strides = dense<[8, 1]> : vector<2xi64>} ins(%arg0, %arg1
func.func @qconv_k16_s8_unaligned(%x: tensor<1x2x30x1xi8>, %w: tensor<3x2x16x1xi8>) -> tensor<1x3x2x1xi32> {
  %c0_i32 = arith.constant 0 : i32
  %izp = arith.constant -1 : i32
  %empty = tensor.empty() : tensor<1x3x2x1xi32>
  %init = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<1x3x2x1xi32>) -> tensor<1x3x2x1xi32>
  %conv = linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : vector<2xi64>, strides = dense<[8, 1]> : vector<2xi64>} ins(%x, %w, %izp, %c0_i32 : tensor<1x2x30x1xi8>, tensor<3x2x16x1xi8>, i32, i32) outs(%init : tensor<1x3x2x1xi32>) -> tensor<1x3x2x1xi32>
  return %conv : tensor<1x3x2x1xi32>
}
