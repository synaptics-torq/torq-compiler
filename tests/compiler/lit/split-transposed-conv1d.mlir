// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-decompose-convs-for-hardware))" | FileCheck %s

// Float transposed conv1ds in the form of the torch frontend: a stride-1 conv over the input
// upsampled with zeros (an insert_slice with the stride into a fill of 0), then the bias add.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// Kernel 16, stride 8 and pads [4, 4] on 4 inputs: the inputs go to 11 + 8 * i. Each of the 8
// output phases r is a 2-tap conv over the inputs, with the taps r' and r' + 8 of the kernel, and
// a copy of the bias add. Its result goes to the outputs r + 8 * q.
// CHECK-LABEL: func.func @transposed_conv1d_k16_s8
// CHECK-NOT:     tensor<1x2x47xbf16>
// CHECK:         %[[X:.+]] = tensor.expand_shape %arg0 {{\[\[}}0, 1], [2]] output_shape [1, 2, 4]
// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<1x3x32xbf16>
// CHECK:         %[[IN0:.+]] = tensor.pad %[[X]] low[0, 0, 1] high[0, 0, 0]
// CHECK:         %[[W0:.+]] = tensor.extract_slice %arg1[0, 0, 3] [3, 2, 2] [1, 1, 8]
// CHECK:         %[[CONV0:.+]] = linalg.conv_1d_ncw_fcw {dilations = dense<1> : tensor<1xi64>, strides = dense<1> : tensor<1xi64>} ins(%[[IN0]], %[[W0]] : tensor<1x2x5xbf16>, tensor<3x2x2xbf16>) {{.*}} -> tensor<1x3x4xbf16>
// CHECK:         %[[BIAS0:.+]] = linalg.broadcast ins(%arg2 : tensor<3xbf16>) outs(%{{.+}} : tensor<1x3x4xbf16>) dimensions = [0, 2]
// CHECK:         %[[ADD0:.+]] = linalg.generic {{.*}} ins(%[[CONV0]], %[[BIAS0]] : tensor<1x3x4xbf16>, tensor<1x3x4xbf16>)
// CHECK:         %[[M0:.+]] = tensor.insert_slice %[[ADD0]] into %[[OUT]][0, 0, 0] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.extract_slice %arg1[0, 0, 2] [3, 2, 2] [1, 1, 8]
// CHECK:         %[[M1:.+]] = tensor.insert_slice %{{.+}} into %[[M0]][0, 0, 1] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 2] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 3] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.pad %[[X]] low[0, 0, 0] high[0, 0, 1]
// CHECK:         tensor.extract_slice %arg1[0, 0, 7] [3, 2, 2] [1, 1, 8]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 4] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 5] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 6] [1, 3, 4] [1, 1, 8]
// CHECK:         %[[W7:.+]] = tensor.extract_slice %arg1[0, 0, 4] [3, 2, 2] [1, 1, 8]
// CHECK:         linalg.conv_1d_ncw_fcw {{.*}} ins(%{{.+}}, %[[W7]] : tensor<1x2x5xbf16>, tensor<3x2x2xbf16>)
// CHECK:         %[[RES:.+]] = tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 7] [1, 3, 4] [1, 1, 8]
// CHECK:         return %[[RES]] : tensor<1x3x32xbf16>
func.func @transposed_conv1d_k16_s8(%x: tensor<2x4xbf16>, %w: tensor<3x2x16xbf16>, %bias: tensor<3xbf16>) -> tensor<1x3x32xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %up_empty = tensor.empty() : tensor<1x2x47xbf16>
  %up_fill = linalg.fill ins(%zero : bf16) outs(%up_empty : tensor<1x2x47xbf16>) -> tensor<1x2x47xbf16>
  %up = tensor.insert_slice %x into %up_fill[0, 0, 11] [1, 2, 4] [1, 1, 8] : tensor<2x4xbf16> into tensor<1x2x47xbf16>
  %out_empty = tensor.empty() : tensor<1x3x32xbf16>
  %out_init = linalg.fill ins(%zero : bf16) outs(%out_empty : tensor<1x3x32xbf16>) -> tensor<1x3x32xbf16>
  %conv = linalg.conv_1d_ncw_fcw {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%up, %w : tensor<1x2x47xbf16>, tensor<3x2x16xbf16>) outs(%out_init : tensor<1x3x32xbf16>) -> tensor<1x3x32xbf16>
  %bias_b = linalg.broadcast ins(%bias : tensor<3xbf16>) outs(%out_empty : tensor<1x3x32xbf16>) dimensions = [0, 2]
  %with_bias = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%conv, %bias_b : tensor<1x3x32xbf16>, tensor<1x3x32xbf16>) outs(%out_empty : tensor<1x3x32xbf16>) {
  ^bb0(%in: bf16, %b: bf16, %out: bf16):
    %sum = arith.addf %in, %b : bf16
    linalg.yield %sum : bf16
  } -> tensor<1x3x32xbf16>
  return %with_bias : tensor<1x3x32xbf16>
}

// -----

// Kernel 4, stride 2 and pads [1, 1] on 8 inputs, without bias: the inputs go to 2 + 2 * i. The
// even outputs read the taps 0 and 2 from the input before, the odd ones the taps 1 and 3.
// CHECK-LABEL: func.func @transposed_conv1d_k4_s2
// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<1x3x16xbf16>
// CHECK:         %[[IN0:.+]] = tensor.pad %arg0 low[0, 0, 1] high[0, 0, 0]
// CHECK:         %[[W0:.+]] = tensor.extract_slice %arg1[0, 0, 0] [3, 2, 2] [1, 1, 2]
// CHECK:         %[[CONV0:.+]] = linalg.conv_1d_ncw_fcw {{.*}} ins(%[[IN0]], %[[W0]] : tensor<1x2x9xbf16>, tensor<3x2x2xbf16>) {{.*}} -> tensor<1x3x8xbf16>
// CHECK:         %[[M0:.+]] = tensor.insert_slice %[[CONV0]] into %[[OUT]][0, 0, 0] [1, 3, 8] [1, 1, 2]
// CHECK:         %[[IN1:.+]] = tensor.pad %arg0 low[0, 0, 0] high[0, 0, 1]
// CHECK:         %[[W1:.+]] = tensor.extract_slice %arg1[0, 0, 1] [3, 2, 2] [1, 1, 2]
// CHECK:         %[[CONV1:.+]] = linalg.conv_1d_ncw_fcw {{.*}} ins(%[[IN1]], %[[W1]] : tensor<1x2x9xbf16>, tensor<3x2x2xbf16>) {{.*}} -> tensor<1x3x8xbf16>
// CHECK:         %[[M1:.+]] = tensor.insert_slice %[[CONV1]] into %[[M0]][0, 0, 1] [1, 3, 8] [1, 1, 2]
// CHECK:         return %[[M1]] : tensor<1x3x16xbf16>
func.func @transposed_conv1d_k4_s2(%x: tensor<1x2x8xbf16>, %w: tensor<3x2x4xbf16>) -> tensor<1x3x16xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %up_empty = tensor.empty() : tensor<1x2x19xbf16>
  %up_fill = linalg.fill ins(%zero : bf16) outs(%up_empty : tensor<1x2x19xbf16>) -> tensor<1x2x19xbf16>
  %up = tensor.insert_slice %x into %up_fill[0, 0, 2] [1, 2, 8] [1, 1, 2] : tensor<1x2x8xbf16> into tensor<1x2x19xbf16>
  %out_empty = tensor.empty() : tensor<1x3x16xbf16>
  %out_init = linalg.fill ins(%zero : bf16) outs(%out_empty : tensor<1x3x16xbf16>) -> tensor<1x3x16xbf16>
  %conv = linalg.conv_1d_ncw_fcw {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%up, %w : tensor<1x2x19xbf16>, tensor<3x2x4xbf16>) outs(%out_init : tensor<1x3x16xbf16>) -> tensor<1x3x16xbf16>
  return %conv : tensor<1x3x16xbf16>
}

// -----

// Left as is: the input is upsampled with 1, not 0.
// CHECK-LABEL: func.func @upsampled_with_one
// CHECK:         linalg.conv_1d_ncw_fcw {{.*}} ins(%{{.+}}, %arg1 : tensor<1x2x19xbf16>, tensor<3x2x4xbf16>)
func.func @upsampled_with_one(%x: tensor<1x2x8xbf16>, %w: tensor<3x2x4xbf16>) -> tensor<1x3x16xbf16> {
  %zero = arith.constant 0.000000e+00 : bf16
  %one = arith.constant 1.000000e+00 : bf16
  %up_empty = tensor.empty() : tensor<1x2x19xbf16>
  %up_fill = linalg.fill ins(%one : bf16) outs(%up_empty : tensor<1x2x19xbf16>) -> tensor<1x2x19xbf16>
  %up = tensor.insert_slice %x into %up_fill[0, 0, 2] [1, 2, 8] [1, 1, 2] : tensor<1x2x8xbf16> into tensor<1x2x19xbf16>
  %out_empty = tensor.empty() : tensor<1x3x16xbf16>
  %out_init = linalg.fill ins(%zero : bf16) outs(%out_empty : tensor<1x3x16xbf16>) -> tensor<1x3x16xbf16>
  %conv = linalg.conv_1d_ncw_fcw {dilations = dense<1> : vector<1xi64>, strides = dense<1> : vector<1xi64>} ins(%up, %w : tensor<1x2x19xbf16>, tensor<3x2x4xbf16>) outs(%out_init : tensor<1x3x16xbf16>) -> tensor<1x3x16xbf16>
  return %conv : tensor<1x3x16xbf16>
}
