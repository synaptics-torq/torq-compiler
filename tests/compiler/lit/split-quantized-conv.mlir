// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-optimize-linalg-for-torq))" | FileCheck %s

// Quantized convs whose kernel is taller than the HW limit after dilation, in the form of the torch
// frontend: a conv1d as a conv2d with a unit W axis, then the bias add, a collapse to [N, F, L],
// the dequantization and the requantization to i8.

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// A transposed conv with kernel 16, stride 8 and pads [4, 4] on 4 inputs: a stride-1 conv over
// the inputs at 11 + 8 * i of a tensor filled with the input zero point. Each of the 8 output
// phases r is a 2-tap conv over the inputs, with the taps r' and r' + 8 of the kernel, and a copy
// of the tail. Its i8 result goes to the outputs r + 8 * q.
// CHECK-LABEL: func.func @transposed_conv_k16_s8
// CHECK-NOT:     tensor<1x2x47x1xi8>
// CHECK:         %[[X:.+]] = tensor.expand_shape %arg0 {{\[\[}}0, 1], [2, 3]] output_shape [1, 2, 4, 1]
// CHECK:         %[[OUT:.+]] = tensor.empty() : tensor<1x3x32xi8>
// CHECK:         %[[IN0:.+]] = tensor.pad %[[X]] low[0, 0, 1, 0] high[0, 0, 0, 0]
// CHECK:           tensor.yield %c-1_i8 : i8
// CHECK:         %[[W0:.+]] = tensor.extract_slice %arg1[0, 0, 3, 0] [3, 2, 2, 1] [1, 1, 8, 1]
// CHECK:         %[[CONV0:.+]] = linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[IN0]], %[[W0]], %c-1_i32, %c0_i32 : tensor<1x2x5x1xi8>, tensor<3x2x2x1xi8>, i32, i32) {{.*}} -> tensor<1x3x4x1xi32>
// CHECK:         %[[BIAS0:.+]] = linalg.broadcast ins(%arg2 : tensor<3xi32>) outs(%{{.+}} : tensor<1x3x4x1xi32>) dimensions = [0, 2, 3]
// CHECK:         %[[ADD0:.+]] = linalg.generic {{.*}} ins(%[[CONV0]], %[[BIAS0]] : tensor<1x3x4x1xi32>, tensor<1x3x4x1xi32>)
// CHECK:         %[[COL0:.+]] = tensor.collapse_shape %[[ADD0]] {{\[\[}}0], [1], [2, 3]] : tensor<1x3x4x1xi32> into tensor<1x3x4xi32>
// CHECK:         %[[DQ0:.+]] = linalg.generic {{.*}} ins(%[[COL0]] : tensor<1x3x4xi32>) outs(%{{.+}} : tensor<1x3x4xbf16>)
// CHECK:         %[[Q0:.+]] = linalg.generic {{.*}} ins(%[[DQ0]] : tensor<1x3x4xbf16>) outs(%{{.+}} : tensor<1x3x4xi8>)
// CHECK:         %[[M0:.+]] = tensor.insert_slice %[[Q0]] into %[[OUT]][0, 0, 0] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.extract_slice %arg1[0, 0, 2, 0] [3, 2, 2, 1] [1, 1, 8, 1]
// CHECK:         %[[M1:.+]] = tensor.insert_slice %{{.+}} into %[[M0]][0, 0, 1] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 2] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 3] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.pad %[[X]] low[0, 0, 0, 0] high[0, 0, 1, 0]
// CHECK:         tensor.extract_slice %arg1[0, 0, 7, 0] [3, 2, 2, 1] [1, 1, 8, 1]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 4] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 5] [1, 3, 4] [1, 1, 8]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 6] [1, 3, 4] [1, 1, 8]
// CHECK:         %[[W7:.+]] = tensor.extract_slice %arg1[0, 0, 4, 0] [3, 2, 2, 1] [1, 1, 8, 1]
// CHECK:         linalg.conv_2d_nchw_fchw_q {{.*}} ins(%{{.+}}, %[[W7]], %c-1_i32, %c0_i32 : tensor<1x2x5x1xi8>, tensor<3x2x2x1xi8>, i32, i32)
// CHECK:         %[[RES:.+]] = tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 7] [1, 3, 4] [1, 1, 8]
// CHECK:         return %[[RES]] : tensor<1x3x32xi8>
func.func @transposed_conv_k16_s8(%x: tensor<2x4xi8>, %w: tensor<3x2x16x1xi8>, %bias: tensor<3xi32>) -> tensor<1x3x32xi8> {
  %c0_i32 = arith.constant 0 : i32
  %izp = arith.constant -1 : i32
  %scale = arith.constant 1.000000e-03 : bf16
  %oscale = arith.constant 2.000000e-02 : bf16
  %ozp = arith.constant 3.000000e+00 : bf16
  %min = arith.constant -1.280000e+02 : bf16
  %max = arith.constant 1.270000e+02 : bf16
  %izp_i8 = arith.constant -1 : i8
  %up_empty = tensor.empty() : tensor<1x2x47x1xi8>
  %up_fill = linalg.fill ins(%izp_i8 : i8) outs(%up_empty : tensor<1x2x47x1xi8>) -> tensor<1x2x47x1xi8>
  %up = tensor.insert_slice %x into %up_fill[0, 0, 11, 0] [1, 2, 4, 1] [1, 1, 8, 1] : tensor<2x4xi8> into tensor<1x2x47x1xi8>
  %acc_empty0 = tensor.empty() : tensor<1x3x32x1xi32>
  %acc_init0 = linalg.fill ins(%c0_i32 : i32) outs(%acc_empty0 : tensor<1x3x32x1xi32>) -> tensor<1x3x32x1xi32>
  %acc0 = linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%up, %w, %izp, %c0_i32 : tensor<1x2x47x1xi8>, tensor<3x2x16x1xi8>, i32, i32) outs(%acc_init0 : tensor<1x3x32x1xi32>) -> tensor<1x3x32x1xi32>
  %bias_b0 = linalg.broadcast ins(%bias : tensor<3xi32>) outs(%acc_empty0 : tensor<1x3x32x1xi32>) dimensions = [0, 2, 3]
  %with_bias0 = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%acc0, %bias_b0 : tensor<1x3x32x1xi32>, tensor<1x3x32x1xi32>) outs(%acc_empty0 : tensor<1x3x32x1xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<1x3x32x1xi32>
  %collapsed0 = tensor.collapse_shape %with_bias0 [[0], [1], [2, 3]] : tensor<1x3x32x1xi32> into tensor<1x3x32xi32>
  %dq_empty0 = tensor.empty() : tensor<1x3x32xbf16>
  %dq0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%collapsed0 : tensor<1x3x32xi32>) outs(%dq_empty0 : tensor<1x3x32xbf16>) {
  ^bb0(%in: i32, %out: bf16):
    %f = arith.sitofp %in : i32 to bf16
    %m = arith.mulf %f, %scale : bf16
    linalg.yield %m : bf16
  } -> tensor<1x3x32xbf16>
  %q_empty0 = tensor.empty() : tensor<1x3x32xi8>
  %q0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%dq0 : tensor<1x3x32xbf16>) outs(%q_empty0 : tensor<1x3x32xi8>) {
  ^bb0(%in: bf16, %out: i8):
    %d = arith.divf %in, %oscale : bf16
    %r = math.roundeven %d : bf16
    %a = arith.addf %r, %ozp : bf16
    %lo = arith.maximumf %a, %min : bf16
    %hi = arith.minimumf %lo, %max : bf16
    %i = arith.fptosi %hi : bf16 to i8
    linalg.yield %i : i8
  } -> tensor<1x3x32xi8>
  return %q0 : tensor<1x3x32xi8>
}

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// A dilation-9 kernel-3 conv (19 rows after dilation) on 40 inputs gives 22 outputs. It runs over
// the input cut into rows of 9: 5 rows after 5 input zero points at the end, 3 output rows (27
// outputs). The tail is built on the 3 rows of outputs and the 5 extra ones are sliced off the i8
// result.
// CHECK-LABEL: func.func @dilated_conv_d9
// CHECK:         %[[PAD:.+]] = tensor.pad %arg0 low[0, 0, 0, 0] high[0, 0, 5, 0]
// CHECK:           tensor.yield %c-1_i8 : i8
// CHECK:         %[[FLAT:.+]] = tensor.collapse_shape %[[PAD]] {{\[\[}}0], [1], [2, 3]] : tensor<1x2x45x1xi8> into tensor<1x2x45xi8>
// CHECK:         %[[ROWS:.+]] = tensor.expand_shape %[[FLAT]] {{\[\[}}0], [1], [2, 3]] output_shape [1, 2, 5, 9] : tensor<1x2x45xi8> into tensor<1x2x5x9xi8>
// CHECK:         %[[CONV:.+]] = linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[ROWS]], %arg1, %c-1_i32, %c0_i32 : tensor<1x2x5x9xi8>, tensor<3x2x3x1xi8>, i32, i32) {{.*}} -> tensor<1x3x3x9xi32>
// CHECK:         %[[BIAS:.+]] = linalg.broadcast ins(%arg2 : tensor<3xi32>) outs(%{{.+}} : tensor<1x3x3x9xi32>) dimensions = [0, 2, 3]
// CHECK:         %[[ADD:.+]] = linalg.generic {{.*}} ins(%[[CONV]], %[[BIAS]] : tensor<1x3x3x9xi32>, tensor<1x3x3x9xi32>)
// CHECK:         %[[DQ:.+]] = linalg.generic {{.*}} ins(%[[ADD]] : tensor<1x3x3x9xi32>)
// CHECK:         %[[Q:.+]] = linalg.generic {{.*}} ins(%[[DQ]] : tensor<1x3x3x9xbf16>) outs(%{{.+}} : tensor<1x3x3x9xi8>)
// CHECK:         %[[COL:.+]] = tensor.collapse_shape %[[Q]] {{\[\[}}0], [1], [2, 3]] : tensor<1x3x3x9xi8> into tensor<1x3x27xi8>
// CHECK:         %[[CROP:.+]] = tensor.extract_slice %[[COL]][0, 0, 0] [1, 3, 22] [1, 1, 1] : tensor<1x3x27xi8> to tensor<1x3x22xi8>
// CHECK:         return %[[CROP]]
func.func @dilated_conv_d9(%x: tensor<1x2x40x1xi8>, %w: tensor<3x2x3x1xi8>, %bias: tensor<3xi32>) -> tensor<1x3x22xi8> {
  %c0_i32 = arith.constant 0 : i32
  %izp = arith.constant -1 : i32
  %scale = arith.constant 1.000000e-03 : bf16
  %oscale = arith.constant 2.000000e-02 : bf16
  %ozp = arith.constant 3.000000e+00 : bf16
  %min = arith.constant -1.280000e+02 : bf16
  %max = arith.constant 1.270000e+02 : bf16
  %acc_empty0 = tensor.empty() : tensor<1x3x22x1xi32>
  %acc_init0 = linalg.fill ins(%c0_i32 : i32) outs(%acc_empty0 : tensor<1x3x22x1xi32>) -> tensor<1x3x22x1xi32>
  %acc0 = linalg.conv_2d_nchw_fchw_q {dilations = dense<[9, 1]> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%x, %w, %izp, %c0_i32 : tensor<1x2x40x1xi8>, tensor<3x2x3x1xi8>, i32, i32) outs(%acc_init0 : tensor<1x3x22x1xi32>) -> tensor<1x3x22x1xi32>
  %bias_b0 = linalg.broadcast ins(%bias : tensor<3xi32>) outs(%acc_empty0 : tensor<1x3x22x1xi32>) dimensions = [0, 2, 3]
  %with_bias0 = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%acc0, %bias_b0 : tensor<1x3x22x1xi32>, tensor<1x3x22x1xi32>) outs(%acc_empty0 : tensor<1x3x22x1xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<1x3x22x1xi32>
  %collapsed0 = tensor.collapse_shape %with_bias0 [[0], [1], [2, 3]] : tensor<1x3x22x1xi32> into tensor<1x3x22xi32>
  %dq_empty0 = tensor.empty() : tensor<1x3x22xbf16>
  %dq0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%collapsed0 : tensor<1x3x22xi32>) outs(%dq_empty0 : tensor<1x3x22xbf16>) {
  ^bb0(%in: i32, %out: bf16):
    %f = arith.sitofp %in : i32 to bf16
    %m = arith.mulf %f, %scale : bf16
    linalg.yield %m : bf16
  } -> tensor<1x3x22xbf16>
  %q_empty0 = tensor.empty() : tensor<1x3x22xi8>
  %q0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%dq0 : tensor<1x3x22xbf16>) outs(%q_empty0 : tensor<1x3x22xi8>) {
  ^bb0(%in: bf16, %out: i8):
    %d = arith.divf %in, %oscale : bf16
    %r = math.roundeven %d : bf16
    %a = arith.addf %r, %ozp : bf16
    %lo = arith.maximumf %a, %min : bf16
    %hi = arith.minimumf %lo, %max : bf16
    %i = arith.fptosi %hi : bf16 to i8
    linalg.yield %i : i8
  } -> tensor<1x3x22xi8>
  return %q0 : tensor<1x3x22xi8>
}

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// The same conv lifted to 2-D after its causal pad, as the ONNX import gives a Conv1d: the zero
// points at the end of the rows join that pad through the expand_shape, so the input is filled and
// copied once. 18 zero points and 40 inputs give 40 outputs, run as 5 rows of 9 (45 outputs) over
// 7 input rows (63 inputs).
// CHECK-LABEL: func.func @dilated_conv_d9_lifted_pad
// CHECK:         %[[PAD:.+]] = tensor.pad %arg0 low[0, 0, 18] high[0, 0, 5]
// CHECK:           tensor.yield %c-1_i8 : i8
// CHECK-NOT:     tensor.pad
// CHECK:         %[[ROWS:.+]] = tensor.expand_shape %[[PAD]] {{\[\[}}0], [1], [2, 3]] output_shape [1, 2, 7, 9] : tensor<1x2x63xi8> into tensor<1x2x7x9xi8>
// CHECK:         linalg.conv_2d_nchw_fchw_q {{.*}} ins(%[[ROWS]], %arg1, %c-1_i32, %c0_i32 : {{.*}} -> tensor<1x3x5x9xi32>
// CHECK:         %[[COL:.+]] = tensor.collapse_shape %{{.+}} {{\[\[}}0], [1], [2, 3]] : tensor<1x3x5x9xi8> into tensor<1x3x45xi8>
// CHECK:         %[[CROP:.+]] = tensor.extract_slice %[[COL]][0, 0, 0] [1, 3, 40] [1, 1, 1] : tensor<1x3x45xi8> to tensor<1x3x40xi8>
// CHECK:         return %[[CROP]]
func.func @dilated_conv_d9_lifted_pad(%x: tensor<1x2x40xi8>, %w: tensor<3x2x3x1xi8>, %bias: tensor<3xi32>) -> tensor<1x3x40xi8> {
  %c0_i32 = arith.constant 0 : i32
  %izp = arith.constant -1 : i32
  %izp_i8 = arith.constant -1 : i8
  %scale = arith.constant 1.000000e-03 : bf16
  %oscale = arith.constant 2.000000e-02 : bf16
  %ozp = arith.constant 3.000000e+00 : bf16
  %min = arith.constant -1.280000e+02 : bf16
  %max = arith.constant 1.270000e+02 : bf16
  %padded = tensor.pad %x low[0, 0, 18] high[0, 0, 0] {
  ^bb0(%i: index, %j: index, %k: index):
    tensor.yield %izp_i8 : i8
  } : tensor<1x2x40xi8> to tensor<1x2x58xi8>
  %x4 = tensor.expand_shape %padded [[0], [1], [2, 3]] output_shape [1, 2, 58, 1] : tensor<1x2x58xi8> into tensor<1x2x58x1xi8>
  %acc_empty0 = tensor.empty() : tensor<1x3x40x1xi32>
  %acc_init0 = linalg.fill ins(%c0_i32 : i32) outs(%acc_empty0 : tensor<1x3x40x1xi32>) -> tensor<1x3x40x1xi32>
  %acc0 = linalg.conv_2d_nchw_fchw_q {dilations = dense<[9, 1]> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%x4, %w, %izp, %c0_i32 : tensor<1x2x58x1xi8>, tensor<3x2x3x1xi8>, i32, i32) outs(%acc_init0 : tensor<1x3x40x1xi32>) -> tensor<1x3x40x1xi32>
  %bias_b0 = linalg.broadcast ins(%bias : tensor<3xi32>) outs(%acc_empty0 : tensor<1x3x40x1xi32>) dimensions = [0, 2, 3]
  %with_bias0 = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%acc0, %bias_b0 : tensor<1x3x40x1xi32>, tensor<1x3x40x1xi32>) outs(%acc_empty0 : tensor<1x3x40x1xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<1x3x40x1xi32>
  %collapsed0 = tensor.collapse_shape %with_bias0 [[0], [1], [2, 3]] : tensor<1x3x40x1xi32> into tensor<1x3x40xi32>
  %dq_empty0 = tensor.empty() : tensor<1x3x40xbf16>
  %dq0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%collapsed0 : tensor<1x3x40xi32>) outs(%dq_empty0 : tensor<1x3x40xbf16>) {
  ^bb0(%in: i32, %out: bf16):
    %f = arith.sitofp %in : i32 to bf16
    %m = arith.mulf %f, %scale : bf16
    linalg.yield %m : bf16
  } -> tensor<1x3x40xbf16>
  %q_empty0 = tensor.empty() : tensor<1x3x40xi8>
  %q0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%dq0 : tensor<1x3x40xbf16>) outs(%q_empty0 : tensor<1x3x40xi8>) {
  ^bb0(%in: bf16, %out: i8):
    %d = arith.divf %in, %oscale : bf16
    %r = math.roundeven %d : bf16
    %a = arith.addf %r, %ozp : bf16
    %lo = arith.maximumf %a, %min : bf16
    %hi = arith.minimumf %lo, %max : bf16
    %i = arith.fptosi %hi : bf16 to i8
    linalg.yield %i : i8
  } -> tensor<1x3x40xi8>
  return %q0 : tensor<1x3x40xi8>
}

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// QConv2DConvert takes these: a dilation-3 kernel-3 conv (7 rows after dilation), and a
// transposed conv with kernel 4 and stride 2.
// CHECK-LABEL: func.func @within_hw_limits
// CHECK:         linalg.conv_2d_nchw_fchw_q {dilations = dense<[3, 1]> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%arg0, %arg1, %c-1_i32, %c0_i32 : tensor<1x2x40x1xi8>, tensor<3x2x3x1xi8>, i32, i32)
// CHECK-NOT:     tensor.pad
// CHECK:         linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%{{.+}}, %arg3, %c-1_i32, %c0_i32 : tensor<1x2x13x1xi8>, tensor<3x2x4x1xi8>, i32, i32)
// CHECK-NOT:     tensor.insert_slice {{.*}} [1, 1, 2]
func.func @within_hw_limits(%x: tensor<1x2x40x1xi8>, %w: tensor<3x2x3x1xi8>, %bias: tensor<3xi32>, %w2: tensor<3x2x4x1xi8>, %x2: tensor<2x5xi8>) -> (tensor<1x3x34xi8>, tensor<1x3x10xi8>) {
  %c0_i32 = arith.constant 0 : i32
  %izp = arith.constant -1 : i32
  %scale = arith.constant 1.000000e-03 : bf16
  %oscale = arith.constant 2.000000e-02 : bf16
  %ozp = arith.constant 3.000000e+00 : bf16
  %min = arith.constant -1.280000e+02 : bf16
  %max = arith.constant 1.270000e+02 : bf16
  %acc_empty0 = tensor.empty() : tensor<1x3x34x1xi32>
  %acc_init0 = linalg.fill ins(%c0_i32 : i32) outs(%acc_empty0 : tensor<1x3x34x1xi32>) -> tensor<1x3x34x1xi32>
  %acc0 = linalg.conv_2d_nchw_fchw_q {dilations = dense<[3, 1]> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%x, %w, %izp, %c0_i32 : tensor<1x2x40x1xi8>, tensor<3x2x3x1xi8>, i32, i32) outs(%acc_init0 : tensor<1x3x34x1xi32>) -> tensor<1x3x34x1xi32>
  %bias_b0 = linalg.broadcast ins(%bias : tensor<3xi32>) outs(%acc_empty0 : tensor<1x3x34x1xi32>) dimensions = [0, 2, 3]
  %with_bias0 = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%acc0, %bias_b0 : tensor<1x3x34x1xi32>, tensor<1x3x34x1xi32>) outs(%acc_empty0 : tensor<1x3x34x1xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<1x3x34x1xi32>
  %collapsed0 = tensor.collapse_shape %with_bias0 [[0], [1], [2, 3]] : tensor<1x3x34x1xi32> into tensor<1x3x34xi32>
  %dq_empty0 = tensor.empty() : tensor<1x3x34xbf16>
  %dq0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%collapsed0 : tensor<1x3x34xi32>) outs(%dq_empty0 : tensor<1x3x34xbf16>) {
  ^bb0(%in: i32, %out: bf16):
    %f = arith.sitofp %in : i32 to bf16
    %m = arith.mulf %f, %scale : bf16
    linalg.yield %m : bf16
  } -> tensor<1x3x34xbf16>
  %q_empty0 = tensor.empty() : tensor<1x3x34xi8>
  %q0 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%dq0 : tensor<1x3x34xbf16>) outs(%q_empty0 : tensor<1x3x34xi8>) {
  ^bb0(%in: bf16, %out: i8):
    %d = arith.divf %in, %oscale : bf16
    %r = math.roundeven %d : bf16
    %a = arith.addf %r, %ozp : bf16
    %lo = arith.maximumf %a, %min : bf16
    %hi = arith.minimumf %lo, %max : bf16
    %i = arith.fptosi %hi : bf16 to i8
    linalg.yield %i : i8
  } -> tensor<1x3x34xi8>
  %izp_i8 = arith.constant -1 : i8
  %up_empty = tensor.empty() : tensor<1x2x13x1xi8>
  %up_fill = linalg.fill ins(%izp_i8 : i8) outs(%up_empty : tensor<1x2x13x1xi8>) -> tensor<1x2x13x1xi8>
  %up = tensor.insert_slice %x2 into %up_fill[0, 0, 2, 0] [1, 2, 5, 1] [1, 1, 2, 1] : tensor<2x5xi8> into tensor<1x2x13x1xi8>
  %acc_empty1 = tensor.empty() : tensor<1x3x10x1xi32>
  %acc_init1 = linalg.fill ins(%c0_i32 : i32) outs(%acc_empty1 : tensor<1x3x10x1xi32>) -> tensor<1x3x10x1xi32>
  %acc1 = linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%up, %w2, %izp, %c0_i32 : tensor<1x2x13x1xi8>, tensor<3x2x4x1xi8>, i32, i32) outs(%acc_init1 : tensor<1x3x10x1xi32>) -> tensor<1x3x10x1xi32>
  %bias_b1 = linalg.broadcast ins(%bias : tensor<3xi32>) outs(%acc_empty1 : tensor<1x3x10x1xi32>) dimensions = [0, 2, 3]
  %with_bias1 = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%acc1, %bias_b1 : tensor<1x3x10x1xi32>, tensor<1x3x10x1xi32>) outs(%acc_empty1 : tensor<1x3x10x1xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<1x3x10x1xi32>
  %collapsed1 = tensor.collapse_shape %with_bias1 [[0], [1], [2, 3]] : tensor<1x3x10x1xi32> into tensor<1x3x10xi32>
  %dq_empty1 = tensor.empty() : tensor<1x3x10xbf16>
  %dq1 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%collapsed1 : tensor<1x3x10xi32>) outs(%dq_empty1 : tensor<1x3x10xbf16>) {
  ^bb0(%in: i32, %out: bf16):
    %f = arith.sitofp %in : i32 to bf16
    %m = arith.mulf %f, %scale : bf16
    linalg.yield %m : bf16
  } -> tensor<1x3x10xbf16>
  %q_empty1 = tensor.empty() : tensor<1x3x10xi8>
  %q1 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%dq1 : tensor<1x3x10xbf16>) outs(%q_empty1 : tensor<1x3x10xi8>) {
  ^bb0(%in: bf16, %out: i8):
    %d = arith.divf %in, %oscale : bf16
    %r = math.roundeven %d : bf16
    %a = arith.addf %r, %ozp : bf16
    %lo = arith.maximumf %a, %min : bf16
    %hi = arith.minimumf %lo, %max : bf16
    %i = arith.fptosi %hi : bf16 to i8
    linalg.yield %i : i8
  } -> tensor<1x3x10xi8>
  return %q0, %q1 : tensor<1x3x34xi8>, tensor<1x3x10xi8>
}

// -----

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>

// A depthwise conv1d of the torch frontend: a grouped conv with one channel per group, its bias
// in the init and a collapse of the group and channel dims. A dilation-4 kernel-3 conv (9 rows
// after dilation) on 110 inputs gives 102 outputs: it runs over 28 rows of 4 inputs, after 2 input
// zero points at the end, with 26 rows of outputs (104), and the 2 extra ones are sliced off.
// CHECK-LABEL: func.func @grouped_conv_d4
// CHECK:         %[[PAD:.+]] = tensor.pad %arg0 low[0, 0, 0, 0] high[0, 0, 2, 0]
// CHECK:           tensor.yield %c3_i8 : i8
// CHECK:         %[[FLAT:.+]] = tensor.collapse_shape %[[PAD]] {{\[\[}}0], [1], [2, 3]] : tensor<1x8x112x1xi8> into tensor<1x8x112xi8>
// CHECK:         %[[ROWS:.+]] = tensor.expand_shape %[[FLAT]] {{\[\[}}0], [1], [2, 3, 4]] output_shape [1, 8, 1, 28, 4]
// CHECK:         %[[BIAS:.+]] = linalg.broadcast ins(%arg2 : tensor<8xi32>) outs(%{{.+}} : tensor<1x8x26x4xi32>) dimensions = [0, 2, 3]
// CHECK:         %[[INIT:.+]] = tensor.expand_shape %[[BIAS]] {{\[\[}}0], [1, 2], [3], [4]] output_shape [1, 8, 1, 26, 4]
// CHECK:         %[[CONV:.+]] = linalg.conv_2d_ngchw_gfchw_q {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[ROWS]], %arg1, %c3_i32, %c0_i32 : tensor<1x8x1x28x4xi8>, tensor<8x1x1x3x1xi8>, i32, i32) outs(%[[INIT]] : tensor<1x8x1x26x4xi32>)
// CHECK:         %[[CH:.+]] = tensor.collapse_shape %[[CONV]] {{\[\[}}0], [1, 2], [3], [4]] : tensor<1x8x1x26x4xi32> into tensor<1x8x26x4xi32>
// CHECK:         %[[DQ:.+]] = linalg.generic {{.*}} ins(%[[CH]] : tensor<1x8x26x4xi32>)
// CHECK:         %[[Q:.+]] = linalg.generic {{.*}} ins(%[[DQ]] : tensor<1x8x26x4xbf16>) outs(%{{.+}} : tensor<1x8x26x4xi8>)
// CHECK:         %[[COL:.+]] = tensor.collapse_shape %[[Q]] {{\[\[}}0], [1], [2, 3]] : tensor<1x8x26x4xi8> into tensor<1x8x104xi8>
// CHECK:         %[[CROP:.+]] = tensor.extract_slice %[[COL]][0, 0, 0] [1, 8, 102] [1, 1, 1] : tensor<1x8x104xi8> to tensor<1x8x102xi8>
// CHECK:         return %[[CROP]]
func.func @grouped_conv_d4(%x: tensor<1x8x110x1xi8>, %w: tensor<8x1x1x3x1xi8>, %bias: tensor<8xi32>) -> tensor<1x8x102xi8> {
  %c0_i32 = arith.constant 0 : i32
  %izp = arith.constant 3 : i32
  %scale = arith.constant 1.000000e-03 : bf16
  %oscale = arith.constant 2.000000e-02 : bf16
  %ozp = arith.constant 3.000000e+00 : bf16
  %min = arith.constant -1.280000e+02 : bf16
  %max = arith.constant 1.270000e+02 : bf16
  %x5 = tensor.expand_shape %x [[0], [1, 2], [3], [4]] output_shape [1, 8, 1, 110, 1] : tensor<1x8x110x1xi8> into tensor<1x8x1x110x1xi8>
  %bias_empty = tensor.empty() : tensor<1x8x102x1xi32>
  %bias_b = linalg.broadcast ins(%bias : tensor<8xi32>) outs(%bias_empty : tensor<1x8x102x1xi32>) dimensions = [0, 2, 3]
  %init = tensor.expand_shape %bias_b [[0], [1, 2], [3], [4]] output_shape [1, 8, 1, 102, 1] : tensor<1x8x102x1xi32> into tensor<1x8x1x102x1xi32>
  %acc = linalg.conv_2d_ngchw_gfchw_q {dilations = dense<[4, 1]> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%x5, %w, %izp, %c0_i32 : tensor<1x8x1x110x1xi8>, tensor<8x1x1x3x1xi8>, i32, i32) outs(%init : tensor<1x8x1x102x1xi32>) -> tensor<1x8x1x102x1xi32>
  %collapsed = tensor.collapse_shape %acc [[0], [1, 2], [3, 4]] : tensor<1x8x1x102x1xi32> into tensor<1x8x102xi32>
  %dq_empty = tensor.empty() : tensor<1x8x102xbf16>
  %dq = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%collapsed : tensor<1x8x102xi32>) outs(%dq_empty : tensor<1x8x102xbf16>) {
  ^bb0(%in: i32, %out: bf16):
    %f = arith.sitofp %in : i32 to bf16
    %m = arith.mulf %f, %scale : bf16
    linalg.yield %m : bf16
  } -> tensor<1x8x102xbf16>
  %q_empty = tensor.empty() : tensor<1x8x102xi8>
  %q = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%dq : tensor<1x8x102xbf16>) outs(%q_empty : tensor<1x8x102xi8>) {
  ^bb0(%in: bf16, %out: i8):
    %d = arith.divf %in, %oscale : bf16
    %r = math.roundeven %d : bf16
    %a = arith.addf %r, %ozp : bf16
    %lo = arith.maximumf %a, %min : bf16
    %hi = arith.minimumf %lo, %max : bf16
    %i = arith.fptosi %hi : bf16 to i8
    linalg.yield %i : i8
  } -> tensor<1x8x102xi8>
  return %q : tensor<1x8x102xi8>
}

// -----

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// A "same" 3x3 conv with dilations [4, 1] (9x3 after dilation) on a 6x5 image runs as one
// dilation-1 conv per phase of the dilation: phase p takes the output rows p + 4 * i, which read
// the rows p + 4 * j of the padded image. Each phase reads its rows of the pad's source, padded
// again with the rows and columns it reads of the border, and gets the tail; its i8 result goes
// into the output with a stride of 4 rows.
// CHECK-LABEL: func.func @dilated_conv_phases
// CHECK:         %[[S0:.+]] = tensor.extract_slice %arg0[0, 0, 0, 0] [1, 2, 2, 5] [1, 1, 4, 1] : tensor<1x2x6x5xi8> to tensor<1x2x2x5xi8>
// CHECK:         %[[P0:.+]] = tensor.pad %[[S0]] low[0, 0, 1, 1] high[0, 0, 1, 1]
// CHECK:           tensor.yield %c-1_i8 : i8
// CHECK:         %[[C0:.+]] = linalg.conv_2d_nchw_fchw_q {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[P0]], %arg1, %c-1_i32, %c0_i32 : tensor<1x2x4x7xi8>, tensor<3x2x3x3xi8>, i32, i32) {{.*}} -> tensor<1x3x2x5xi32>
// CHECK:         %[[B0:.+]] = linalg.broadcast ins(%arg2 : tensor<3xi32>) outs(%{{.+}} : tensor<1x3x2x5xi32>) dimensions = [0, 2, 3]
// CHECK:         %[[A0:.+]] = linalg.generic {{.*}} ins(%[[C0]], %[[B0]] : tensor<1x3x2x5xi32>, tensor<1x3x2x5xi32>)
// CHECK:         %[[DQ0:.+]] = linalg.generic {{.*}} ins(%[[A0]] : tensor<1x3x2x5xi32>)
// CHECK:         %[[Q0:.+]] = linalg.generic {{.*}} ins(%[[DQ0]] : tensor<1x3x2x5xbf16>) outs(%{{.+}} : tensor<1x3x2x5xi8>)
// CHECK:         %[[R0:.+]] = tensor.insert_slice %[[Q0]] into %{{.+}}[0, 0, 0, 0] [1, 3, 2, 5] [1, 1, 4, 1] : tensor<1x3x2x5xi8> into tensor<1x3x6x5xi8>
// CHECK:         tensor.extract_slice %arg0[0, 0, 1, 0] [1, 2, 2, 5] [1, 1, 4, 1]
// CHECK:         %[[R1:.+]] = tensor.insert_slice %{{.+}} into %[[R0]][0, 0, 1, 0] [1, 3, 2, 5] [1, 1, 4, 1]
// CHECK:         %[[S2:.+]] = tensor.extract_slice %arg0[0, 0, 2, 0] [1, 2, 1, 5] [1, 1, 4, 1]
// CHECK:         tensor.pad %[[S2]] low[0, 0, 1, 1] high[0, 0, 1, 1]
// CHECK:         %[[R2:.+]] = tensor.insert_slice %{{.+}} into %[[R1]][0, 0, 2, 0] [1, 3, 1, 5] [1, 1, 4, 1]
// CHECK:         tensor.extract_slice %arg0[0, 0, 3, 0] [1, 2, 1, 5] [1, 1, 4, 1]
// CHECK:         %[[R3:.+]] = tensor.insert_slice %{{.+}} into %[[R2]][0, 0, 3, 0] [1, 3, 1, 5] [1, 1, 4, 1]
// CHECK:         return %[[R3]]
func.func @dilated_conv_phases(%x: tensor<1x2x6x5xi8>, %w: tensor<3x2x3x3xi8>, %bias: tensor<3xi32>) -> tensor<1x3x6x5xi8> {
  %c0_i32 = arith.constant 0 : i32
  %c-1_i8 = arith.constant -1 : i8
  %izp = arith.constant -1 : i32
  %scale = arith.constant 1.000000e-03 : bf16
  %oscale = arith.constant 2.000000e-02 : bf16
  %ozp = arith.constant 3.000000e+00 : bf16
  %min = arith.constant -1.280000e+02 : bf16
  %max = arith.constant 1.270000e+02 : bf16
  %padded = tensor.pad %x low[0, 0, 4, 1] high[0, 0, 4, 1] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %c-1_i8 : i8
  } : tensor<1x2x6x5xi8> to tensor<1x2x14x7xi8>
  %acc_empty = tensor.empty() : tensor<1x3x6x5xi32>
  %acc_init = linalg.fill ins(%c0_i32 : i32) outs(%acc_empty : tensor<1x3x6x5xi32>) -> tensor<1x3x6x5xi32>
  %acc = linalg.conv_2d_nchw_fchw_q {dilations = dense<[4, 1]> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%padded, %w, %izp, %c0_i32 : tensor<1x2x14x7xi8>, tensor<3x2x3x3xi8>, i32, i32) outs(%acc_init : tensor<1x3x6x5xi32>) -> tensor<1x3x6x5xi32>
  %bias_b = linalg.broadcast ins(%bias : tensor<3xi32>) outs(%acc_empty : tensor<1x3x6x5xi32>) dimensions = [0, 2, 3]
  %with_bias = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%acc, %bias_b : tensor<1x3x6x5xi32>, tensor<1x3x6x5xi32>) outs(%acc_empty : tensor<1x3x6x5xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<1x3x6x5xi32>
  %dq_empty = tensor.empty() : tensor<1x3x6x5xbf16>
  %dq = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%with_bias : tensor<1x3x6x5xi32>) outs(%dq_empty : tensor<1x3x6x5xbf16>) {
  ^bb0(%in: i32, %out: bf16):
    %f = arith.sitofp %in : i32 to bf16
    %m = arith.mulf %f, %scale : bf16
    linalg.yield %m : bf16
  } -> tensor<1x3x6x5xbf16>
  %q_empty = tensor.empty() : tensor<1x3x6x5xi8>
  %q = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%dq : tensor<1x3x6x5xbf16>) outs(%q_empty : tensor<1x3x6x5xi8>) {
  ^bb0(%in: bf16, %out: i8):
    %d = arith.divf %in, %oscale : bf16
    %r = math.roundeven %d : bf16
    %a = arith.addf %r, %ozp : bf16
    %lo = arith.maximumf %a, %min : bf16
    %hi = arith.minimumf %lo, %max : bf16
    %i = arith.fptosi %hi : bf16 to i8
    linalg.yield %i : i8
  } -> tensor<1x3x6x5xi8>
  return %q : tensor<1x3x6x5xi8>
}

// -----

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// A depthwise conv of the torch frontend (a grouped conv, see @grouped_conv_d4) with dilations
// [1, 4] and no padding: 3 rows of 12 inputs give one row of 4 outputs, one per phase. Each phase
// reads a slice of stride 4 of the image, split into groups again, and gets its bias in its init.
// CHECK-LABEL: func.func @grouped_conv_phases
// CHECK:         %[[S0:.+]] = tensor.extract_slice %arg0[0, 0, 0, 0] [1, 8, 3, 3] [1, 1, 1, 4] : tensor<1x8x3x12xi8> to tensor<1x8x3x3xi8>
// CHECK:         %[[X0:.+]] = tensor.expand_shape %[[S0]] {{\[\[}}0], [1, 2], [3], [4]] output_shape [1, 8, 1, 3, 3]
// CHECK:         %[[B0:.+]] = linalg.broadcast ins(%arg2 : tensor<8xi32>) outs(%{{.+}} : tensor<1x8x1x1xi32>) dimensions = [0, 2, 3]
// CHECK:         %[[I0:.+]] = tensor.expand_shape %[[B0]] {{\[\[}}0], [1, 2], [3], [4]] output_shape [1, 8, 1, 1, 1]
// CHECK:         %[[C0:.+]] = linalg.conv_2d_ngchw_gfchw_q {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[X0]], %arg1, %c3_i32, %c0_i32 : tensor<1x8x1x3x3xi8>, tensor<8x1x1x3x3xi8>, i32, i32) outs(%[[I0]] : tensor<1x8x1x1x1xi32>)
// CHECK:         %[[CH0:.+]] = tensor.collapse_shape %[[C0]] {{\[\[}}0], [1, 2], [3], [4]] : tensor<1x8x1x1x1xi32> into tensor<1x8x1x1xi32>
// CHECK:         %[[DQ0:.+]] = linalg.generic {{.*}} ins(%[[CH0]] : tensor<1x8x1x1xi32>)
// CHECK:         %[[Q0:.+]] = linalg.generic {{.*}} ins(%[[DQ0]] : tensor<1x8x1x1xbf16>) outs(%{{.+}} : tensor<1x8x1x1xi8>)
// CHECK:         %[[R0:.+]] = tensor.insert_slice %[[Q0]] into %{{.+}}[0, 0, 0, 0] [1, 8, 1, 1] [1, 1, 1, 4] : tensor<1x8x1x1xi8> into tensor<1x8x1x4xi8>
// CHECK:         tensor.extract_slice %arg0[0, 0, 0, 1] [1, 8, 3, 3] [1, 1, 1, 4]
// CHECK:         %[[R1:.+]] = tensor.insert_slice %{{.+}} into %[[R0]][0, 0, 0, 1] [1, 8, 1, 1] [1, 1, 1, 4]
// CHECK:         tensor.extract_slice %arg0[0, 0, 0, 2] [1, 8, 3, 3] [1, 1, 1, 4]
// CHECK:         %[[R2:.+]] = tensor.insert_slice %{{.+}} into %[[R1]][0, 0, 0, 2] [1, 8, 1, 1] [1, 1, 1, 4]
// CHECK:         tensor.extract_slice %arg0[0, 0, 0, 3] [1, 8, 3, 3] [1, 1, 1, 4]
// CHECK:         %[[R3:.+]] = tensor.insert_slice %{{.+}} into %[[R2]][0, 0, 0, 3] [1, 8, 1, 1] [1, 1, 1, 4]
// CHECK:         return %[[R3]]
func.func @grouped_conv_phases(%x: tensor<1x8x3x12xi8>, %w: tensor<8x1x1x3x3xi8>, %bias: tensor<8xi32>) -> tensor<1x8x1x4xi8> {
  %c0_i32 = arith.constant 0 : i32
  %izp = arith.constant 3 : i32
  %scale = arith.constant 1.000000e-03 : bf16
  %oscale = arith.constant 2.000000e-02 : bf16
  %ozp = arith.constant 3.000000e+00 : bf16
  %min = arith.constant -1.280000e+02 : bf16
  %max = arith.constant 1.270000e+02 : bf16
  %x5 = tensor.expand_shape %x [[0], [1, 2], [3], [4]] output_shape [1, 8, 1, 3, 12] : tensor<1x8x3x12xi8> into tensor<1x8x1x3x12xi8>
  %bias_empty = tensor.empty() : tensor<1x8x1x4xi32>
  %bias_b = linalg.broadcast ins(%bias : tensor<8xi32>) outs(%bias_empty : tensor<1x8x1x4xi32>) dimensions = [0, 2, 3]
  %init = tensor.expand_shape %bias_b [[0], [1, 2], [3], [4]] output_shape [1, 8, 1, 1, 4] : tensor<1x8x1x4xi32> into tensor<1x8x1x1x4xi32>
  %acc = linalg.conv_2d_ngchw_gfchw_q {dilations = dense<[1, 4]> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%x5, %w, %izp, %c0_i32 : tensor<1x8x1x3x12xi8>, tensor<8x1x1x3x3xi8>, i32, i32) outs(%init : tensor<1x8x1x1x4xi32>) -> tensor<1x8x1x1x4xi32>
  %collapsed = tensor.collapse_shape %acc [[0], [1, 2], [3], [4]] : tensor<1x8x1x1x4xi32> into tensor<1x8x1x4xi32>
  %dq_empty = tensor.empty() : tensor<1x8x1x4xbf16>
  %dq = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%collapsed : tensor<1x8x1x4xi32>) outs(%dq_empty : tensor<1x8x1x4xbf16>) {
  ^bb0(%in: i32, %out: bf16):
    %f = arith.sitofp %in : i32 to bf16
    %m = arith.mulf %f, %scale : bf16
    linalg.yield %m : bf16
  } -> tensor<1x8x1x4xbf16>
  %q_empty = tensor.empty() : tensor<1x8x1x4xi8>
  %q = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%dq : tensor<1x8x1x4xbf16>) outs(%q_empty : tensor<1x8x1x4xi8>) {
  ^bb0(%in: bf16, %out: i8):
    %d = arith.divf %in, %oscale : bf16
    %r = math.roundeven %d : bf16
    %a = arith.addf %r, %ozp : bf16
    %lo = arith.maximumf %a, %min : bf16
    %hi = arith.minimumf %lo, %max : bf16
    %i = arith.fptosi %hi : bf16 to i8
    linalg.yield %i : i8
  } -> tensor<1x8x1x4xi8>
  return %q : tensor<1x8x1x4xi8>
}
