// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-decompose-convs-for-hardware))" | FileCheck %s

// Convs and depthwise convs with one unit spatial axis whose kernel is wider than the HW limit
// after dilation, in the NCHW form of the TFLite frontend (an integer conv, then the zero-point
// correction and the rescale) and of the ONNX frontend (a float conv, then the bias add and the
// truncation to bf16). Each runs as a dilation-1 [K, 1] conv over the input cut into rows of d
// columns, followed by a copy of its tail.

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#ch4 = affine_map<(d0, d1, d2, d3) -> (d1)>

// A dilation-4 kernel-3 depthwise conv (9 taps after dilation) along W, with "same" padding, on
// 102 inputs of 8 channels: it runs over 28 rows of 4 inputs, after the 2 extra inputs that the
// pad of the image gets at its end, with 26 rows of outputs (104), and the 2 extra ones are sliced
// off the i8 result.
// CHECK-LABEL: func.func @depthwise_w_live_i8
// CHECK:         %[[PAD:.+]] = tensor.pad %arg0 low[0, 0, 0, 4] high[0, 0, 0, 6]
// CHECK:           tensor.yield %c-128_i8 : i8
// CHECK:         %[[FLAT:.+]] = tensor.collapse_shape %[[PAD]] {{\[\[}}0], [1], [2, 3]] : tensor<1x8x1x112xi8> into tensor<1x8x112xi8>
// CHECK:         %[[ROWS:.+]] = tensor.expand_shape %[[FLAT]] {{\[\[}}0], [1], [2, 3]] output_shape [1, 8, 28, 4]
// CHECK:         %[[W:.+]] = tensor.collapse_shape %arg1 {{\[\[}}0], [1, 2]] : tensor<8x1x3xi8> into tensor<8x3xi8>
// CHECK:         %[[WROWS:.+]] = tensor.expand_shape %[[W]] {{\[\[}}0], [1, 2]] output_shape [8, 3, 1]
// CHECK:         %[[INIT:.+]] = linalg.fill {{.*}} -> tensor<1x8x26x4xi32>
// CHECK:         %[[CONV:.+]] = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[ROWS]], %[[WROWS]] : tensor<1x8x28x4xi8>, tensor<8x3x1xi8>) outs(%[[INIT]] : tensor<1x8x26x4xi32>)
// CHECK:         %[[ZP:.+]] = linalg.generic {{.*}} ins(%[[CONV]], %arg2 : tensor<1x8x26x4xi32>, tensor<8xi32>)
// CHECK:         %[[Q:.+]] = linalg.generic {{.*}} ins(%[[ZP]], %arg3 : tensor<1x8x26x4xi32>, tensor<8xi32>) outs(%{{.+}} : tensor<1x8x26x4xi8>)
// CHECK:         %[[COL:.+]] = tensor.collapse_shape %[[Q]] {{\[\[}}0], [1], [2, 3]] : tensor<1x8x26x4xi8> into tensor<1x8x104xi8>
// CHECK:         %[[CROP:.+]] = tensor.extract_slice %[[COL]][0, 0, 0] [1, 8, 102] [1, 1, 1]
// CHECK:         %[[OUT:.+]] = tensor.expand_shape %[[CROP]] {{\[\[}}0], [1], [2, 3]] output_shape [1, 8, 1, 102]
// CHECK:         return %[[OUT]]
func.func @depthwise_w_live_i8(%x: tensor<1x8x1x102xi8>, %w: tensor<8x1x3xi8>, %wsum: tensor<8xi32>, %mult: tensor<8xi32>) -> tensor<1x8x1x102xi8> {
  %c0_i32 = arith.constant 0 : i32
  %c7_i32 = arith.constant 7 : i32
  %c-128_i8 = arith.constant -128 : i8
  %c-128_i32 = arith.constant -128 : i32
  %c127_i32 = arith.constant 127 : i32
  %padded = tensor.pad %x low[0, 0, 0, 4] high[0, 0, 0, 4] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %c-128_i8 : i8
  } : tensor<1x8x1x102xi8> to tensor<1x8x1x110xi8>
  %empty = tensor.empty() : tensor<1x8x1x102xi32>
  %init = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<1x8x1x102xi32>) -> tensor<1x8x1x102xi32>
  %conv = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<[1, 4]> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%padded, %w : tensor<1x8x1x110xi8>, tensor<8x1x3xi8>) outs(%init : tensor<1x8x1x102xi32>) -> tensor<1x8x1x102xi32>
  %zp = linalg.generic {indexing_maps = [#id4, #ch4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%conv, %wsum : tensor<1x8x1x102xi32>, tensor<8xi32>) outs(%empty : tensor<1x8x1x102xi32>) {
  ^bb0(%in: i32, %s: i32, %out: i32):
    %m = arith.muli %s, %c-128_i32 : i32
    %r = arith.subi %in, %m : i32
    linalg.yield %r : i32
  } -> tensor<1x8x1x102xi32>
  %q_empty = tensor.empty() : tensor<1x8x1x102xi8>
  %q = linalg.generic {indexing_maps = [#id4, #ch4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%zp, %mult : tensor<1x8x1x102xi32>, tensor<8xi32>) outs(%q_empty : tensor<1x8x1x102xi8>) {
  ^bb0(%in: i32, %m: i32, %out: i8):
    %p = arith.muli %in, %m : i32
    %s = arith.shrsi %p, %c7_i32 : i32
    %lo = arith.maxsi %s, %c-128_i32 : i32
    %hi = arith.minsi %lo, %c127_i32 : i32
    %t = arith.trunci %hi : i32 to i8
    linalg.yield %t : i8
  } -> tensor<1x8x1x102xi8>
  return %q : tensor<1x8x1x102xi8>
}

// -----

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#ch4 = affine_map<(d0, d1, d2, d3) -> (d1)>

// A dilation-4 kernel-3 conv along W, unpadded, on 110 inputs: 102 outputs. The bias, broadcast
// by a linalg.generic, is built again for the 26 rows of 4 outputs. The input has no pad: it gets
// 2 zeros at the end.
// CHECK-LABEL: func.func @conv_w_live_i8
// CHECK:         %[[PAD:.+]] = tensor.pad %arg0 low[0, 0, 0, 0] high[0, 0, 0, 2]
// CHECK:         %[[FLAT:.+]] = tensor.collapse_shape %[[PAD]] {{\[\[}}0], [1], [2, 3]] : tensor<1x8x1x112xi8> into tensor<1x8x112xi8>
// CHECK:         %[[ROWS:.+]] = tensor.expand_shape %[[FLAT]] {{\[\[}}0], [1], [2, 3]] output_shape [1, 8, 28, 4]
// CHECK:         %[[W:.+]] = tensor.collapse_shape %arg1 {{\[\[}}0], [1], [2, 3]] : tensor<4x8x1x3xi8> into tensor<4x8x3xi8>
// CHECK:         %[[WROWS:.+]] = tensor.expand_shape %[[W]] {{\[\[}}0], [1], [2, 3]] output_shape [4, 8, 3, 1]
// CHECK:         %[[CONV:.+]] = linalg.conv_2d_nchw_fchw {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[ROWS]], %[[WROWS]] : tensor<1x8x28x4xi8>, tensor<4x8x3x1xi8>) outs(%{{.+}} : tensor<1x4x26x4xi32>)
// CHECK:         %[[BIAS:.+]] = linalg.generic {{.*}} ins(%arg2 : tensor<4xi32>) outs(%{{.+}} : tensor<1x4x26x4xi32>)
// CHECK:         %[[ADD:.+]] = linalg.generic {{.*}} ins(%[[CONV]], %[[BIAS]] : tensor<1x4x26x4xi32>, tensor<1x4x26x4xi32>)
// CHECK:         %[[Q:.+]] = linalg.generic {{.*}} ins(%[[ADD]] : tensor<1x4x26x4xi32>) outs(%{{.+}} : tensor<1x4x26x4xi8>)
// CHECK:         %[[COL:.+]] = tensor.collapse_shape %[[Q]] {{\[\[}}0], [1], [2, 3]] : tensor<1x4x26x4xi8> into tensor<1x4x104xi8>
// CHECK:         %[[CROP:.+]] = tensor.extract_slice %[[COL]][0, 0, 0] [1, 4, 102] [1, 1, 1]
// CHECK:         tensor.expand_shape %[[CROP]] {{\[\[}}0], [1], [2, 3]] output_shape [1, 4, 1, 102]
func.func @conv_w_live_i8(%x: tensor<1x8x1x110xi8>, %w: tensor<4x8x1x3xi8>, %bias: tensor<4xi32>) -> tensor<1x4x1x102xi8> {
  %c0_i32 = arith.constant 0 : i32
  %c7_i32 = arith.constant 7 : i32
  %c-128_i32 = arith.constant -128 : i32
  %c127_i32 = arith.constant 127 : i32
  %empty = tensor.empty() : tensor<1x4x1x102xi32>
  %init = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<1x4x1x102xi32>) -> tensor<1x4x1x102xi32>
  %conv = linalg.conv_2d_nchw_fchw {dilations = dense<[1, 4]> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%x, %w : tensor<1x8x1x110xi8>, tensor<4x8x1x3xi8>) outs(%init : tensor<1x4x1x102xi32>) -> tensor<1x4x1x102xi32>
  %bias_b = linalg.generic {indexing_maps = [#ch4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%bias : tensor<4xi32>) outs(%empty : tensor<1x4x1x102xi32>) {
  ^bb0(%in: i32, %out: i32):
    linalg.yield %in : i32
  } -> tensor<1x4x1x102xi32>
  %add = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%conv, %bias_b : tensor<1x4x1x102xi32>, tensor<1x4x1x102xi32>) outs(%empty : tensor<1x4x1x102xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %r = arith.addi %in, %b : i32
    linalg.yield %r : i32
  } -> tensor<1x4x1x102xi32>
  %q_empty = tensor.empty() : tensor<1x4x1x102xi8>
  %q = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%add : tensor<1x4x1x102xi32>) outs(%q_empty : tensor<1x4x1x102xi8>) {
  ^bb0(%in: i32, %out: i8):
    %s = arith.shrsi %in, %c7_i32 : i32
    %lo = arith.maxsi %s, %c-128_i32 : i32
    %hi = arith.minsi %lo, %c127_i32 : i32
    %t = arith.trunci %hi : i32 to i8
    linalg.yield %t : i8
  } -> tensor<1x4x1x102xi8>
  return %q : tensor<1x4x1x102xi8>
}

// -----

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>

// A bf16 dilation-4 kernel-3 depthwise conv along H (a depthwise conv1d of the ONNX frontend, its
// length on H) with "same" padding, on 100 inputs: it runs over 27 rows of 4 inputs, 25 rows of
// outputs, with nothing to pad or slice off.
// CHECK-LABEL: func.func @depthwise_h_live_bf16
// CHECK:         %[[PAD:.+]] = tensor.pad %arg0 low[0, 0, 4, 0] high[0, 0, 4, 0]
// CHECK:         %[[FLAT:.+]] = tensor.collapse_shape %[[PAD]] {{\[\[}}0], [1], [2, 3]] : tensor<1x8x108x1xbf16> into tensor<1x8x108xbf16>
// CHECK:         %[[ROWS:.+]] = tensor.expand_shape %[[FLAT]] {{\[\[}}0], [1], [2, 3]] output_shape [1, 8, 27, 4]
// CHECK:         %[[CONV:.+]] = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[ROWS]], %arg1 : tensor<1x8x27x4xbf16>, tensor<8x3x1xbf16>) outs(%{{.+}} : tensor<1x8x25x4xf32>)
// CHECK:         %[[BIAS:.+]] = linalg.broadcast ins(%arg2 : tensor<8xf32>) outs(%{{.+}} : tensor<1x8x25x4xf32>) dimensions = [0, 2, 3]
// CHECK:         %[[ADD:.+]] = linalg.generic {{.*}} ins(%[[CONV]], %[[BIAS]] : tensor<1x8x25x4xf32>, tensor<1x8x25x4xf32>)
// CHECK:         %[[T:.+]] = linalg.generic {{.*}} ins(%[[ADD]] : tensor<1x8x25x4xf32>) outs(%{{.+}} : tensor<1x8x25x4xbf16>)
// CHECK:         %[[COL:.+]] = tensor.collapse_shape %[[T]] {{\[\[}}0], [1], [2, 3]] : tensor<1x8x25x4xbf16> into tensor<1x8x100xbf16>
// CHECK-NOT:     tensor.extract_slice
// CHECK:         tensor.expand_shape %[[COL]] {{\[\[}}0], [1], [2, 3]] output_shape [1, 8, 100, 1]
func.func @depthwise_h_live_bf16(%x: tensor<1x8x100x1xbf16>, %w: tensor<8x3x1xbf16>, %bias: tensor<8xf32>) -> tensor<1x8x100x1xbf16> {
  %zero_bf16 = arith.constant 0.000000e+00 : bf16
  %zero = arith.constant 0.000000e+00 : f32
  %padded = tensor.pad %x low[0, 0, 4, 0] high[0, 0, 4, 0] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %zero_bf16 : bf16
  } : tensor<1x8x100x1xbf16> to tensor<1x8x108x1xbf16>
  %empty = tensor.empty() : tensor<1x8x100x1xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x8x100x1xf32>) -> tensor<1x8x100x1xf32>
  %conv = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<[4, 1]> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%padded, %w : tensor<1x8x108x1xbf16>, tensor<8x3x1xbf16>) outs(%init : tensor<1x8x100x1xf32>) -> tensor<1x8x100x1xf32>
  %bias_b = linalg.broadcast ins(%bias : tensor<8xf32>) outs(%empty : tensor<1x8x100x1xf32>) dimensions = [0, 2, 3]
  %add = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%conv, %bias_b : tensor<1x8x100x1xf32>, tensor<1x8x100x1xf32>) outs(%empty : tensor<1x8x100x1xf32>) {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %r = arith.addf %in, %b : f32
    linalg.yield %r : f32
  } -> tensor<1x8x100x1xf32>
  %t_empty = tensor.empty() : tensor<1x8x100x1xbf16>
  %t = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%add : tensor<1x8x100x1xf32>) outs(%t_empty : tensor<1x8x100x1xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %r = arith.truncf %in : f32 to bf16
    linalg.yield %r : bf16
  } -> tensor<1x8x100x1xbf16>
  return %t : tensor<1x8x100x1xbf16>
}

// -----

// The 1-D depthwise lowering takes a W-live depthwise conv whose channels are whole blocks (32
// int8 channels): it is kept.
// CHECK-LABEL: func.func @depthwise_w_live_i8_whole_blocks
// CHECK:         linalg.depthwise_conv_2d_nchw_chw {dilations = dense<[1, 4]> : tensor<2xi64>
// CHECK-SAME:      tensor<1x32x1x108xi8>
func.func @depthwise_w_live_i8_whole_blocks(%x: tensor<1x32x1x100xi8>, %w: tensor<32x1x3xi8>) -> tensor<1x32x1x100xi8> {
  %c0_i32 = arith.constant 0 : i32
  %c0_i8 = arith.constant 0 : i8
  %padded = tensor.pad %x low[0, 0, 0, 4] high[0, 0, 0, 4] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %c0_i8 : i8
  } : tensor<1x32x1x100xi8> to tensor<1x32x1x108xi8>
  %empty = tensor.empty() : tensor<1x32x1x100xi32>
  %init = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<1x32x1x100xi32>) -> tensor<1x32x1x100xi32>
  %conv = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<[1, 4]> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%padded, %w : tensor<1x32x1x108xi8>, tensor<32x1x3xi8>) outs(%init : tensor<1x32x1x100xi32>) -> tensor<1x32x1x100xi32>
  %q_empty = tensor.empty() : tensor<1x32x1x100xi8>
  %q = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%conv : tensor<1x32x1x100xi32>) outs(%q_empty : tensor<1x32x1x100xi8>) {
  ^bb0(%in: i32, %out: i8):
    %t = arith.trunci %in : i32 to i8
    linalg.yield %t : i8
  } -> tensor<1x32x1x100xi8>
  return %q : tensor<1x32x1x100xi8>
}
