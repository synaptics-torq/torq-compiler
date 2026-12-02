// RUN: iree-opt %s --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-optimize-linalg-for-torq))" | FileCheck %s

#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#ch3 = affine_map<(d0, d1, d2) -> (d2)>
#ch4 = affine_map<(d0, d1, d2, d3) -> (d3)>
#zero3 = affine_map<(d0, d1, d2) -> (0)>

// Slice between a quantized conv and its tail (bias add, zero-point correction, rescale).
// The rescale also reads a unit-dim input (#zero3). The slice moves below all three ops and
// stops before the op after the rescale.
// CHECK-LABEL: func.func @slice_between_conv_and_tail
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-NOT:     tensor.extract_slice
// CHECK:         %[[BIAS:.+]] = linalg.generic {{.*}} ins(%[[ACC]], %arg2 : tensor<1x8x8x6xi32>, tensor<1x8x8x6xi32>)
// CHECK:           arith.addi
// CHECK:         %[[IZP:.+]] = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d3)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>]
// CHECK-SAME:      ins(%[[BIAS]], %arg3 : tensor<1x8x8x6xi32>, tensor<6xi32>)
// CHECK:           arith.subi
// CHECK:         %[[RESCALED:.+]] = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d3)>, affine_map<(d0, d1, d2, d3) -> (0)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>]
// CHECK-SAME:      ins(%[[IZP]], %arg4, %arg5 : tensor<1x8x8x6xi32>, tensor<6xi32>, tensor<1xi8>)
// CHECK:           tosa.apply_scale
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[RESCALED]][0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi8> to tensor<7x7x6xi8>
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]] : tensor<7x7x6xi8>)
// CHECK-NOT:     tensor.extract_slice
func.func @slice_between_conv_and_tail(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>, %bias: tensor<1x8x8x6xi32>, %weight_sum: tensor<6xi32>, %multiplier: tensor<6xi32>, %shift: tensor<1xi8>) -> tensor<7x7x6xi32> {
  %c-128 = arith.constant -128 : i32
  %c127 = arith.constant 127 : i32
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %bias_slice = tensor.extract_slice %bias[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %empty_i32 = tensor.empty() : tensor<7x7x6xi32>
  %with_bias = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice, %bias_slice : tensor<7x7x6xi32>, tensor<7x7x6xi32>) outs(%empty_i32 : tensor<7x7x6xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<7x7x6xi32>
  %corrected = linalg.generic {indexing_maps = [#id3, #ch3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%with_bias, %weight_sum : tensor<7x7x6xi32>, tensor<6xi32>) outs(%empty_i32 : tensor<7x7x6xi32>) {
  ^bb0(%in: i32, %w: i32, %out: i32):
    %zp = arith.muli %w, %c-128 : i32
    %diff = arith.subi %in, %zp : i32
    linalg.yield %diff : i32
  } -> tensor<7x7x6xi32>
  %empty_i8 = tensor.empty() : tensor<7x7x6xi8>
  %rescaled = linalg.generic {indexing_maps = [#id3, #ch3, #zero3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%corrected, %multiplier, %shift : tensor<7x7x6xi32>, tensor<6xi32>, tensor<1xi8>) outs(%empty_i8 : tensor<7x7x6xi8>) {
  ^bb0(%in: i32, %m: i32, %s: i8, %out: i8):
    %scaled = tosa.apply_scale %in, %m, %s rounding_mode<DOUBLE_ROUND> : (i32, i32, i8) -> i32
    %low = arith.maxsi %scaled, %c-128 : i32
    %high = arith.minsi %low, %c127 : i32
    %narrow = arith.trunci %high : i32 to i8
    linalg.yield %narrow : i8
  } -> tensor<7x7x6xi8>
  %widened = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%rescaled : tensor<7x7x6xi8>) outs(%empty_i32 : tensor<7x7x6xi32>) {
  ^bb0(%in: i8, %out: i32):
    %wide = arith.extsi %in : i8 to i32
    %offset = arith.subi %wide, %c-128 : i32
    linalg.yield %offset : i32
  } -> tensor<7x7x6xi32>
  return %widened : tensor<7x7x6xi32>
}

// Tail op with permuted loops: per-column input moves from loop d0 to loop d2.
// CHECK-LABEL: func.func @tail_op_permutes_loops
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[NARROWED:.+]] = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>, affine_map<(d0, d1, d2, d3) -> (d2)>, affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>]
// CHECK-SAME:      ins(%[[ACC]], %arg2 : tensor<1x8x8x6xi32>, tensor<8xi32>)
// CHECK:         tensor.extract_slice %[[NARROWED]][0, 0, 0, 0] [1, 7, 8, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi8> to tensor<7x8x6xi8>
func.func @tail_op_permutes_loops(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>, %per_column: tensor<8xi32>) -> tensor<7x8x6xi8> {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 8, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x8x6xi32>
  %empty_i8 = tensor.empty() : tensor<7x8x6xi8>
  %narrowed = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d0, d2)>, affine_map<(d0, d1, d2) -> (d0)>, affine_map<(d0, d1, d2) -> (d1, d0, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice, %per_column : tensor<7x8x6xi32>, tensor<8xi32>) outs(%empty_i8 : tensor<7x8x6xi8>) {
  ^bb0(%in: i32, %c: i32, %out: i8):
    %sum = arith.addi %in, %c : i32
    %narrow = arith.trunci %sum : i32 to i8
    linalg.yield %narrow : i8
  } -> tensor<7x8x6xi8>
  return %narrowed : tensor<7x8x6xi8>
}

// Rank-preserving slice that crops one dimension (SinkExtractSliceThroughElementwisePattern
// can move it below the bias add first; then this pattern moves it below the rest).
// CHECK-LABEL: func.func @slice_crops_one_dimension
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[BIAS:.+]] = linalg.generic {{.*}} ins(%[[ACC]], %arg2 : tensor<1x8x8x6xi32>, tensor<1x8x8x6xi32>)
// CHECK:         %[[NARROWED:.+]] = linalg.generic {{.*}} ins(%[[BIAS]], %arg3 : tensor<1x8x8x6xi32>, tensor<6xi32>)
// CHECK:         tensor.extract_slice %[[NARROWED]][0, 0, 0, 0] [1, 8, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi8> to tensor<1x8x7x6xi8>
func.func @slice_crops_one_dimension(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>, %bias: tensor<1x8x8x6xi32>, %per_channel: tensor<6xi32>) -> tensor<1x8x7x6xi8> {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 8, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<1x8x7x6xi32>
  %bias_slice = tensor.extract_slice %bias[0, 0, 0, 0] [1, 8, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<1x8x7x6xi32>
  %empty_i32 = tensor.empty() : tensor<1x8x7x6xi32>
  %with_bias = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%acc_slice, %bias_slice : tensor<1x8x7x6xi32>, tensor<1x8x7x6xi32>) outs(%empty_i32 : tensor<1x8x7x6xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<1x8x7x6xi32>
  %empty_i8 = tensor.empty() : tensor<1x8x7x6xi8>
  %narrowed = linalg.generic {indexing_maps = [#id4, #ch4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%with_bias, %per_channel : tensor<1x8x7x6xi32>, tensor<6xi32>) outs(%empty_i8 : tensor<1x8x7x6xi8>) {
  ^bb0(%in: i32, %c: i32, %out: i8):
    %diff = arith.subi %in, %c : i32
    %narrow = arith.trunci %diff : i32 to i8
    linalg.yield %narrow : i8
  } -> tensor<1x8x7x6xi8>
  return %narrowed : tensor<1x8x7x6xi8>
}

// Non-zero offsets in batch, H, and W (drops a batch dim of size 2).
// CHECK-LABEL: func.func @slice_has_offsets
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK-NOT:     tensor.extract_slice
// CHECK:         %[[BIAS:.+]] = linalg.generic {{.*}} ins(%[[ACC]], %arg2 : tensor<2x8x8x6xi32>, tensor<2x8x8x6xi32>)
// CHECK:         %[[NARROWED:.+]] = linalg.generic {{.*}} ins(%[[BIAS]], %arg3 : tensor<2x8x8x6xi32>, tensor<6xi32>)
// CHECK:         tensor.extract_slice %[[NARROWED]][1, 1, 1, 0] [1, 6, 6, 6] [1, 1, 1, 1] : tensor<2x8x8x6xi8> to tensor<6x6x6xi8>
// CHECK-NOT:     tensor.extract_slice
func.func @slice_has_offsets(%input: tensor<2x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>, %bias: tensor<2x8x8x6xi32>, %per_channel: tensor<6xi32>) -> tensor<6x6x6xi8> {
  %acc_empty = tensor.empty() : tensor<2x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<2x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<2x8x8x6xi32>) -> tensor<2x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[1, 1, 1, 0] [1, 6, 6, 6] [1, 1, 1, 1] : tensor<2x8x8x6xi32> to tensor<6x6x6xi32>
  %bias_slice = tensor.extract_slice %bias[1, 1, 1, 0] [1, 6, 6, 6] [1, 1, 1, 1] : tensor<2x8x8x6xi32> to tensor<6x6x6xi32>
  %empty_i32 = tensor.empty() : tensor<6x6x6xi32>
  %with_bias = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice, %bias_slice : tensor<6x6x6xi32>, tensor<6x6x6xi32>) outs(%empty_i32 : tensor<6x6x6xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<6x6x6xi32>
  %empty_i8 = tensor.empty() : tensor<6x6x6xi8>
  %narrowed = linalg.generic {indexing_maps = [#id3, #ch3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%with_bias, %per_channel : tensor<6x6x6xi32>, tensor<6xi32>) outs(%empty_i8 : tensor<6x6x6xi8>) {
  ^bb0(%in: i32, %c: i32, %out: i8):
    %diff = arith.subi %in, %c : i32
    %narrow = arith.trunci %diff : i32 to i8
    linalg.yield %narrow : i8
  } -> tensor<6x6x6xi8>
  return %narrowed : tensor<6x6x6xi8>
}

// Negative: source is not a convolution accumulator.
// CHECK-LABEL: func.func @slice_of_other_tensor
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %arg0
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]], %arg1 : tensor<7x7x6xi32>, tensor<6xi32>)
func.func @slice_of_other_tensor(%data: tensor<1x8x8x6xi32>, %scale: tensor<6xi32>) -> tensor<7x7x6xi32> {
  %data_slice = tensor.extract_slice %data[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %empty = tensor.empty() : tensor<7x7x6xi32>
  %result = linalg.generic {indexing_maps = [#id3, #ch3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%data_slice, %scale : tensor<7x7x6xi32>, tensor<6xi32>) outs(%empty : tensor<7x7x6xi32>) {
  ^bb0(%in: i32, %s: i32, %out: i32):
    %diff = arith.subi %in, %s : i32
    linalg.yield %diff : i32
  } -> tensor<7x7x6xi32>
  return %result : tensor<7x7x6xi32>
}

// Negative: another input has only the sliced shape.
// CHECK-LABEL: func.func @other_input_has_sliced_shape
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[ACC]]
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]], %arg2 : tensor<7x7x6xi32>, tensor<7x7x6xi32>)
func.func @other_input_has_sliced_shape(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>, %bias: tensor<7x7x6xi32>) -> tensor<7x7x6xi8> {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %empty_i8 = tensor.empty() : tensor<7x7x6xi8>
  %narrowed = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice, %bias : tensor<7x7x6xi32>, tensor<7x7x6xi32>) outs(%empty_i8 : tensor<7x7x6xi8>) {
  ^bb0(%in: i32, %b: i32, %out: i8):
    %sum = arith.addi %in, %b : i32
    %narrow = arith.trunci %sum : i32 to i8
    linalg.yield %narrow : i8
  } -> tensor<7x7x6xi8>
  return %narrowed : tensor<7x7x6xi8>
}

// Negative: accumulator has two users.
// CHECK-LABEL: func.func @accumulator_has_two_users
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[ACC]]
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]] : tensor<7x7x6xi32>)
func.func @accumulator_has_two_users(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>) -> (tensor<7x7x6xi8>, tensor<1x8x8x6xi32>) {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %empty_i8 = tensor.empty() : tensor<7x7x6xi8>
  %narrowed = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice : tensor<7x7x6xi32>) outs(%empty_i8 : tensor<7x7x6xi8>) {
  ^bb0(%in: i32, %out: i8):
    %narrow = arith.trunci %in : i32 to i8
    linalg.yield %narrow : i8
  } -> tensor<7x7x6xi8>
  return %narrowed, %acc : tensor<7x7x6xi8>, tensor<1x8x8x6xi32>
}

// Negative: slice has two users.
// CHECK-LABEL: func.func @slice_has_two_users
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[ACC]]
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]] : tensor<7x7x6xi32>)
func.func @slice_has_two_users(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>) -> (tensor<7x7x6xi8>, tensor<7x7x6xi32>) {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %empty_i8 = tensor.empty() : tensor<7x7x6xi8>
  %narrowed = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice : tensor<7x7x6xi32>) outs(%empty_i8 : tensor<7x7x6xi8>) {
  ^bb0(%in: i32, %out: i8):
    %narrow = arith.trunci %in : i32 to i8
    linalg.yield %narrow : i8
  } -> tensor<7x7x6xi8>
  return %narrowed, %acc_slice : tensor<7x7x6xi8>, tensor<7x7x6xi32>
}

// Negative: slice can move below bias add, but not below per-channel rescale (crops channels).
// CHECK-LABEL: func.func @slice_cannot_move_below_whole_tail
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[ACC]]
// CHECK:         %[[BIAS_SLICE:.+]] = tensor.extract_slice %arg2
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]], %[[BIAS_SLICE]] : tensor<1x7x8x3xi32>, tensor<1x7x8x3xi32>)
func.func @slice_cannot_move_below_whole_tail(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>, %bias: tensor<1x8x8x6xi32>, %per_channel: tensor<3xi32>) -> tensor<1x7x8x3xi8> {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 8, 3] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<1x7x8x3xi32>
  %bias_slice = tensor.extract_slice %bias[0, 0, 0, 0] [1, 7, 8, 3] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<1x7x8x3xi32>
  %empty_i32 = tensor.empty() : tensor<1x7x8x3xi32>
  %with_bias = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%acc_slice, %bias_slice : tensor<1x7x8x3xi32>, tensor<1x7x8x3xi32>) outs(%empty_i32 : tensor<1x7x8x3xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<1x7x8x3xi32>
  %empty_i8 = tensor.empty() : tensor<1x7x8x3xi8>
  %narrowed = linalg.generic {indexing_maps = [#id4, #ch4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%with_bias, %per_channel : tensor<1x7x8x3xi32>, tensor<3xi32>) outs(%empty_i8 : tensor<1x7x8x3xi8>) {
  ^bb0(%in: i32, %c: i32, %out: i8):
    %diff = arith.subi %in, %c : i32
    %narrow = arith.trunci %diff : i32 to i8
    linalg.yield %narrow : i8
  } -> tensor<1x7x8x3xi8>
  return %narrowed : tensor<1x7x8x3xi8>
}

// Negative: no op narrows the accumulator type.
// CHECK-LABEL: func.func @tail_has_no_end
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[ACC]]
// CHECK:         %[[BIAS_SLICE:.+]] = tensor.extract_slice %arg2
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]], %[[BIAS_SLICE]] : tensor<7x7x6xi32>, tensor<7x7x6xi32>)
func.func @tail_has_no_end(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>, %bias: tensor<1x8x8x6xi32>) -> tensor<7x7x6xi32> {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %bias_slice = tensor.extract_slice %bias[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %empty_i32 = tensor.empty() : tensor<7x7x6xi32>
  %with_bias = linalg.generic {indexing_maps = [#id3, #id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice, %bias_slice : tensor<7x7x6xi32>, tensor<7x7x6xi32>) outs(%empty_i32 : tensor<7x7x6xi32>) {
  ^bb0(%in: i32, %b: i32, %out: i32):
    %sum = arith.addi %in, %b : i32
    linalg.yield %sum : i32
  } -> tensor<7x7x6xi32>
  return %with_bias : tensor<7x7x6xi32>
}

// Negative: tail ends in a float conversion, not a narrower integer.
// CHECK-LABEL: func.func @tail_ends_at_float
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[ACC]]
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]] : tensor<7x7x6xi32>)
func.func @tail_ends_at_float(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>) -> tensor<7x7x6xf32> {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %empty_f32 = tensor.empty() : tensor<7x7x6xf32>
  %converted = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice : tensor<7x7x6xi32>) outs(%empty_f32 : tensor<7x7x6xf32>) {
  ^bb0(%in: i32, %out: f32):
    %float = arith.sitofp %in : i32 to f32
    linalg.yield %float : f32
  } -> tensor<7x7x6xf32>
  return %converted : tensor<7x7x6xf32>
}

// Negative: tail body contains an op that can fail (arith.divsi).
// CHECK-LABEL: func.func @tail_op_can_fail
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[ACC]]
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]], %arg2 : tensor<7x7x6xi32>, tensor<6xi32>)
func.func @tail_op_can_fail(%input: tensor<1x8x8x4xi8>, %weights: tensor<1x1x4x6xi8>, %divisor: tensor<6xi32>) -> tensor<7x7x6xi8> {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xi32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xi8>, tensor<1x1x4x6xi8>) outs(%acc_empty : tensor<1x8x8x6xi32>) -> tensor<1x8x8x6xi32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi32> to tensor<7x7x6xi32>
  %empty_i8 = tensor.empty() : tensor<7x7x6xi8>
  %narrowed = linalg.generic {indexing_maps = [#id3, #ch3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice, %divisor : tensor<7x7x6xi32>, tensor<6xi32>) outs(%empty_i8 : tensor<7x7x6xi8>) {
  ^bb0(%in: i32, %d: i32, %out: i8):
    %quotient = arith.divsi %in, %d : i32
    %narrow = arith.trunci %quotient : i32 to i8
    linalg.yield %narrow : i8
  } -> tensor<7x7x6xi8>
  return %narrowed : tensor<7x7x6xi8>
}

// Negative: float convolution (not a wider integer accumulator).
// CHECK-LABEL: func.func @float_convolution
// CHECK:         %[[ACC:.+]] = linalg.conv_2d_nhwc_hwcf
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[ACC]]
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]], %arg2 : tensor<7x7x6xf32>, tensor<6xf32>)
func.func @float_convolution(%input: tensor<1x8x8x4xf32>, %weights: tensor<1x1x4x6xf32>, %bias: tensor<6xf32>) -> tensor<7x7x6xbf16> {
  %acc_empty = tensor.empty() : tensor<1x8x8x6xf32>
  %acc = linalg.conv_2d_nhwc_hwcf {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %weights : tensor<1x8x8x4xf32>, tensor<1x1x4x6xf32>) outs(%acc_empty : tensor<1x8x8x6xf32>) -> tensor<1x8x8x6xf32>
  %acc_slice = tensor.extract_slice %acc[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xf32> to tensor<7x7x6xf32>
  %empty = tensor.empty() : tensor<7x7x6xbf16>
  %narrowed = linalg.generic {indexing_maps = [#id3, #ch3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%acc_slice, %bias : tensor<7x7x6xf32>, tensor<6xf32>) outs(%empty : tensor<7x7x6xbf16>) {
  ^bb0(%in: f32, %b: f32, %out: bf16):
    %sum = arith.addf %in, %b : f32
    %narrow = arith.truncf %sum : f32 to bf16
    linalg.yield %narrow : bf16
  } -> tensor<7x7x6xbf16>
  return %narrowed : tensor<7x7x6xbf16>
}

// Negative: max pooling (result type is not wider than input type).
// CHECK-LABEL: func.func @max_pooling
// CHECK:         %[[POOLED:.+]] = linalg.pooling_nhwc_max
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[POOLED]]
// CHECK:         linalg.generic {{.*}} ins(%[[SLICE]] : tensor<7x7x6xi8>)
func.func @max_pooling(%input: tensor<1x9x9x6xi8>) -> tensor<7x7x6xi32> {
  %window = tensor.empty() : tensor<2x2xi8>
  %pooled_empty = tensor.empty() : tensor<1x8x8x6xi8>
  %pooled = linalg.pooling_nhwc_max {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%input, %window : tensor<1x9x9x6xi8>, tensor<2x2xi8>) outs(%pooled_empty : tensor<1x8x8x6xi8>) -> tensor<1x8x8x6xi8>
  %pooled_slice = tensor.extract_slice %pooled[0, 0, 0, 0] [1, 7, 7, 6] [1, 1, 1, 1] : tensor<1x8x8x6xi8> to tensor<7x7x6xi8>
  %empty_i32 = tensor.empty() : tensor<7x7x6xi32>
  %widened = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel", "parallel", "parallel"]} ins(%pooled_slice : tensor<7x7x6xi8>) outs(%empty_i32 : tensor<7x7x6xi32>) {
  ^bb0(%in: i8, %out: i32):
    %wide = arith.extsi %in : i8 to i32
    linalg.yield %wide : i32
  } -> tensor<7x7x6xi32>
  return %widened : tensor<7x7x6xi32>
}
