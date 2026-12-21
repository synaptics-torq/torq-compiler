// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-decompose-convs-for-hardware))" | FileCheck %s

// Dilated convs whose kernel is wider than the HW limit after dilation run as one dilation-1
// conv per phase of the dilation. On a padded image each phase reads the pad's source, with its
// own padding, and the elementwise tail runs on each phase before the merge.

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#ch4 = affine_map<(d0, d1, d2, d3) -> (d1)>

// A "same" 3x3 depthwise conv with dilation 4 (9x9 after dilation), then the bias add (a
// broadcast bias) and the truncation to bf16 of the ONNX frontend: 16 phases, each a "same" 3x3
// conv on a 2x2 strided slice of the image.
// CHECK-LABEL: func.func @depthwise_same_bf16
// CHECK-SAME:    %[[X:[a-z0-9]+]]: tensor<1x4x8x8xbf16>
// CHECK:         %[[S0:.+]] = tensor.extract_slice %[[X]][0, 0, 0, 0] [1, 4, 2, 2] [1, 1, 4, 4]
// CHECK:         %[[P0:.+]] = tensor.pad %[[S0]] low[0, 0, 1, 1] high[0, 0, 1, 1]
// CHECK:         %[[C0:.+]] = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[P0]],
// CHECK-SAME:      -> tensor<1x4x2x2xf32>
// CHECK:         %[[B0:.+]] = linalg.broadcast ins(%{{.+}} : tensor<4xf32>) outs(%{{.+}} : tensor<1x4x2x2xf32>)
// CHECK:         %[[A0:.+]] = linalg.generic {{.+}} ins(%[[C0]], %[[B0]] :
// CHECK:         %[[T0:.+]] = linalg.generic {{.+}} ins(%[[A0]] : tensor<1x4x2x2xf32>) outs(%{{.+}} : tensor<1x4x2x2xbf16>)
// CHECK:         %[[M0:.+]] = tensor.insert_slice %[[T0]] into %{{.+}}[0, 0, 0, 0] [1, 4, 2, 2] [1, 1, 4, 4] : tensor<1x4x2x2xbf16> into tensor<1x4x8x8xbf16>
// CHECK-COUNT-14: linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1>
// CHECK:         tensor.extract_slice %[[X]][0, 0, 3, 3] [1, 4, 2, 2] [1, 1, 4, 4]
// CHECK:         %[[TL:.+]] = linalg.generic {{.+}} outs(%{{.+}} : tensor<1x4x2x2xbf16>)
// CHECK:         %[[ML:.+]] = tensor.insert_slice %[[TL]] into %{{.+}}[0, 0, 3, 3] [1, 4, 2, 2] [1, 1, 4, 4]
// CHECK:         return %[[ML]] : tensor<1x4x8x8xbf16>
func.func @depthwise_same_bf16(%x: tensor<1x4x8x8xbf16>, %bias: tensor<4xf32>) -> tensor<1x4x8x8xbf16> {
  %cst = arith.constant 0.000000e+00 : f32
  %cst_bf16 = arith.constant 0.000000e+00 : bf16
  %w = arith.constant dense<1.000000e+00> : tensor<4x3x3xbf16>
  %padded = tensor.pad %x low[0, 0, 4, 4] high[0, 0, 4, 4] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %cst_bf16 : bf16
  } : tensor<1x4x8x8xbf16> to tensor<1x4x16x16xbf16>
  %empty = tensor.empty() : tensor<1x4x8x8xf32>
  %init = linalg.fill ins(%cst : f32) outs(%empty : tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
  %conv = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<4> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%padded, %w : tensor<1x4x16x16xbf16>, tensor<4x3x3xbf16>) outs(%init : tensor<1x4x8x8xf32>) -> tensor<1x4x8x8xf32>
  %bias_b = linalg.broadcast ins(%bias : tensor<4xf32>) outs(%empty : tensor<1x4x8x8xf32>) dimensions = [0, 2, 3]
  %add = linalg.generic {indexing_maps = [#id4, #id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%conv, %bias_b : tensor<1x4x8x8xf32>, tensor<1x4x8x8xf32>) outs(%empty : tensor<1x4x8x8xf32>) {
  ^bb0(%in: f32, %b: f32, %out: f32):
    %r = arith.addf %in, %b : f32
    linalg.yield %r : f32
  } -> tensor<1x4x8x8xf32>
  %t_empty = tensor.empty() : tensor<1x4x8x8xbf16>
  %t = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%add : tensor<1x4x8x8xf32>) outs(%t_empty : tensor<1x4x8x8xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %r = arith.truncf %in : f32 to bf16
    linalg.yield %r : bf16
  } -> tensor<1x4x8x8xbf16>
  return %t : tensor<1x4x8x8xbf16>
}

// -----

#id4 = affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
#ch4 = affine_map<(d0, d1, d2, d3) -> (d1)>

// A [1, 2] int8 conv with dilation 9 along W (10 taps after dilation) and an uneven "same" pad
// of 4 and 5, then the per-channel correction and the truncation to int8 of the TFLite frontend.
// Each of the 9 phases reads two padded columns: phases 0 to 3 a pad column (-128) then column
// ph + 5, phases 4 to 8 column ph - 4 then a pad column.
// CHECK-LABEL: func.func @conv_uneven_pad_i8
// CHECK-SAME:    %[[X:[a-z0-9]+]]: tensor<1x4x3x9xi8>
// CHECK:         %[[S0:.+]] = tensor.extract_slice %[[X]][0, 0, 0, 5] [1, 4, 3, 1] [1, 1, 1, 9]
// CHECK:         %[[P0:.+]] = tensor.pad %[[S0]] low[0, 0, 0, 1] high[0, 0, 0, 0]
// CHECK:           tensor.yield %c-128_i8
// CHECK:         %[[C0:.+]] = linalg.conv_2d_nchw_fchw {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%[[P0]],
// CHECK:         %[[A0:.+]] = linalg.generic {{.+}} ins(%[[C0]], %{{.+}} : tensor<1x4x3x1xi32>, tensor<4xi32>)
// CHECK:         %[[T0:.+]] = linalg.generic {{.+}} ins(%[[A0]] : tensor<1x4x3x1xi32>) outs(%{{.+}} : tensor<1x4x3x1xi8>)
// CHECK:         tensor.insert_slice %[[T0]] into %{{.+}}[0, 0, 0, 0] [1, 4, 3, 1] [1, 1, 1, 9] : tensor<1x4x3x1xi8> into tensor<1x4x3x9xi8>
// CHECK:         %[[S4:.+]] = tensor.extract_slice %[[X]][0, 0, 0, 0] [1, 4, 3, 1] [1, 1, 1, 9]
// CHECK:         tensor.pad %[[S4]] low[0, 0, 0, 0] high[0, 0, 0, 1]
// CHECK:         tensor.insert_slice %{{.+}} into %{{.+}}[0, 0, 0, 4] [1, 4, 3, 1] [1, 1, 1, 9]
// CHECK-COUNT-4: linalg.conv_2d_nchw_fchw {dilations = dense<1>
// CHECK-NOT:     linalg.conv_2d_nchw_fchw
func.func @conv_uneven_pad_i8(%x: tensor<1x4x3x9xi8>, %corr: tensor<4xi32>) -> tensor<1x4x3x9xi8> {
  %c0_i32 = arith.constant 0 : i32
  %c-128_i8 = arith.constant -128 : i8
  %w = arith.constant dense<1> : tensor<4x4x1x2xi8>
  %padded = tensor.pad %x low[0, 0, 0, 4] high[0, 0, 0, 5] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %c-128_i8 : i8
  } : tensor<1x4x3x9xi8> to tensor<1x4x3x18xi8>
  %empty = tensor.empty() : tensor<1x4x3x9xi32>
  %init = linalg.fill ins(%c0_i32 : i32) outs(%empty : tensor<1x4x3x9xi32>) -> tensor<1x4x3x9xi32>
  %conv = linalg.conv_2d_nchw_fchw {dilations = dense<[1, 9]> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%padded, %w : tensor<1x4x3x18xi8>, tensor<4x4x1x2xi8>) outs(%init : tensor<1x4x3x9xi32>) -> tensor<1x4x3x9xi32>
  %add = linalg.generic {indexing_maps = [#id4, #ch4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%conv, %corr : tensor<1x4x3x9xi32>, tensor<4xi32>) outs(%empty : tensor<1x4x3x9xi32>) {
  ^bb0(%in: i32, %c: i32, %out: i32):
    %r = arith.subi %in, %c : i32
    linalg.yield %r : i32
  } -> tensor<1x4x3x9xi32>
  %q_empty = tensor.empty() : tensor<1x4x3x9xi8>
  %q = linalg.generic {indexing_maps = [#id4, #id4], iterator_types = ["parallel", "parallel", "parallel", "parallel"]} ins(%add : tensor<1x4x3x9xi32>) outs(%q_empty : tensor<1x4x3x9xi8>) {
  ^bb0(%in: i32, %out: i8):
    %r = arith.trunci %in : i32 to i8
    linalg.yield %r : i8
  } -> tensor<1x4x3x9xi8>
  return %q : tensor<1x4x3x9xi8>
}
