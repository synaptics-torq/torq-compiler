// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-optimize-linalg-for-torq))" | FileCheck %s

// A bf16 1x9 depthwise conv on one row of 24 channels runs H-live, as a 9x1 conv on
// [1, 24, 100, 1]. Its padded image is reshaped first, then padded along H, so the pad still
// feeds the conv; the low and high pads keep their sides.
// CHECK-LABEL: func.func @h_live_padded_image
// CHECK:         %[[COL:.+]] = tensor.collapse_shape %arg0 {{\[\[}}0, 1], [2, 3]] : tensor<1x24x1x100xbf16> into tensor<24x100xbf16>
// CHECK:         %[[EXP:.+]] = tensor.expand_shape %[[COL]] {{\[\[}}0, 1], [2, 3]] output_shape [1, 24, 100, 1]
// CHECK:         %[[PAD:.+]] = tensor.pad %[[EXP]] low[0, 0, 3, 0] high[0, 0, 5, 0]
// CHECK:           tensor.yield %{{.+}} : bf16
// CHECK:         } : tensor<1x24x100x1xbf16> to tensor<1x24x108x1xbf16>
// CHECK:         linalg.depthwise_conv_2d_nchw_chw {{.*}} ins(%[[PAD]], %{{.+}} : tensor<1x24x108x1xbf16>, tensor<24x9x1xbf16>) outs(%{{.+}} : tensor<1x24x100x1xf32>)
func.func @h_live_padded_image(%x: tensor<1x24x1x100xbf16>, %w: tensor<24x1x9xbf16>) -> tensor<1x24x1x100xf32> {
  %zero_bf16 = arith.constant 0.000000e+00 : bf16
  %zero = arith.constant 0.000000e+00 : f32
  %padded = tensor.pad %x low[0, 0, 0, 3] high[0, 0, 0, 5] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %zero_bf16 : bf16
  } : tensor<1x24x1x100xbf16> to tensor<1x24x1x108xbf16>
  %empty = tensor.empty() : tensor<1x24x1x100xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x24x1x100xf32>) -> tensor<1x24x1x100xf32>
  %conv = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%padded, %w : tensor<1x24x1x108xbf16>, tensor<24x1x9xbf16>) outs(%init : tensor<1x24x1x100xf32>) -> tensor<1x24x1x100xf32>
  return %conv : tensor<1x24x1x100xf32>
}

// -----

// With 32 channels (two whole blocks of 16), the conv runs H-live too.
// CHECK-LABEL: func.func @h_live_whole_blocks
// CHECK:         %[[COL:.+]] = tensor.collapse_shape %arg0 {{\[\[}}0, 1], [2, 3]] : tensor<1x32x1x100xbf16> into tensor<32x100xbf16>
// CHECK:         %[[EXP:.+]] = tensor.expand_shape %[[COL]] {{\[\[}}0, 1], [2, 3]] output_shape [1, 32, 100, 1]
// CHECK:         %[[PAD:.+]] = tensor.pad %[[EXP]] low[0, 0, 4, 0] high[0, 0, 4, 0]
// CHECK:         linalg.depthwise_conv_2d_nchw_chw {{.*}} ins(%[[PAD]], %{{.+}} : tensor<1x32x108x1xbf16>, tensor<32x9x1xbf16>) outs(%{{.+}} : tensor<1x32x100x1xf32>)
func.func @h_live_whole_blocks(%x: tensor<1x32x1x100xbf16>, %w: tensor<32x1x9xbf16>) -> tensor<1x32x1x100xf32> {
  %zero_bf16 = arith.constant 0.000000e+00 : bf16
  %zero = arith.constant 0.000000e+00 : f32
  %padded = tensor.pad %x low[0, 0, 0, 4] high[0, 0, 0, 4] {
  ^bb0(%i0: index, %i1: index, %i2: index, %i3: index):
    tensor.yield %zero_bf16 : bf16
  } : tensor<1x32x1x100xbf16> to tensor<1x32x1x108xbf16>
  %empty = tensor.empty() : tensor<1x32x1x100xf32>
  %init = linalg.fill ins(%zero : f32) outs(%empty : tensor<1x32x1x100xf32>) -> tensor<1x32x1x100xf32>
  %conv = linalg.depthwise_conv_2d_nchw_chw {dilations = dense<1> : tensor<2xi64>, strides = dense<1> : tensor<2xi64>} ins(%padded, %w : tensor<1x32x1x108xbf16>, tensor<32x1x9xbf16>) outs(%init : tensor<1x32x1x100xf32>) -> tensor<1x32x1x100xf32>
  return %conv : tensor<1x32x1x100xf32>
}
