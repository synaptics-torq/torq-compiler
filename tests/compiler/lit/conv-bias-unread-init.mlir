// RUN: iree-opt %s --split-input-file --pass-pipeline="builtin.module(func.func(torq-linalg-to-torqhl-pre-conversion))" | FileCheck %s

// The bias of a conv is computed at compile time by cloning the ops after the conv. An op of
// that chain may write into a runtime tensor whose value it doesn't read (in a tiled loop, a
// slice of the previous tile's result, here %arg1): the clone must not depend on it, or the
// bias stays a runtime value.

#id = affine_map<(n, c, h, w) -> (n, c, h, w)>
#ch = affine_map<(n, c, h, w) -> (c)>

// The bias add writes directly into %dest.
// CHECK-LABEL: func.func @bias_add_into_runtime_dest
// CHECK-NOT:     outs(%arg1
// CHECK:         "torq_hl.conv2d"
func.func @bias_add_into_runtime_dest(%input: tensor<1x4x2x3xbf16>, %dest: tensor<1x4x2x3xbf16>) -> tensor<1x4x2x3xbf16> {
  %zero = arith.constant 0.0 : bf16
  %filter = arith.constant dense<0.25> : tensor<4x4x1x1xbf16>
  %bias = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xbf16>
  %empty = tensor.empty() : tensor<1x4x2x3xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%empty : tensor<1x4x2x3xbf16>) -> tensor<1x4x2x3xbf16>
  %conv = linalg.conv_2d_nchw_fchw {strides = dense<1> : tensor<2xi64>, dilations = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x4x2x3xbf16>, tensor<4x4x1x1xbf16>) outs(%init : tensor<1x4x2x3xbf16>) -> tensor<1x4x2x3xbf16>
  %add = linalg.generic {indexing_maps = [#id, #ch, #id], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<1x4x2x3xbf16>, tensor<4xbf16>) outs(%dest : tensor<1x4x2x3xbf16>) {
  ^bb0(%a: bf16, %b: bf16, %out: bf16):
    %sum = arith.addf %a, %b : bf16
    linalg.yield %sum : bf16
  } -> tensor<1x4x2x3xbf16>
  return %add : tensor<1x4x2x3xbf16>
}

// -----

#id = affine_map<(n, c, h, w) -> (n, c, h, w)>
#ch = affine_map<(n, c, h, w) -> (c)>

// The bias add writes into a linalg.fill of %dest.
// CHECK-LABEL: func.func @bias_add_into_filled_runtime_dest
// CHECK-NOT:     outs(%arg1
// CHECK:         "torq_hl.conv2d"
func.func @bias_add_into_filled_runtime_dest(%input: tensor<1x4x2x3xbf16>, %dest: tensor<1x4x2x3xbf16>) -> tensor<1x4x2x3xbf16> {
  %zero = arith.constant 0.0 : bf16
  %filter = arith.constant dense<0.25> : tensor<4x4x1x1xbf16>
  %bias = arith.constant dense<[1.0, 2.0, 3.0, 4.0]> : tensor<4xbf16>
  %empty = tensor.empty() : tensor<1x4x2x3xbf16>
  %init = linalg.fill ins(%zero : bf16) outs(%empty : tensor<1x4x2x3xbf16>) -> tensor<1x4x2x3xbf16>
  %conv = linalg.conv_2d_nchw_fchw {strides = dense<1> : tensor<2xi64>, dilations = dense<1> : tensor<2xi64>}
      ins(%input, %filter : tensor<1x4x2x3xbf16>, tensor<4x4x1x1xbf16>) outs(%init : tensor<1x4x2x3xbf16>) -> tensor<1x4x2x3xbf16>
  %filled = linalg.fill ins(%zero : bf16) outs(%dest : tensor<1x4x2x3xbf16>) -> tensor<1x4x2x3xbf16>
  %add = linalg.generic {indexing_maps = [#id, #ch, #id], iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%conv, %bias : tensor<1x4x2x3xbf16>, tensor<4xbf16>) outs(%filled : tensor<1x4x2x3xbf16>) {
  ^bb0(%a: bf16, %b: bf16, %out: bf16):
    %sum = arith.addf %a, %b : bf16
    linalg.yield %sum : bf16
  } -> tensor<1x4x2x3xbf16>
  return %add : tensor<1x4x2x3xbf16>
}
