// A bf16 x bf16 -> f32 batch_matmul whose RHS is a [1,K,N] -> [1,B,K,N] batch broadcast
// collapsed to [B,K,N]. The broadcast-generic rewrite adds the bf16 product to the f32
// accumulator without an extension, so it must not fire here.
module {
  func.func @main(%arg0: tensor<4x32x64xbf16>, %arg1: tensor<1x64x32xbf16>) -> (tensor<4x32x32xf32>) {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<4x32x32xf32>
    %init = linalg.fill ins(%cst : f32) outs(%0 : tensor<4x32x32xf32>) -> tensor<4x32x32xf32>
    %b_init = tensor.empty() : tensor<1x4x64x32xbf16>
    %b = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%arg1 : tensor<1x64x32xbf16>) outs(%b_init : tensor<1x4x64x32xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      linalg.yield %in : bf16
    } -> tensor<1x4x64x32xbf16>
    %c = tensor.collapse_shape %b [[0, 1], [2], [3]] : tensor<1x4x64x32xbf16> into tensor<4x64x32xbf16>
    %result = linalg.batch_matmul ins(%arg0, %c : tensor<4x32x64xbf16>, tensor<4x64x32xbf16>) outs(%init : tensor<4x32x32xf32>) -> tensor<4x32x32xf32>
    return %result : tensor<4x32x32xf32>
  }
}
