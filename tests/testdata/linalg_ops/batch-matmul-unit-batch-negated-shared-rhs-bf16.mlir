// Two batch_matmuls share a [K,N] -> [1,K,N] generic that negates its input (a tied
// weight). The negation must be kept, and no rank-3 generic may stay in front of
// either matmul (it fails tiling with "unsupported subshape for SDIM").
// The matmuls accumulate in f32 and truncate to bf16, as torch lowers a bf16 matmul.
#id3 = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
module {
  func.func @main(%arg0: tensor<1x16x64xbf16>, %a2: tensor<1x16x64xbf16>, %arg1: tensor<64x32xbf16>) -> (tensor<1x16x32xbf16>, tensor<1x16x32xbf16>) {
    %cst = arith.constant 0.000000e+00 : f32
    %e = tensor.empty() : tensor<1x16x32xf32>
    %init = linalg.fill ins(%cst : f32) outs(%e : tensor<1x16x32xf32>) -> tensor<1x16x32xf32>
    %ge = tensor.empty() : tensor<1x64x32xbf16>
    %g = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>, #id3], iterator_types = ["parallel","parallel","parallel"]} ins(%arg1 : tensor<64x32xbf16>) outs(%ge : tensor<1x64x32xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      %n = arith.negf %in : bf16
      linalg.yield %n : bf16
    } -> tensor<1x64x32xbf16>
    %mm = linalg.batch_matmul ins(%arg0, %g : tensor<1x16x64xbf16>, tensor<1x64x32xbf16>) outs(%init : tensor<1x16x32xf32>) -> tensor<1x16x32xf32>
    %mm2 = linalg.batch_matmul ins(%a2, %g : tensor<1x16x64xbf16>, tensor<1x64x32xbf16>) outs(%init : tensor<1x16x32xf32>) -> tensor<1x16x32xf32>
    %te = tensor.empty() : tensor<1x16x32xbf16>
    %r = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel","parallel","parallel"]} ins(%mm : tensor<1x16x32xf32>) outs(%te : tensor<1x16x32xbf16>) {
    ^bb0(%in: f32, %out: bf16):
      %t = arith.truncf %in : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<1x16x32xbf16>
    %r2 = linalg.generic {indexing_maps = [#id3, #id3], iterator_types = ["parallel","parallel","parallel"]} ins(%mm2 : tensor<1x16x32xf32>) outs(%te : tensor<1x16x32xbf16>) {
    ^bb0(%in: f32, %out: bf16):
      %t = arith.truncf %in : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<1x16x32xbf16>
    return %r, %r2 : tensor<1x16x32xbf16>, tensor<1x16x32xbf16>
  }
}
