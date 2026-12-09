// A [1,N,K] key broadcast over the batch with a (d0,d2,d3) map, then transposed to
// [1,B,K,N] and scaled by a splat constant (the grouped-query attention K^T + scale chain).
// The pattern replays the transpose and scale on the un-broadcast source before the
// broadcast matmul; N != K, so a wrong replay order does not type-check.
module {
  func.func @main(%arg0: tensor<4x8x16xbf16>, %arg1: tensor<1x8x16xbf16>) -> (tensor<4x8x8xbf16>) {
    %cst = arith.constant 0.000000e+00 : bf16
    %scale = arith.constant dense<2.500000e-01> : tensor<1xbf16>
    %0 = tensor.empty() : tensor<4x8x8xbf16>
    %init = linalg.fill ins(%cst : bf16) outs(%0 : tensor<4x8x8xbf16>) -> tensor<4x8x8xbf16>
    %bcast_init = tensor.empty() : tensor<1x4x8x16xbf16>
    %bcast = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%arg1 : tensor<1x8x16xbf16>) outs(%bcast_init : tensor<1x4x8x16xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      linalg.yield %in : bf16
    } -> tensor<1x4x8x16xbf16>
    %t_init = tensor.empty() : tensor<1x4x16x8xbf16>
    %t = linalg.transpose ins(%bcast : tensor<1x4x8x16xbf16>) outs(%t_init : tensor<1x4x16x8xbf16>) permutation = [0, 1, 3, 2]
    %s_init = tensor.empty() : tensor<1x4x16x8xbf16>
    %s = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (0)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%t, %scale : tensor<1x4x16x8xbf16>, tensor<1xbf16>) outs(%s_init : tensor<1x4x16x8xbf16>) {
    ^bb0(%in: bf16, %sc: bf16, %out: bf16):
      %m = arith.mulf %in, %sc : bf16
      linalg.yield %m : bf16
    } -> tensor<1x4x16x8xbf16>
    %rhs = tensor.collapse_shape %s [[0, 1], [2], [3]] : tensor<1x4x16x8xbf16> into tensor<4x16x8xbf16>
    %result = linalg.batch_matmul ins(%arg0, %rhs : tensor<4x8x16xbf16>, tensor<4x16x8xbf16>) outs(%init : tensor<4x8x8xbf16>) -> tensor<4x8x8xbf16>
    return %result : tensor<4x8x8xbf16>
  }
}
