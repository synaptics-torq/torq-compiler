// The batch-invariant operand is the LHS: a [1,M,K] source broadcast to [1,B,M,K] with a
// (d0,d2,d3) map, then collapsed to [B,M,K]. The map gate must accept it on input 0 as well.
module {
  func.func @main(%arg0: tensor<1x8x16xbf16>, %arg1: tensor<4x16x8xbf16>) -> (tensor<4x8x8xbf16>) {
    %cst = arith.constant 0.000000e+00 : bf16
    %0 = tensor.empty() : tensor<4x8x8xbf16>
    %init = linalg.fill ins(%cst : bf16) outs(%0 : tensor<4x8x8xbf16>) -> tensor<4x8x8xbf16>
    %bcast_init = tensor.empty() : tensor<1x4x8x16xbf16>
    %bcast = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%arg0 : tensor<1x8x16xbf16>) outs(%bcast_init : tensor<1x4x8x16xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      linalg.yield %in : bf16
    } -> tensor<1x4x8x16xbf16>
    %lhs = tensor.collapse_shape %bcast [[0, 1], [2], [3]] : tensor<1x4x8x16xbf16> into tensor<4x8x16xbf16>
    %result = linalg.batch_matmul ins(%lhs, %arg1 : tensor<4x8x16xbf16>, tensor<4x16x8xbf16>) outs(%init : tensor<4x8x8xbf16>) -> tensor<4x8x8xbf16>
    return %result : tensor<4x8x8xbf16>
  }
}
