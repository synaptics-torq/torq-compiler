// The RHS is broadcast along K, not along the batch: W[b,k,n] = %arg1[0,b,n]. With B == K
// == N the shapes are indistinguishable from a [1,K,N] batch-invariant weight, so the
// batch collapse (or the (0,k,n) broadcast generic) must be gated on the broadcast map,
// not on shapes alone; misreading it computes a different product.
module {
  func.func @main(%arg0: tensor<4x8x4xbf16>, %arg1: tensor<1x4x4xbf16>) -> (tensor<4x8x4xbf16>) {
    %cst = arith.constant 0.000000e+00 : bf16
    %0 = tensor.empty() : tensor<4x8x4xbf16>
    %init = linalg.fill ins(%cst : bf16) outs(%0 : tensor<4x8x4xbf16>) -> tensor<4x8x4xbf16>
    %bcast_init = tensor.empty() : tensor<1x4x4x4xbf16>
    %bcast = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%arg1 : tensor<1x4x4xbf16>) outs(%bcast_init : tensor<1x4x4x4xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      linalg.yield %in : bf16
    } -> tensor<1x4x4x4xbf16>
    %rhs = tensor.collapse_shape %bcast [[0, 1], [2], [3]] : tensor<1x4x4x4xbf16> into tensor<4x4x4xbf16>
    %result = linalg.batch_matmul ins(%arg0, %rhs : tensor<4x8x4xbf16>, tensor<4x4x4xbf16>) outs(%init : tensor<4x8x4xbf16>) -> tensor<4x8x4xbf16>
    return %result : tensor<4x8x4xbf16>
  }
}
