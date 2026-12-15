// The RHS is a [K,N] -> [1,K,N] generic that negates its input. It must not be
// rewritten into a plain expand_shape of its source, which drops the negation.
// The matmul accumulates in f32 and truncates to bf16, as torch lowers a bf16 matmul.
module {
  func.func @main(%arg0: tensor<1x16x64xbf16>, %arg1: tensor<64x32xbf16>) -> (tensor<1x16x32xbf16>) {
    %cst = arith.constant 0.000000e+00 : f32
    %0 = tensor.empty() : tensor<1x16x32xf32>
    %init = linalg.fill ins(%cst : f32) outs(%0 : tensor<1x16x32xf32>) -> tensor<1x16x32xf32>
    %n_init = tensor.empty() : tensor<1x64x32xbf16>
    %n = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%arg1 : tensor<64x32xbf16>) outs(%n_init : tensor<1x64x32xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      %neg = arith.negf %in : bf16
      linalg.yield %neg : bf16
    } -> tensor<1x64x32xbf16>
    %mm = linalg.batch_matmul ins(%arg0, %n : tensor<1x16x64xbf16>, tensor<1x64x32xbf16>) outs(%init : tensor<1x16x32xf32>) -> tensor<1x16x32xf32>
    %t_init = tensor.empty() : tensor<1x16x32xbf16>
    %result = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%mm : tensor<1x16x32xf32>) outs(%t_init : tensor<1x16x32xbf16>) {
    ^bb0(%in: f32, %out: bf16):
      %t = arith.truncf %in : f32 to bf16
      linalg.yield %t : bf16
    } -> tensor<1x16x32xbf16>
    return %result : tensor<1x16x32xbf16>
  }
}
