// bf16 multiply x * c whose scalar c is a 1-element tensor input broadcast with a (0) map and
// comes first, with the body operands swapped (mulf %in, %c). ONNX imports Mul(constant, x) with
// the operands in input order (torch_ops elementwise mul-const-first-bf16), not in this one.
module {
  func.func public @main(%arg0: tensor<1x16x64xbf16>) -> tensor<1x16x64xbf16> {
    %cst = arith.constant dense<7.968750e-01> : tensor<1xbf16>
    %e = tensor.empty() : tensor<1x16x64xbf16>
    %r = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (0)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%cst, %arg0 : tensor<1xbf16>, tensor<1x16x64xbf16>) outs(%e : tensor<1x16x64xbf16>) {
    ^bb0(%c: bf16, %in: bf16, %init: bf16):
      %m = arith.mulf %in, %c : bf16
      linalg.yield %m : bf16
    } -> tensor<1x16x64xbf16>
    return %r : tensor<1x16x64xbf16>
  }
}
