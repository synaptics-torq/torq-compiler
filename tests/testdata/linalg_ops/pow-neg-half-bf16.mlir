// bf16 x^-0.5: OptimizeLinalgForTorq rewrites it to an rsqrt, which the slice lowers.
//
// Compiled NSS-only (--torq-disable-host --torq-disable-css).
module {
  func.func @main(%arg0: tensor<1x196x24xbf16>) -> tensor<1x196x24xbf16> {
    %cst = arith.constant -5.000000e-01 : bf16
    %0 = tensor.empty() : tensor<1x196x24xbf16>
    %1 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<1x196x24xbf16>) outs(%0 : tensor<1x196x24xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      %2 = math.powf %in, %cst : bf16
      linalg.yield %2 : bf16
    } -> tensor<1x196x24xbf16>
    return %1 : tensor<1x196x24xbf16>
  }
}
