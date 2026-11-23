// bf16 x^-1: OptimizeLinalgForTorq leaves a negative exponent as a pow. The pow runs on the
// host.
module {
  func.func @main(%arg0: tensor<64xbf16>) -> tensor<64xbf16> {
    %cst = arith.constant -1.000000e+00 : bf16
    %0 = tensor.empty() : tensor<64xbf16>
    %1 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%arg0 : tensor<64xbf16>) outs(%0 : tensor<64xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
        %2 = math.powf %in, %cst : bf16
        linalg.yield %2 : bf16
    } -> tensor<64xbf16>
    return %1 : tensor<64xbf16>
  }
}
