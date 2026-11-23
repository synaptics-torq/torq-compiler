// f32 x^-0.5: OptimizeLinalgForTorq rewrites it to an rsqrt. The slice lowers rsqrt for bf16
// only, so the rsqrt runs on the host.
module {
  func.func @main(%arg0: tensor<64xf32>) -> tensor<64xf32> {
    %cst = arith.constant -5.000000e-01 : f32
    %0 = tensor.empty() : tensor<64xf32>
    %1 = linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]} ins(%arg0 : tensor<64xf32>) outs(%0 : tensor<64xf32>) {
    ^bb0(%in: f32, %out: f32):
        %2 = math.powf %in, %cst : f32
        linalg.yield %2 : f32
    } -> tensor<64xf32>
    return %1 : tensor<64xf32>
  }
}
