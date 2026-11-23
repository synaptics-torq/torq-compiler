// bf16 x^2 as tosa.pow with a 1x1x1 constant exponent. The generic reads the exponent through
// a broadcast indexing map. OptimizeLinalgForTorq folds it into a scalar and expands x^2 into
// mul(x, x).
module {
  func.func @main(%arg0: tensor<1x207x288xbf16>) -> tensor<1x207x288xbf16> {
    %cst = "tosa.const"() <{values = dense<2.000000e+00> : tensor<1x1x1xbf16>}> : () -> tensor<1x1x1xbf16>
    %0 = tosa.pow %arg0, %cst : (tensor<1x207x288xbf16>, tensor<1x1x1xbf16>) -> tensor<1x207x288xbf16>
    return %0 : tensor<1x207x288xbf16>
  }
}
