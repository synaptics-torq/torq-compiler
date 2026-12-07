// The two weights (880 KB together) do not fit in LRAM, so the matmul loops get the matmul tile
// budget. The first matmul fits the whole LRAM but not this budget, and its 192 KB input alone
// nearly fills the budget: a tile of the budget splits its 128 rows, and each row tile loads
// the whole weight again.
func.func @main(%x: tensor<128x768xbf16>, %y: tensor<1x512xbf16>) -> (tensor<128x160xbf16>, tensor<1x640xbf16>) {
  %w0 = arith.constant dense<0.5> : tensor<768x160xbf16>
  %w1 = arith.constant dense<0.25> : tensor<512x640xbf16>
  %zero = arith.constant 0.0 : bf16
  %e0 = tensor.empty() : tensor<128x160xbf16>
  %z0 = linalg.fill ins(%zero : bf16) outs(%e0 : tensor<128x160xbf16>) -> tensor<128x160xbf16>
  %r0 = linalg.matmul ins(%x, %w0 : tensor<128x768xbf16>, tensor<768x160xbf16>) outs(%z0 : tensor<128x160xbf16>) -> tensor<128x160xbf16>
  %e1 = tensor.empty() : tensor<1x640xbf16>
  %z1 = linalg.fill ins(%zero : bf16) outs(%e1 : tensor<1x640xbf16>) -> tensor<1x640xbf16>
  %r1 = linalg.matmul ins(%y, %w1 : tensor<1x512xbf16>, tensor<512x640xbf16>) outs(%z1 : tensor<1x640xbf16>) -> tensor<1x640xbf16>
  return %r0, %r1 : tensor<128x160xbf16>, tensor<1x640xbf16>
}
