// The two weights (640 KB together) do not fit in LRAM, so the matmul loops get the matmul
// tile budget. Each weight (320 KB) fits the whole LRAM but not this budget.
func.func @main(%x: tensor<1x512xbf16>) -> tensor<1x512xbf16> {
  %w0 = arith.constant dense<0.5> : tensor<512x320xbf16>
  %w1 = arith.constant dense<0.25> : tensor<320x512xbf16>
  %zero = arith.constant 0.0 : bf16
  %e0 = tensor.empty() : tensor<1x320xbf16>
  %z0 = linalg.fill ins(%zero : bf16) outs(%e0 : tensor<1x320xbf16>) -> tensor<1x320xbf16>
  %r0 = linalg.matmul ins(%x, %w0 : tensor<1x512xbf16>, tensor<512x320xbf16>) outs(%z0 : tensor<1x320xbf16>) -> tensor<1x320xbf16>
  %e1 = tensor.empty() : tensor<1x512xbf16>
  %z1 = linalg.fill ins(%zero : bf16) outs(%e1 : tensor<1x512xbf16>) -> tensor<1x512xbf16>
  %r1 = linalg.matmul ins(%r0, %w1 : tensor<1x320xbf16>, tensor<320x512xbf16>) outs(%z1 : tensor<1x512xbf16>) -> tensor<1x512xbf16>
  return %r1 : tensor<1x512xbf16>
}
