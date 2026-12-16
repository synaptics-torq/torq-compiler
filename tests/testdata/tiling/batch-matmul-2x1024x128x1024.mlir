func.func @main(%a: tensor<2x1024x128xbf16>, %b: tensor<2x128x1024xbf16>) -> tensor<2x1024x1024xbf16> {
  %c = arith.constant 0.0 : bf16
  %e = tensor.empty() : tensor<2x1024x1024xbf16>
  %i = linalg.fill ins(%c : bf16) outs(%e : tensor<2x1024x1024xbf16>) -> tensor<2x1024x1024xbf16>
  %r = linalg.batch_matmul ins(%a, %b : tensor<2x1024x128xbf16>, tensor<2x128x1024xbf16>) outs(%i : tensor<2x1024x1024xbf16>) -> tensor<2x1024x1024xbf16>
  return %r : tensor<2x1024x1024xbf16>
}
