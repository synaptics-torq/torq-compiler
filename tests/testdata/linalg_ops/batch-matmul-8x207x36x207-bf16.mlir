// Moonshine encoder MatMul_111: the batch tile splits evenly between the slices.
module {
  func.func @main(%a: tensor<8x207x36xbf16>, %b: tensor<8x36x207xbf16>) -> tensor<8x207x207xbf16> {
    %c = arith.constant 0.0 : bf16
    %e = tensor.empty() : tensor<8x207x207xbf16>
    %i = linalg.fill ins(%c : bf16) outs(%e : tensor<8x207x207xbf16>) -> tensor<8x207x207xbf16>
    %r = linalg.batch_matmul ins(%a, %b : tensor<8x207x36xbf16>, tensor<8x36x207xbf16>) outs(%i : tensor<8x207x207xbf16>) -> tensor<8x207x207xbf16>
    return %r : tensor<8x207x207xbf16>
  }
}
