// Attention A x V: [8,512,512] x [8,512,64] bf16 does not fit LRAM whole (4 MiB LHS).
// Unlike Q x K^T the operands differ in size, so it exercises a different tiling order path.
module {
  func.func @main(%a: tensor<8x512x512xbf16>, %b: tensor<8x512x64xbf16>) -> tensor<8x512x64xbf16> {
    %c = arith.constant 0.0 : bf16
    %e = tensor.empty() : tensor<8x512x64xbf16>
    %i = linalg.fill ins(%c : bf16) outs(%e : tensor<8x512x64xbf16>) -> tensor<8x512x64xbf16>
    %r = linalg.batch_matmul ins(%a, %b : tensor<8x512x512xbf16>, tensor<8x512x64xbf16>) outs(%i : tensor<8x512x64xbf16>) -> tensor<8x512x64xbf16>
    return %r : tensor<8x512x64xbf16>
  }
}
