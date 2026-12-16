// Genuinely batched matmul (Q x K^T): every operand varies with the batch, so the
// batch is the cheapest domain to cut. [8,512,64] x [8,64,512] bf16 does not fit LRAM
// whole (4 MiB output).
module {
  func.func @main(%a: tensor<8x512x64xbf16>, %b: tensor<8x64x512xbf16>) -> tensor<8x512x512xbf16> {
    %c = arith.constant 0.0 : bf16
    %e = tensor.empty() : tensor<8x512x512xbf16>
    %i = linalg.fill ins(%c : bf16) outs(%e : tensor<8x512x512xbf16>) -> tensor<8x512x512xbf16>
    %r = linalg.batch_matmul ins(%a, %b : tensor<8x512x64xbf16>, tensor<8x64x512xbf16>) outs(%i : tensor<8x512x512xbf16>) -> tensor<8x512x512xbf16>
    return %r : tensor<8x512x512xbf16>
  }
}
