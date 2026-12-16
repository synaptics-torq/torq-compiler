// A x V with the head-merge transpose after it: [8,512,512] x [8,512,64] -> [512,8,64]. The tile
// is rooted on the transpose, whose loops order the batch second.
module {
  func.func @main(%a: tensor<8x512x512xbf16>, %v: tensor<8x512x64xbf16>) -> tensor<512x8x64xbf16> {
    %c = arith.constant 0.0 : bf16
    %e = tensor.empty() : tensor<8x512x64xbf16>
    %i = linalg.fill ins(%c : bf16) outs(%e : tensor<8x512x64xbf16>) -> tensor<8x512x64xbf16>
    %r = linalg.batch_matmul ins(%a, %v : tensor<8x512x512xbf16>, tensor<8x512x64xbf16>) outs(%i : tensor<8x512x64xbf16>) -> tensor<8x512x64xbf16>
    %t0 = tensor.empty() : tensor<512x8x64xbf16>
    %t = linalg.transpose ins(%r : tensor<8x512x64xbf16>) outs(%t0 : tensor<512x8x64xbf16>) permutation = [1, 0, 2]
    return %t : tensor<512x8x64xbf16>
  }
}
