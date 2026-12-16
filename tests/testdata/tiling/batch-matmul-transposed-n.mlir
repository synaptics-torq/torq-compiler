// The ASR encoder's subsampling projection: [1,498,2016] x [1,2016,576], stored transposed as
// [1,576,498]. The tile is rooted on the transpose, whose last dimension is the matmul's M.
module {
  func.func @main(%a: tensor<1x498x2016xbf16>, %w: tensor<1x2016x576xbf16>) -> tensor<1x576x498xbf16> {
    %c = arith.constant 0.0 : bf16
    %e = tensor.empty() : tensor<1x498x576xbf16>
    %i = linalg.fill ins(%c : bf16) outs(%e : tensor<1x498x576xbf16>) -> tensor<1x498x576xbf16>
    %r = linalg.batch_matmul ins(%a, %w : tensor<1x498x2016xbf16>, tensor<1x2016x576xbf16>) outs(%i : tensor<1x498x576xbf16>) -> tensor<1x498x576xbf16>
    %t0 = tensor.empty() : tensor<1x576x498xbf16>
    %t = linalg.transpose ins(%r : tensor<1x498x576xbf16>) outs(%t0 : tensor<1x576x498xbf16>) permutation = [0, 2, 1]
    return %t : tensor<1x576x498xbf16>
  }
}
