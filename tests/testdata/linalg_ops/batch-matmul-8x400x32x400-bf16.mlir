// RT-DETR MatMul_877: a one-matrix tile split along M between the slices.
module {
  func.func @main(%a: tensor<8x400x32xbf16>, %b: tensor<8x32x400xbf16>) -> tensor<8x400x400xbf16> {
    %c = arith.constant 0.0 : bf16
    %e = tensor.empty() : tensor<8x400x400xbf16>
    %i = linalg.fill ins(%c : bf16) outs(%e : tensor<8x400x400xbf16>) -> tensor<8x400x400xbf16>
    %r = linalg.batch_matmul ins(%a, %b : tensor<8x400x32xbf16>, tensor<8x32x400xbf16>) outs(%i : tensor<8x400x400xbf16>) -> tensor<8x400x400xbf16>
    return %r : tensor<8x400x400xbf16>
  }
}
