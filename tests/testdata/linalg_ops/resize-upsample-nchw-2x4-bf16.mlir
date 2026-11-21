module {
  func.func @main(%input: tensor<1x3x3x5xbf16>) -> tensor<1x3x6x20xbf16> {
    %init = tensor.empty() : tensor<1x3x6x20xbf16>
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(n, c, h, w) -> (n, c, h floordiv 2, w floordiv 4)>,
        affine_map<(n, c, h, w) -> (n, c, h, w)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%input : tensor<1x3x3x5xbf16>) outs(%init : tensor<1x3x6x20xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      linalg.yield %in : bf16
    } -> tensor<1x3x6x20xbf16>
    return %result : tensor<1x3x6x20xbf16>
  }
}
