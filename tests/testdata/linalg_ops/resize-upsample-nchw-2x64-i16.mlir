module {
  func.func @main(%input: tensor<1x3x3x5xi16>) -> tensor<1x3x6x320xi16> {
    %init = tensor.empty() : tensor<1x3x6x320xi16>
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(n, c, h, w) -> (n, c, h floordiv 2, w floordiv 64)>,
        affine_map<(n, c, h, w) -> (n, c, h, w)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%input : tensor<1x3x3x5xi16>) outs(%init : tensor<1x3x6x320xi16>) {
    ^bb0(%in: i16, %out: i16):
      linalg.yield %in : i16
    } -> tensor<1x3x6x320xi16>
    return %result : tensor<1x3x6x320xi16>
  }
}
