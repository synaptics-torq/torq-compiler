module {
  func.func @main(%input: tensor<1x3x8x24xi16>) -> tensor<1x3x4x8xi16> {
    %init = tensor.empty() : tensor<1x3x4x8xi16>
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(n, c, h, w) -> (n, c, h * 2, w * 3)>,
        affine_map<(n, c, h, w) -> (n, c, h, w)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%input : tensor<1x3x8x24xi16>) outs(%init : tensor<1x3x4x8xi16>) {
    ^bb0(%in: i16, %out: i16):
      linalg.yield %in : i16
    } -> tensor<1x3x4x8xi16>
    return %result : tensor<1x3x4x8xi16>
  }
}
