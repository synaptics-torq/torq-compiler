module {
  func.func @main(%input: tensor<1x3x8x24xi8>) -> tensor<1x3x4x8xi8> {
    %init = tensor.empty() : tensor<1x3x4x8xi8>
    %result = linalg.generic {
      indexing_maps = [
        affine_map<(n, c, h, w) -> (n, c, h * 2, w * 3)>,
        affine_map<(n, c, h, w) -> (n, c, h, w)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]
    } ins(%input : tensor<1x3x8x24xi8>) outs(%init : tensor<1x3x4x8xi8>) {
    ^bb0(%in: i8, %out: i8):
      linalg.yield %in : i8
    } -> tensor<1x3x4x8xi8>
    return %result : tensor<1x3x4x8xi8>
  }
}
