// Elementwise i32 bias-add that reuses its LRAM input buffer in-place and tiles across the CSS
// DTCM stack with a partial peeled tile (5 = 2 + 2 + 1 channels of 55x55xi32).
module {
  func.func @main(%x: tensor<5x55x55xi32>, %b: tensor<5xi32>) -> tensor<5x55x55xi32> {
    %e = tensor.empty() : tensor<5x55x55xi32>
    %r = linalg.generic {
      indexing_maps = [
        affine_map<(d0, d1, d2) -> (d0, d1, d2)>,
        affine_map<(d0, d1, d2) -> (d0)>,
        affine_map<(d0, d1, d2) -> (d0, d1, d2)>
      ],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%x, %b : tensor<5x55x55xi32>, tensor<5xi32>) outs(%e : tensor<5x55x55xi32>) {
    ^bb0(%in0: i32, %in1: i32, %out0: i32):
      %s = arith.addi %in0, %in1 : i32
      linalg.yield %s : i32
    } -> tensor<5x55x55xi32>
    return %r : tensor<5x55x55xi32>
  }
}
