// An integer iota computed from its indices alone (2 * i + 1), as ONNX Range builds the position
// offsets of a batch-prefill decoder once --torq-batch-sizes makes the chunk length static, added
// to an i32 input. The slices have no index kernel: the iota has to be folded into a constant.
module {
  func.func @main(%arg0: tensor<1x64xi32>) -> tensor<1x64xi32> {
    %c1 = arith.constant 1 : i32
    %c2 = arith.constant 2 : i32
    %ei = tensor.empty() : tensor<1x64xi32>
    %iota = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} outs(%ei : tensor<1x64xi32>) {
    ^bb0(%out: i32):
      %i = linalg.index 1 : index
      %ii = arith.index_cast %i : index to i32
      %m = arith.muli %ii, %c2 : i32
      %a = arith.addi %m, %c1 : i32
      linalg.yield %a : i32
    } -> tensor<1x64xi32>
    %e = tensor.empty() : tensor<1x64xi32>
    %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]} ins(%arg0, %iota : tensor<1x64xi32>, tensor<1x64xi32>) outs(%e : tensor<1x64xi32>) {
    ^bb0(%x: i32, %p: i32, %out: i32):
      %s = arith.addi %x, %p : i32
      linalg.yield %s : i32
    } -> tensor<1x64xi32>
    return %0 : tensor<1x64xi32>
  }
}
