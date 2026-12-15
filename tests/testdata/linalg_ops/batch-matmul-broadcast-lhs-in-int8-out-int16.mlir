// An i8 x i8 -> i16 batch_matmul whose LHS is a [M,K] -> [B,M,K] batch broadcast. The
// broadcast-generic rewrite only builds a float multiply-add, so it must not fire here.
module {
  func.func @main(%arg0: tensor<32x64xi8>, %arg1: tensor<4x64x32xi8>) -> (tensor<4x32x32xi16>) {
    %cst = arith.constant 0 : i16
    %0 = tensor.empty() : tensor<4x32x32xi16>
    %init = linalg.fill ins(%cst : i16) outs(%0 : tensor<4x32x32xi16>) -> tensor<4x32x32xi16>
    %b_init = tensor.empty() : tensor<4x32x64xi8>
    %b = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2) -> (d1, d2)>,
                       affine_map<(d0, d1, d2) -> (d0, d1, d2)>],
      iterator_types = ["parallel", "parallel", "parallel"]
    } ins(%arg0 : tensor<32x64xi8>) outs(%b_init : tensor<4x32x64xi8>) {
    ^bb0(%in: i8, %out: i8):
      linalg.yield %in : i8
    } -> tensor<4x32x64xi8>
    %result = linalg.batch_matmul ins(%b, %arg1 : tensor<4x32x64xi8>, tensor<4x64x32xi8>) outs(%init : tensor<4x32x32xi16>) -> tensor<4x32x32xi16>
    return %result : tensor<4x32x32xi16>
  }
}
