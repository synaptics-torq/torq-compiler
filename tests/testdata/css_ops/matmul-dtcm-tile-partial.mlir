// Same as matmul-dtcm-tile.mlir, but the tile size (406 rows) does not divide the row count: the
// CSS program has a second loop for the partial tile at the end.
module {
  func.func @main(%arg0: tensor<1x12x25xi8>, %arg1: tensor<1x3250x12xi8>) -> tensor<1x3250x25xi16> {
    %cst = arith.constant dense<0> : tensor<1xi8>
    %cst_0 = arith.constant dense<0> : tensor<1xi8>
    %0 = tosa.matmul %arg1, %arg0, %cst, %cst_0 : (tensor<1x3250x12xi8>, tensor<1x12x25xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x3250x25xi16>
    return %0 : tensor<1x3250x25xi16>
  }
}
