// The operands (199 KB) fit in LRAM but not on the CSS stack: the CSS program runs the matmul in
// tiles of 400 rows and moves the data of each tile with the CDMA. The tile size divides the row
// count.
module {
  func.func @main(%arg0: tensor<1x12x25xi8>, %arg1: tensor<1x3200x12xi8>) -> tensor<1x3200x25xi16> {
    %cst = arith.constant dense<0> : tensor<1xi8>
    %cst_0 = arith.constant dense<0> : tensor<1xi8>
    %0 = tosa.matmul %arg1, %arg0, %cst, %cst_0 : (tensor<1x3200x12xi8>, tensor<1x12x25xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x3200x25xi16>
    return %0 : tensor<1x3200x25xi16>
  }
}
