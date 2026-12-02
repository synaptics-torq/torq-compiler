// The operands (397 KB) fit in the LRAM of SL2610 but not in the LRAM of SR200. There
// tile-and-fuse splits the matmul first, and the CSS program of each LRAM tile then tiles its
// data for the CSS stack.
module {
  func.func @main(%arg0: tensor<1x12x25xi8>, %arg1: tensor<1x6400x12xi8>) -> tensor<1x6400x25xi16> {
    %cst = arith.constant dense<0> : tensor<1xi8>
    %cst_0 = arith.constant dense<0> : tensor<1xi8>
    %0 = tosa.matmul %arg1, %arg0, %cst, %cst_0 : (tensor<1x6400x12xi8>, tensor<1x12x25xi8>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x6400x25xi16>
    return %0 : tensor<1x6400x25xi16>
  }
}
