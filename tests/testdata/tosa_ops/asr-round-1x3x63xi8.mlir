// Rounding right shift of i8 by a constant: the shift amount must keep the i8 element type.
// The number of elements in the tensor is not a multiple of 2 to exercise data packing in this case
module {
  func.func @main(%arg0: tensor<1x3x63xi8>) -> tensor<1x3x63xi8> {
    %s = "tosa.const"() <{values = dense<3> : tensor<1x1x1xi8>}> : () -> tensor<1x1x1xi8>
    %r = tosa.arithmetic_right_shift %arg0, %s round(true) : (tensor<1x3x63xi8>, tensor<1x1x1xi8>) -> tensor<1x3x63xi8>
    return %r : tensor<1x3x63xi8>
  }
}
