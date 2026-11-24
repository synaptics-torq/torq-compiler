// Shift amounts must be non-negative and less than the i8 element width.
// TORQ_INPUT_DATA_RANGE: 0 8
module {
  func.func @main(%arg0: tensor<2x13x100xi8>, %arg1: tensor<1x13x1xi8>) -> tensor<2x13x100xi8> {
    %0 = tosa.arithmetic_right_shift %arg0, %arg1 round(true) : (tensor<2x13x100xi8>, tensor<1x13x1xi8>) -> tensor<2x13x100xi8>
    return %0 : tensor<2x13x100xi8>
  }
}

