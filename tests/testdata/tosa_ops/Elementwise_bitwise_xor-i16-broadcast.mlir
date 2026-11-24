module {
  func.func @main(%arg0: tensor<1x20x64xi16>, %arg1: tensor<1x1x1xi16>) -> tensor<1x20x64xi16> {
    %0 = tosa.bitwise_xor %arg0, %arg1 : (tensor<1x20x64xi16>, tensor<1x1x1xi16>) -> tensor<1x20x64xi16>
    return %0 : tensor<1x20x64xi16>
  }
}