module {
  func.func @main(%arg0: tensor<1x20x64xi8>, %arg1: tensor<1x1x1xi8>) -> tensor<1x20x64xi8> {
    %0 = tosa.bitwise_xor %arg0, %arg1 : (tensor<1x20x64xi8>, tensor<1x1x1xi8>) -> tensor<1x20x64xi8>
    return %0 : tensor<1x20x64xi8>
  }
}