module {
  func.func @main(%arg0: tensor<1x20x64xbf16>, %arg1: tensor<1x1x1xbf16>) -> tensor<1x20x64xbf16> {
    %0 = tosa.minimum %arg0, %arg1 : (tensor<1x20x64xbf16>, tensor<1x1x1xbf16>) -> tensor<1x20x64xbf16>
    return %0 : tensor<1x20x64xbf16>
  }
}