module {
  func.func @main(%input: tensor<1x8x24x16xi16>) -> tensor<1x4x8x16xi16> {
    %scale = tosa.const_shape values(dense<[2, 4, 2, 6]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %offset = tosa.const_shape values(dense<0> : tensor<2xindex>) : () -> !tosa.shape<2>
    %border = tosa.const_shape values(dense<[-2, -4]> : tensor<2xindex>) : () -> !tosa.shape<2>
    %result = tosa.resize %input, %scale, %offset, %border mode<NEAREST_NEIGHBOR> : (tensor<1x8x24x16xi16>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x4x8x16xi16>
    return %result : tensor<1x4x8x16xi16>
  }
}
