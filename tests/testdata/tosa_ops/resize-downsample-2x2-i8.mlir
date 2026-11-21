// TFL-legalized nearest-neighbor resize with half_pixel_centers=false.
module {
  func.func @main(%input: tensor<1x8x8x32xi8>) -> tensor<1x4x4x32xi8> {
    %scale = tosa.const_shape values(dense<[2, 4, 2, 4]> : tensor<4xindex>) : () -> !tosa.shape<4>
    %offset = tosa.const_shape values(dense<0> : tensor<2xindex>) : () -> !tosa.shape<2>
    %border = tosa.const_shape values(dense<-2> : tensor<2xindex>) : () -> !tosa.shape<2>
    %result = tosa.resize %input, %scale, %offset, %border mode<NEAREST_NEIGHBOR> : (tensor<1x8x8x32xi8>, !tosa.shape<4>, !tosa.shape<2>, !tosa.shape<2>) -> tensor<1x4x4x32xi8>
    return %result : tensor<1x4x4x32xi8>
  }
}
