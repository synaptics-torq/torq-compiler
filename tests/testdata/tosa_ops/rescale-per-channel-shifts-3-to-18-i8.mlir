// A per-channel rescale whose channels have shifts from 3 to 18: each channel must keep the bits
// of its own multiplier. At the smallest shift (3), the multiplier of the shift-18 channel is
// truncated to 0 and its outputs are off by up to 14.
module {
  func.func @main(%arg0: tensor<1x1x4x7xi8>) -> tensor<1x1x4x7xi8> {
    %0 = tosa.cast %arg0 : (tensor<1x1x4x7xi8>) -> tensor<1x1x4x7xi32>
    %multiplier = "tosa.const"() <{values = dense<[32165, 25214, 5784, 56617, 32941, 6081, 3360]> : tensor<7xi32>}> : () -> tensor<7xi32>
    %shift = "tosa.const"() <{values = dense<[18, 13, 3, 10, 15, 12, 4]> : tensor<7xi8>}> : () -> tensor<7xi8>
    %input_zp = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
    %output_zp = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
    %1 = tosa.rescale %0, %multiplier, %shift, %input_zp, %output_zp scale32(true) rounding_mode<SINGLE_ROUND> per_channel(true) input_unsigned(false) output_unsigned(false) : (tensor<1x1x4x7xi32>, tensor<7xi32>, tensor<7xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x1x4x7xi8>
    return %1 : tensor<1x1x4x7xi8>
  }
}
