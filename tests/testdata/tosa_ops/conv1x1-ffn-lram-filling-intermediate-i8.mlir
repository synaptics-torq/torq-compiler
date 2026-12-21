// Int8 transformer FFN: 1x1 conv 512->3200 + rescale/clamp, 1x1 conv 3200->512 + rescale, over
// 162 tokens on H. The 3200x162 i8 intermediate (518,400 B) just fits in LRAM. The tile-fit
// probe used to treat the FFN-up tile write-back as a concat and keep that whole output in LRAM,
// so the conv tiled 7 channels x 1 token (74,196 tiles). Now it tiles like 160 or 170 tokens do.
func.func @main(%arg0: tensor<1x162x1x512xi8>) -> tensor<1x162x1x512xi8> {
  %w1 = "tosa.const"() <{values = dense<7> : tensor<3200x1x1x512xi8>}> : () -> tensor<3200x1x1x512xi8>
  %b1 = "tosa.const"() <{values = dense<1024> : tensor<3200xi32>}> : () -> tensor<3200xi32>
  %mult1 = "tosa.const"() <{values = dense<1500000000> : tensor<3200xi32>}> : () -> tensor<3200xi32>
  %shift1 = "tosa.const"() <{values = dense<40> : tensor<3200xi8>}> : () -> tensor<3200xi8>
  %w2 = "tosa.const"() <{values = dense<7> : tensor<512x1x1x3200xi8>}> : () -> tensor<512x1x1x3200xi8>
  %b2 = "tosa.const"() <{values = dense<1024> : tensor<512xi32>}> : () -> tensor<512xi32>
  %mult2 = "tosa.const"() <{values = dense<1500000000> : tensor<512xi32>}> : () -> tensor<512xi32>
  %shift2 = "tosa.const"() <{values = dense<43> : tensor<512xi8>}> : () -> tensor<512xi8>
  %zp0_i8 = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %zpm1_i8 = "tosa.const"() <{values = dense<-1> : tensor<1xi8>}> : () -> tensor<1xi8>
  %zpmin_i8 = "tosa.const"() <{values = dense<-128> : tensor<1xi8>}> : () -> tensor<1xi8>
  %zp0_i32 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
  %c1 = tosa.conv2d %arg0, %w1, %b1, %zp0_i8, %zp0_i8 pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x162x1x512xi8>, tensor<3200x1x1x512xi8>, tensor<3200xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x162x1x3200xi32>
  %r1 = tosa.rescale %c1, %mult1, %shift1, %zp0_i32, %zpmin_i8 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(true) input_unsigned(false) output_unsigned(false) : (tensor<1x162x1x3200xi32>, tensor<3200xi32>, tensor<3200xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x162x1x3200xi8>
  %a1 = tosa.clamp %r1 min_val(-128 : i8) max_val(127 : i8) : (tensor<1x162x1x3200xi8>) -> tensor<1x162x1x3200xi8>
  %c2 = tosa.conv2d %a1, %w2, %b2, %zpmin_i8, %zp0_i8 pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x162x1x3200xi8>, tensor<512x1x1x3200xi8>, tensor<512xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x162x1x512xi32>
  %r2 = tosa.rescale %c2, %mult2, %shift2, %zp0_i32, %zpm1_i8 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(true) input_unsigned(false) output_unsigned(false) : (tensor<1x162x1x512xi32>, tensor<512xi32>, tensor<512xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x162x1x512xi8>
  return %r2 : tensor<1x162x1x512xi8>
}
