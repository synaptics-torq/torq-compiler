// YOLO stem: s2 3x3 conv, top/left pad, 320x320x3. Each H tile inserts its rows into an empty
// tensor below a pad row that the conv pads itself, and KeepConcatInLram keeps that insert in LRAM.
func.func @main(%arg0: tensor<1x320x320x3xi8>) -> tensor<1x160x160x16xi8> {
  %w = "tosa.const"() <{values = dense<[[[[1, -2, 3], [-1, 2, -3], [2, 1, -1]], [[0, 1, -2], [3, -1, 1], [-2, 2, 0]], [[1, 0, -1], [2, -2, 1], [-3, 1, 2]]]]> : tensor<1x3x3x3xi8>}> : () -> tensor<1x3x3x3xi8>
  %m = tosa.const_shape values(dense<[16, 1, 1, 1]> : tensor<4xindex>) : () -> !tosa.shape<4>
  %wt = tosa.tile %w, %m : (tensor<1x3x3x3xi8>, !tosa.shape<4>) -> tensor<16x3x3x3xi8>
  %b = "tosa.const"() <{values = dense<64> : tensor<16xi32>}> : () -> tensor<16xi32>
  %mult = "tosa.const"() <{values = dense<1500000000> : tensor<16xi32>}> : () -> tensor<16xi32>
  %shift = "tosa.const"() <{values = dense<38> : tensor<16xi8>}> : () -> tensor<16xi8>
  %zp_i8 = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
  %zp_in = "tosa.const"() <{values = dense<-128> : tensor<1xi8>}> : () -> tensor<1xi8>
  %zp_i32 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
  %c = tosa.conv2d %arg0, %wt, %b, %zp_in, %zp_i8 pad([1, 0, 1, 0]) stride([2, 2]) dilation([1, 1]) acc_type(i32) : (tensor<1x320x320x3xi8>, tensor<16x3x3x3xi8>, tensor<16xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x160x160x16xi32>
  %r = tosa.rescale %c, %mult, %shift, %zp_i32, %zp_i8 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(true) input_unsigned(false) output_unsigned(false) : (tensor<1x160x160x16xi32>, tensor<16xi32>, tensor<16xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x160x160x16xi8>
  return %r : tensor<1x160x160x16xi8>
}
