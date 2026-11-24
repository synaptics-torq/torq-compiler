// The per-pixel scale of a quantized LayerNorm, as in ConvNeXt: a [1,H,W,1] i8 activation is
// rescaled, multiplied by a uniform [1,1,1,C] constant into [1,H,W,C], and rescaled back to i8.
//
// The multiply reads the activation through a broadcast map, (d0, d1, d2, 0). Both ends being
// i8 still lets PreCalcI8TablePattern replay the chain at compile time into one 256-entry
// table, looked up on the [1,8,8,1] activation and then broadcast to [1,8,8,16]. Comparing
// against the llvm-cpu reference, which keeps the chain at runtime, checks that the
// precomputation and the broadcast are exact.
//
// Use --torq-disable-precalc-i8-table to keep the chain and compare the two forms.
module {
  func.func @main(%arg0: tensor<1x8x8x1xi8>) -> tensor<1x8x8x16xi8> {
    %unit_mult = "tosa.const"() <{values = dense<1073741824> : tensor<1xi32>}> : () -> tensor<1xi32>
    %unit_shift = "tosa.const"() <{values = dense<30> : tensor<1xi8>}> : () -> tensor<1xi8>
    %out_mult = "tosa.const"() <{values = dense<1854308352> : tensor<1xi32>}> : () -> tensor<1xi32>
    %out_shift = "tosa.const"() <{values = dense<34> : tensor<1xi8>}> : () -> tensor<1xi8>
    %zero_i32 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
    %zero_i8 = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
    %act_zp = "tosa.const"() <{values = dense<-18> : tensor<1xi8>}> : () -> tensor<1xi8>
    %out_zp = "tosa.const"() <{values = dense<-5> : tensor<1xi8>}> : () -> tensor<1xi8>
    %gamma = "tosa.const"() <{values = dense<5> : tensor<1x1x1x16xi32>}> : () -> tensor<1x1x1x16xi32>

    %act = tosa.rescale %arg0, %unit_mult, %unit_shift, %act_zp, %zero_i32 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x8x8x1xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi32>) -> tensor<1x8x8x1xi32>
    %prod = tosa.mul %act, %gamma, %zero_i8 : (tensor<1x8x8x1xi32>, tensor<1x1x1x16xi32>, tensor<1xi8>) -> tensor<1x8x8x16xi32>
    %out = tosa.rescale %prod, %out_mult, %out_shift, %zero_i32, %out_zp scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<1x8x8x16xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<1x8x8x16xi8>
    return %out : tensor<1x8x8x16xi8>
  }
}
