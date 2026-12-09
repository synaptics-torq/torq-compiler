// One update gate of the NNNR3 int8 GRU (Synaptics/NNNR3 76k), copied from the TFLite import
// with the batch widened from 1 to 8, so that one random input covers more table entries.
// The sigmoid output z has zero point -128 and feeds two muls: z * h, and (1 - z) * h through
// sub -> rescale -> rescale.
//
// CastI32MulPattern cannot fold an input zero point of -128 into the mul (the offset +128 does
// not fit i8), so it leaves an i8-in/i16-out rescale in front of each mul. PreCalcI8TablePattern
// must replay the chain from the sigmoid input (or from z) up to that rescale and store it in one
// 256-entry i16 table. Comparing against the llvm-cpu reference checks that the replay is exact.
//
// Use --torq-disable-precalc-i8-table to keep the chain and compare the two forms.
module {
  func.func @main(%x: tensor<8x32xi8>, %h: tensor<8x32xi8>) -> (tensor<8x32xi8>, tensor<8x32xi8>) {
    %757 = "tosa.const"() <{values = dense<"0x808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808080808081818181818181828282828383848485868788898B8C8E909396999CA0A5AAAFB5BCC3CAD2DBE4EDF6000A131C252E363D444B51565B6064676A6D707274757778797A7B7C7C7D7D7E7E7E7E7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F7F"> : tensor<256xi8>}> : () -> tensor<256xi8>
    %766 = "tosa.const"() <{values = dense<1073741824> : tensor<1xi32>}> : () -> tensor<1xi32>
    %765 = "tosa.const"() <{values = dense<11> : tensor<1xi8>}> : () -> tensor<1xi8>
    %764 = "tosa.const"() <{values = dense<10> : tensor<1xi8>}> : () -> tensor<1xi8>
    %838 = "tosa.const"() <{values = dense<-128> : tensor<1xi8>}> : () -> tensor<1xi8>
    %839 = "tosa.const"() <{values = dense<0> : tensor<1xi32>}> : () -> tensor<1xi32>
    %751 = "tosa.const"() <{values = dense<2139094913> : tensor<1xi32>}> : () -> tensor<1xi32>
    %750 = "tosa.const"() <{values = dense<32> : tensor<1xi8>}> : () -> tensor<1xi8>
    %753 = "tosa.const"() <{values = dense<127> : tensor<i8>}> : () -> tensor<i8>
    %749 = tosa.const_shape values(dense<1> : tensor<2xindex>) : () -> !tosa.shape<2>
    %748 = "tosa.const"() <{values = dense<1073741952> : tensor<1xi32>}> : () -> tensor<1xi32>
    %747 = "tosa.const"() <{values = dense<49> : tensor<1xi8>}> : () -> tensor<1xi8>
    %754 = "tosa.const"() <{values = dense<30> : tensor<1xi8>}> : () -> tensor<1xi8>
    %840 = "tosa.const"() <{values = dense<0> : tensor<1xi8>}> : () -> tensor<1xi8>
    %733 = "tosa.const"() <{values = dense<1073754112> : tensor<1xi32>}> : () -> tensor<1xi32>
    %761 = "tosa.const"() <{values = dense<38> : tensor<1xi8>}> : () -> tensor<1xi8>
    %732 = "tosa.const"() <{values = dense<-1> : tensor<1xi8>}> : () -> tensor<1xi8>
    %939 = tosa.table %x, %757 : (tensor<8x32xi8>, tensor<256xi8>) -> tensor<8x32xi8>
    %944 = tosa.rescale %753, %766, %765, %838, %839 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<i8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi32>) -> tensor<i32>
    %945 = tosa.rescale %939, %766, %764, %838, %839 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<8x32xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi32>) -> tensor<8x32xi32>
    %946 = tosa.rescale %945, %751, %750, %839, %839 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<8x32xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi32>) -> tensor<8x32xi32>
    %947 = tosa.reshape %944, %749 : (tensor<i32>, !tosa.shape<2>) -> tensor<1x1xi32>
    %948 = tosa.sub %947, %946 : (tensor<1x1xi32>, tensor<8x32xi32>) -> tensor<8x32xi32>
    %949 = tosa.rescale %948, %748, %747, %839, %838 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<8x32xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<8x32xi8>
    %966 = tosa.rescale %949, %766, %754, %838, %839 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<8x32xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi32>) -> tensor<8x32xi32>
    %967 = tosa.rescale %h, %766, %754, %840, %839 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<8x32xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi32>) -> tensor<8x32xi32>
    %968 = tosa.mul %966, %967, %840 : (tensor<8x32xi32>, tensor<8x32xi32>, tensor<1xi8>) -> tensor<8x32xi32>
    %969 = tosa.rescale %968, %733, %761, %839, %732 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<8x32xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<8x32xi8>
    %z_i32 = tosa.rescale %939, %766, %754, %838, %839 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<8x32xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>, tensor<1xi32>) -> tensor<8x32xi32>
    %zh = tosa.mul %z_i32, %967, %840 : (tensor<8x32xi32>, tensor<8x32xi32>, tensor<1xi8>) -> tensor<8x32xi32>
    %zh_i8 = tosa.rescale %zh, %733, %761, %839, %732 scale32(true) rounding_mode<DOUBLE_ROUND> per_channel(false) input_unsigned(false) output_unsigned(false) : (tensor<8x32xi32>, tensor<1xi32>, tensor<1xi8>, tensor<1xi32>, tensor<1xi8>) -> tensor<8x32xi8>
    return %969, %zh_i8 : tensor<8x32xi8>, tensor<8x32xi8>
  }
}
