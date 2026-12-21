// Concat that inserts the same computed tensor at rows 0 and 24: KeepConcatInLram can keep all
// three inserts in LRAM, each with its own copy of the duplicated source.
func.func @main(%arg0: tensor<1x8x16x16xi8>, %arg1: tensor<1x16x16x16xi8>) -> tensor<1x32x16x16xi8> {
  %0 = tosa.clamp %arg0 min_val(-100 : i8) max_val(100 : i8) : (tensor<1x8x16x16xi8>) -> tensor<1x8x16x16xi8>
  %1 = tosa.clamp %arg1 min_val(-20 : i8) max_val(20 : i8) : (tensor<1x16x16x16xi8>) -> tensor<1x16x16x16xi8>
  %2 = tosa.concat %0, %1, %0 axis(1) : (tensor<1x8x16x16xi8>, tensor<1x16x16x16xi8>, tensor<1x8x16x16xi8>) -> tensor<1x32x16x16xi8>
  return %2 : tensor<1x32x16x16xi8>
}
