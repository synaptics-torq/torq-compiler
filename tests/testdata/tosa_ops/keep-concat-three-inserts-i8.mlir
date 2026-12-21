// Concat of three computed tensors along H: three partial inserts that together cover the
// whole destination, so KeepConcatInLram can keep it in LRAM.
func.func @main(%arg0: tensor<1x8x16x16xi8>, %arg1: tensor<1x8x16x16xi8>, %arg2: tensor<1x16x16x16xi8>) -> tensor<1x32x16x16xi8> {
  %0 = tosa.clamp %arg0 min_val(-100 : i8) max_val(100 : i8) : (tensor<1x8x16x16xi8>) -> tensor<1x8x16x16xi8>
  %1 = tosa.clamp %arg1 min_val(-50 : i8) max_val(50 : i8) : (tensor<1x8x16x16xi8>) -> tensor<1x8x16x16xi8>
  %2 = tosa.clamp %arg2 min_val(-20 : i8) max_val(20 : i8) : (tensor<1x16x16x16xi8>) -> tensor<1x16x16x16xi8>
  %3 = tosa.concat %0, %1, %2 axis(1) : (tensor<1x8x16x16xi8>, tensor<1x8x16x16xi8>, tensor<1x16x16x16xi8>) -> tensor<1x32x16x16xi8>
  return %3 : tensor<1x32x16x16xi8>
}
