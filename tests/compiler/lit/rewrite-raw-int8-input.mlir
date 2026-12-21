// RUN: iree-opt %s --pass-pipeline="builtin.module(func.func(torq-rewrite-raw-int8-input))" --split-input-file | FileCheck %s
// RUN: iree-opt %s --split-input-file --pass-pipeline="builtin.module(torq-tosa-transformation-pipeline)" | FileCheck %s --check-prefix=OFF
// RUN: iree-opt %s --split-input-file --torq-eliminate-input-quantize-prefix --pass-pipeline="builtin.module(torq-tosa-transformation-pipeline)" | FileCheck %s --check-prefix=DEFAULT

// DEFAULT-LABEL: func.func @raw_pixels(
// DEFAULT-SAME: tensor<1x3x2x2xi8>
// OFF-LABEL: func.func @raw_pixels(
// OFF-SAME: tensor<1x3x2x2xf32>
// CHECK-LABEL: func.func @raw_pixels(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x3x2x2xi8>
// CHECK-NOT: tosa.mul
// CHECK-NOT: tosa.add
// CHECK: %[[TRANSPOSE:.*]] = tosa.transpose %[[ARG]] perms([0, 2, 3, 1])
// CHECK: tosa.conv2d %[[TRANSPOSE]],
func.func @raw_pixels(%arg: tensor<1x3x2x2xf32>) -> tensor<1x2x2x1xi32> {
  %scale = tosa.const values(dense<254.999985> : tensor<1x1x1x1xf32>) : () -> tensor<1x1x1x1xf32>
  %shift = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %zp = tosa.const values(dense<-128> : tensor<1x1x1x1xi32>) : () -> tensor<1x1x1x1xi32>
  %w = tosa.const values(dense<1> : tensor<1x1x1x3xi8>) : () -> tensor<1x1x1x3xi8>
  %b = tosa.const values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
  %izp = tosa.const values(dense<-128> : tensor<1xi8>) : () -> tensor<1xi8>
  %m = tosa.mul %arg, %scale, %shift : (tensor<1x3x2x2xf32>, tensor<1x1x1x1xf32>, tensor<1xi8>) -> tensor<1x3x2x2xf32>
  %i = tosa.cast %m : (tensor<1x3x2x2xf32>) -> tensor<1x3x2x2xi32>
  %a = tosa.add %i, %zp : (tensor<1x3x2x2xi32>, tensor<1x1x1x1xi32>) -> tensor<1x3x2x2xi32>
  %q = tosa.cast %a : (tensor<1x3x2x2xi32>) -> tensor<1x3x2x2xi8>
  %t = tosa.transpose %q perms([0, 2, 3, 1]) : (tensor<1x3x2x2xi8>) -> tensor<1x2x2x3xi8>
  %c = tosa.conv2d %t, %w, %b, %izp, %shift pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x2x2x3xi8>, tensor<1x1x1x3xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x2x2x1xi32>
  return %c : tensor<1x2x2x1xi32>
}

// -----

// A different zero point does not implement the raw-pixels-minus-128 contract.
// CHECK-LABEL: func.func @other_zero_point(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x3x2x2xf32>
// CHECK: tosa.mul %[[ARG]],
// CHECK: tosa.add
func.func @other_zero_point(%arg: tensor<1x3x2x2xf32>) -> tensor<1x2x2x1xi32> {
  %scale = tosa.const values(dense<255.0> : tensor<1x1x1x1xf32>) : () -> tensor<1x1x1x1xf32>
  %shift = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %zp = tosa.const values(dense<-127> : tensor<1x1x1x1xi32>) : () -> tensor<1x1x1x1xi32>
  %w = tosa.const values(dense<1> : tensor<1x1x1x3xi8>) : () -> tensor<1x1x1x3xi8>
  %b = tosa.const values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
  %izp = tosa.const values(dense<-128> : tensor<1xi8>) : () -> tensor<1xi8>
  %m = tosa.mul %arg, %scale, %shift : (tensor<1x3x2x2xf32>, tensor<1x1x1x1xf32>, tensor<1xi8>) -> tensor<1x3x2x2xf32>
  %i = tosa.cast %m : (tensor<1x3x2x2xf32>) -> tensor<1x3x2x2xi32>
  %a = tosa.add %i, %zp : (tensor<1x3x2x2xi32>, tensor<1x1x1x1xi32>) -> tensor<1x3x2x2xi32>
  %q = tosa.cast %a : (tensor<1x3x2x2xi32>) -> tensor<1x3x2x2xi8>
  %t = tosa.transpose %q perms([0, 2, 3, 1]) : (tensor<1x3x2x2xi8>) -> tensor<1x2x2x3xi8>
  %c = tosa.conv2d %t, %w, %b, %izp, %shift pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x2x2x3xi8>, tensor<1x1x1x3xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x2x2x1xi32>
  return %c : tensor<1x2x2x1xi32>
}

// -----

// The prefix cannot be deleted while another consumer still needs its FP32 value.
// CHECK-LABEL: func.func @shared_mul(
// CHECK-SAME: %[[ARG:.*]]: tensor<1x3x2x2xf32>
// CHECK: %[[M:.*]] = tosa.mul %[[ARG]],
// CHECK: return {{.*}}%[[M]]
func.func @shared_mul(%arg: tensor<1x3x2x2xf32>) -> (tensor<1x2x2x1xi32>, tensor<1x3x2x2xf32>) {
  %scale = tosa.const values(dense<255.0> : tensor<1x1x1x1xf32>) : () -> tensor<1x1x1x1xf32>
  %shift = tosa.const values(dense<0> : tensor<1xi8>) : () -> tensor<1xi8>
  %zp = tosa.const values(dense<-128> : tensor<1x1x1x1xi32>) : () -> tensor<1x1x1x1xi32>
  %w = tosa.const values(dense<1> : tensor<1x1x1x3xi8>) : () -> tensor<1x1x1x3xi8>
  %b = tosa.const values(dense<0> : tensor<1xi32>) : () -> tensor<1xi32>
  %izp = tosa.const values(dense<-128> : tensor<1xi8>) : () -> tensor<1xi8>
  %m = tosa.mul %arg, %scale, %shift : (tensor<1x3x2x2xf32>, tensor<1x1x1x1xf32>, tensor<1xi8>) -> tensor<1x3x2x2xf32>
  %i = tosa.cast %m : (tensor<1x3x2x2xf32>) -> tensor<1x3x2x2xi32>
  %a = tosa.add %i, %zp : (tensor<1x3x2x2xi32>, tensor<1x1x1x1xi32>) -> tensor<1x3x2x2xi32>
  %q = tosa.cast %a : (tensor<1x3x2x2xi32>) -> tensor<1x3x2x2xi8>
  %t = tosa.transpose %q perms([0, 2, 3, 1]) : (tensor<1x3x2x2xi8>) -> tensor<1x2x2x3xi8>
  %c = tosa.conv2d %t, %w, %b, %izp, %shift pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(i32) : (tensor<1x2x2x3xi8>, tensor<1x1x1x3xi8>, tensor<1xi32>, tensor<1xi8>, tensor<1xi8>) -> tensor<1x2x2x1xi32>
  return %c, %m : tensor<1x2x2x1xi32>, tensor<1x3x2x2xf32>
}
