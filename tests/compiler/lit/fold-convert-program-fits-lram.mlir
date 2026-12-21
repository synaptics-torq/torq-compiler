// RUN: iree-opt %s --split-input-file --pass-pipeline="builtin.module(func.func(torq-fold-convert{lram-size=7200}))" | FileCheck %s

// A kernel reads the padded input in place when its program still fits in LRAM:
// 256 (out) + 8 + 1024 (padded input) + 256 + 5120 (code) <= 7200.
#lram = #torq_hl<enc mem_space = lram>
#padded = #torq_hl<enc mem_space = lram counts = [1, 16, 8] strides = [512, 32, 1]>

// CHECK-LABEL: func.func @padded_input_fits
// CHECK-NOT:     torq_hl.convert
// CHECK:         torq_hl.mul"(%{{.*}}, %{{.*}}, %arg0, %arg1)
func.func @padded_input_fits(%a: tensor<1x16x8xbf16, #padded>, %b: tensor<1x16x8xbf16, #lram>, %s: tensor<2xi32, #lram>) -> tensor<1x16x8xbf16, #lram> {
  %0 = tensor.empty() : tensor<1x16x8xbf16, #lram>
  %1 = torq_hl.convert out(%0 : tensor<1x16x8xbf16, #lram>) in(%a : tensor<1x16x8xbf16, #padded>) {encoding = #lram} -> tensor<1x16x8xbf16, #lram>
  %2 = tensor.empty() : tensor<1x16x8xbf16, #lram>
  %3 = "torq_hl.mul"(%2, %s, %1, %b) <{output_max = 2139095040 : i32, output_min = -8388608 : i32, output_zp = 0 : i32, shift = 0 : i8}> : (tensor<1x16x8xbf16, #lram>, tensor<2xi32, #lram>, tensor<1x16x8xbf16, #lram>, tensor<1x16x8xbf16, #lram>) -> tensor<1x16x8xbf16, #lram>
  return %3 : tensor<1x16x8xbf16, #lram>
}

// -----

// The dense copy keeps the program in LRAM: 640 + 8 + 640 + 640 + 5120 <= 7200. With the padded
// input it would not: 640 + 8 + 1024 + 640 + 5120 > 7200.
#lram = #torq_hl<enc mem_space = lram>
#padded = #torq_hl<enc mem_space = lram counts = [1, 16, 20] strides = [512, 32, 1]>

// CHECK-LABEL: func.func @padded_input_does_not_fit
// CHECK:         %[[DENSE:.*]] = torq_hl.convert {{.*}} in(%arg0
// CHECK:         torq_hl.mul"(%{{.*}}, %{{.*}}, %[[DENSE]], %arg1)
func.func @padded_input_does_not_fit(%a: tensor<1x16x20xbf16, #padded>, %b: tensor<1x16x20xbf16, #lram>, %s: tensor<2xi32, #lram>) -> tensor<1x16x20xbf16, #lram> {
  %0 = tensor.empty() : tensor<1x16x20xbf16, #lram>
  %1 = torq_hl.convert out(%0 : tensor<1x16x20xbf16, #lram>) in(%a : tensor<1x16x20xbf16, #padded>) {encoding = #lram} -> tensor<1x16x20xbf16, #lram>
  %2 = tensor.empty() : tensor<1x16x20xbf16, #lram>
  %3 = "torq_hl.mul"(%2, %s, %1, %b) <{output_max = 2139095040 : i32, output_min = -8388608 : i32, output_zp = 0 : i32, shift = 0 : i8}> : (tensor<1x16x20xbf16, #lram>, tensor<2xi32, #lram>, tensor<1x16x20xbf16, #lram>, tensor<1x16x20xbf16, #lram>) -> tensor<1x16x20xbf16, #lram>
  return %3 : tensor<1x16x20xbf16, #lram>
}
