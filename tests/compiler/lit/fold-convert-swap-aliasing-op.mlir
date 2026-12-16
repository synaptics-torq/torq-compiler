// RUN: iree-opt %s --split-input-file --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-fold-convert{lram-size=523008}))" | FileCheck %s

// An LRAM tensor is stored to XRAM for a reshape and loaded back. FoldConvert applies the
// reshape to the LRAM tensor, and the store and the load fold away.

// CHECK-LABEL: func.func @collapse
// CHECK-SAME:      (%[[X:[^:]+]]: tensor<3x4x4x1xbf16, #torq_hl<enc mem_space = lram>>)
// CHECK-NOT:     torq_hl.convert
// CHECK:         %[[R:.+]] = tensor.collapse_shape %[[X]] {{\[\[}}0], [1, 2], [3]]
// CHECK-SAME:      into tensor<3x16x1xbf16, #torq_hl<enc mem_space = lram>>
// CHECK-NOT:     torq_hl.convert
// CHECK:         return %[[R]]
func.func @collapse(%x: tensor<3x4x4x1xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<3x16x1xbf16, #torq_hl<enc mem_space = lram>> {
  %e0 = tensor.empty() : tensor<3x4x4x1xbf16>
  %stored = torq_hl.convert out(%e0 : tensor<3x4x4x1xbf16>) in(%x : tensor<3x4x4x1xbf16, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<3x4x4x1xbf16>
  %collapsed = tensor.collapse_shape %stored [[0], [1, 2], [3]] : tensor<3x4x4x1xbf16> into tensor<3x16x1xbf16>
  %e1 = tensor.empty() : tensor<3x16x1xbf16, #torq_hl<enc mem_space = lram>>
  %loaded = torq_hl.convert out(%e1 : tensor<3x16x1xbf16, #torq_hl<enc mem_space = lram>>) in(%collapsed : tensor<3x16x1xbf16>) {encoding = #torq_hl<enc mem_space = lram>} -> tensor<3x16x1xbf16, #torq_hl<enc mem_space = lram>>
  return %loaded : tensor<3x16x1xbf16, #torq_hl<enc mem_space = lram>>
}

// -----

// CHECK-LABEL: func.func @expand
// CHECK-SAME:      (%[[X:[^:]+]]: tensor<3x16x1xbf16, #torq_hl<enc mem_space = lram>>)
// CHECK-NOT:     torq_hl.convert
// CHECK:         %[[R:.+]] = tensor.expand_shape %[[X]] {{\[\[}}0], [1, 2], [3]]
// CHECK-SAME:      into tensor<3x4x4x1xbf16, #torq_hl<enc mem_space = lram>>
// CHECK-NOT:     torq_hl.convert
// CHECK:         return %[[R]]
func.func @expand(%x: tensor<3x16x1xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<3x4x4x1xbf16, #torq_hl<enc mem_space = lram>> {
  %e0 = tensor.empty() : tensor<3x16x1xbf16>
  %stored = torq_hl.convert out(%e0 : tensor<3x16x1xbf16>) in(%x : tensor<3x16x1xbf16, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<3x16x1xbf16>
  %expanded = tensor.expand_shape %stored [[0], [1, 2], [3]] output_shape [3, 4, 4, 1] : tensor<3x16x1xbf16> into tensor<3x4x4x1xbf16>
  %e1 = tensor.empty() : tensor<3x4x4x1xbf16, #torq_hl<enc mem_space = lram>>
  %loaded = torq_hl.convert out(%e1 : tensor<3x4x4x1xbf16, #torq_hl<enc mem_space = lram>>) in(%expanded : tensor<3x4x4x1xbf16>) {encoding = #torq_hl<enc mem_space = lram>} -> tensor<3x4x4x1xbf16, #torq_hl<enc mem_space = lram>>
  return %loaded : tensor<3x4x4x1xbf16, #torq_hl<enc mem_space = lram>>
}

// -----

// CHECK-LABEL: func.func @reshape
// CHECK-SAME:      (%[[X:[^:]+]]: tensor<1x2x16x1xbf16, #torq_hl<enc mem_space = lram>>)
// CHECK-NOT:     torq_hl.convert
// CHECK:         %[[R:.+]] = tensor.reshape %[[X]](
// CHECK-SAME:      -> tensor<1x4x8x1xbf16, #torq_hl<enc mem_space = lram>>
// CHECK-NOT:     torq_hl.convert
// CHECK:         return %[[R]]
func.func @reshape(%x: tensor<1x2x16x1xbf16, #torq_hl<enc mem_space = lram>>) -> tensor<1x4x8x1xbf16, #torq_hl<enc mem_space = lram>> {
  %shape = arith.constant dense<[1, 4, 8, 1]> : tensor<4xindex>
  %e0 = tensor.empty() : tensor<1x2x16x1xbf16>
  %stored = torq_hl.convert out(%e0 : tensor<1x2x16x1xbf16>) in(%x : tensor<1x2x16x1xbf16, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<1x2x16x1xbf16>
  %reshaped = tensor.reshape %stored(%shape) : (tensor<1x2x16x1xbf16>, tensor<4xindex>) -> tensor<1x4x8x1xbf16>
  %e1 = tensor.empty() : tensor<1x4x8x1xbf16, #torq_hl<enc mem_space = lram>>
  %loaded = torq_hl.convert out(%e1 : tensor<1x4x8x1xbf16, #torq_hl<enc mem_space = lram>>) in(%reshaped : tensor<1x4x8x1xbf16>) {encoding = #torq_hl<enc mem_space = lram>} -> tensor<1x4x8x1xbf16, #torq_hl<enc mem_space = lram>>
  return %loaded : tensor<1x4x8x1xbf16, #torq_hl<enc mem_space = lram>>
}

// -----

// A bitcast keeps the shape, so the bitcast of the LRAM tensor keeps the counts and strides of its
// source.

// CHECK-LABEL: func.func @bitcast_strided
// CHECK-SAME:      (%[[X:[^:]+]]: tensor<4x16xi16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>)
// CHECK-NOT:     torq_hl.convert
// CHECK:         %[[R:.+]] = "torq_hl.bitcast"(%[[X]])
// CHECK-SAME:      -> tensor<4x16xbf16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>
// CHECK-NOT:     torq_hl.convert
// CHECK:         return %[[R]]
func.func @bitcast_strided(%x: tensor<4x16xi16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>) -> tensor<4x16xbf16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>> {
  %e0 = tensor.empty() : tensor<4x16xi16>
  %stored = torq_hl.convert out(%e0 : tensor<4x16xi16>) in(%x : tensor<4x16xi16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<4x16xi16>
  %cast = "torq_hl.bitcast"(%stored) : (tensor<4x16xi16>) -> tensor<4x16xbf16>
  %e1 = tensor.empty() : tensor<4x16xbf16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>
  %loaded = torq_hl.convert out(%e1 : tensor<4x16xbf16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>) in(%cast : tensor<4x16xbf16>) {encoding = #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>} -> tensor<4x16xbf16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>
  return %loaded : tensor<4x16xbf16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>
}

// -----

// The counts and strides of the source are of its rank and don't describe a result of another
// shape, so the collapse of a strided LRAM tensor still runs in XRAM.

// CHECK-LABEL: func.func @collapse_strided
// CHECK:         torq_hl.convert {{.*}}encoding = #torq_hl<enc mem_space = xram>
// CHECK:         tensor.collapse_shape
// CHECK-SAME:      into tensor<64xbf16>
// CHECK:         torq_hl.convert {{.*}}encoding = #torq_hl<enc mem_space = lram>
func.func @collapse_strided(%x: tensor<4x16xbf16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>) -> tensor<64xbf16, #torq_hl<enc mem_space = lram>> {
  %e0 = tensor.empty() : tensor<4x16xbf16>
  %stored = torq_hl.convert out(%e0 : tensor<4x16xbf16>) in(%x : tensor<4x16xbf16, #torq_hl<enc mem_space = lram counts = [4, 16] strides = [32, 1]>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<4x16xbf16>
  %collapsed = tensor.collapse_shape %stored [[0, 1]] : tensor<4x16xbf16> into tensor<64xbf16>
  %e1 = tensor.empty() : tensor<64xbf16, #torq_hl<enc mem_space = lram>>
  %loaded = torq_hl.convert out(%e1 : tensor<64xbf16, #torq_hl<enc mem_space = lram>>) in(%collapsed : tensor<64xbf16>) {encoding = #torq_hl<enc mem_space = lram>} -> tensor<64xbf16, #torq_hl<enc mem_space = lram>>
  return %loaded : tensor<64xbf16, #torq_hl<enc mem_space = lram>>
}
