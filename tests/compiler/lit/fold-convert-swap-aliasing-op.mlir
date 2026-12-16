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
