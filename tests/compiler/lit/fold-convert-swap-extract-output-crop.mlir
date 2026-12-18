// RUN: iree-opt %s --split-input-file --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-fold-convert{lram-size=523008}))" | FileCheck %s

// The dispatch output is the leading rows of an LRAM tensor, cropped with a rank-reducing slice
// (a transposed conv computes rows past the end). FoldConvert crops the LRAM tensor and stores
// only the crop, so the store writes it straight into the output.

// CHECK-LABEL: func.func @output_crop
// CHECK-SAME:      (%[[X:[^:]+]]: tensor<1x6x1x8xi8, #torq_hl<enc mem_space = lram>>,
// CHECK-SAME:      %[[OUT:[^:]+]]:
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[X]][0, 0, 0, 0] [1, 4, 1, 8] [1, 1, 1, 1]
// CHECK-SAME:      to tensor<1x4x1x8xi8, #torq_hl<enc mem_space = lram>>
// CHECK:         %[[CROP:.+]] = tensor.collapse_shape %[[SLICE]] {{\[\[}}0, 1], [2, 3]]
// CHECK-SAME:      into tensor<4x8xi8, #torq_hl<enc mem_space = lram>>
// CHECK:         %[[STORED:.+]] = torq_hl.convert out(%{{.+}} : tensor<4x8xi8>) in(%[[CROP]] :
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[STORED]], %[[OUT]]
func.func @output_crop(%x: tensor<1x6x1x8xi8, #torq_hl<enc mem_space = lram>>, %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi8>>) {
  %e = tensor.empty() : tensor<1x6x1x8xi8>
  %stored = torq_hl.convert out(%e : tensor<1x6x1x8xi8>) in(%x : tensor<1x6x1x8xi8, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<1x6x1x8xi8>
  %crop = tensor.extract_slice %stored[0, 0, 0, 0] [1, 4, 1, 8] [1, 1, 1, 1] : tensor<1x6x1x8xi8> to tensor<4x8xi8>
  iree_tensor_ext.dispatch.tensor.store %crop, %out, offsets = [0, 0], sizes = [4, 8], strides = [1, 1] : tensor<4x8xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x8xi8>>
  return
}

// -----

// The same crop, read by something other than a store to the dispatch output: a rank-reducing
// slice is left as is.

// CHECK-LABEL: func.func @crop_not_output
// CHECK-SAME:      (%[[X:[^:]+]]: tensor<1x6x1x8xi8, #torq_hl<enc mem_space = lram>>)
// CHECK:         %[[STORED:.+]] = torq_hl.convert out(%{{.+}} : tensor<1x6x1x8xi8>) in(%[[X]] :
// CHECK:         %[[CROP:.+]] = tensor.extract_slice %[[STORED]][0, 0, 0, 0] [1, 4, 1, 8]
// CHECK-SAME:      to tensor<4x8xi8>
// CHECK:         return %[[CROP]]
func.func @crop_not_output(%x: tensor<1x6x1x8xi8, #torq_hl<enc mem_space = lram>>) -> tensor<4x8xi8> {
  %e = tensor.empty() : tensor<1x6x1x8xi8>
  %stored = torq_hl.convert out(%e : tensor<1x6x1x8xi8>) in(%x : tensor<1x6x1x8xi8, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<1x6x1x8xi8>
  %crop = tensor.extract_slice %stored[0, 0, 0, 0] [1, 4, 1, 8] [1, 1, 1, 1] : tensor<1x6x1x8xi8> to tensor<4x8xi8>
  return %crop : tensor<4x8xi8>
}
