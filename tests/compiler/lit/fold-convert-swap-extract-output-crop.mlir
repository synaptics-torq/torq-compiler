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

// -----

// A crop that leaves out most of a big LRAM tensor, 69000 of its 70000 bytes. The swap of a slice
// is turned down when it keeps that much of LRAM live, but not for an output crop: the crop takes
// the place of the convert, before the store of the other output, so the tensor is freed at the
// same point as without the swap.

// CHECK-LABEL: func.func @output_crop_big_parent
// CHECK-SAME:      (%[[X:[^:]+]]: tensor<1x70000xi8, #torq_hl<enc mem_space = lram>>,
// CHECK-SAME:      %[[Y:[^:]+]]: tensor<1x16xi8, #torq_hl<enc mem_space = lram>>,
// CHECK-SAME:      %[[OUT:[^:]+]]: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1000xi8>>,
// CHECK:         %[[SLICE:.+]] = tensor.extract_slice %[[X]][0, 0] [1, 1000] [1, 1]
// CHECK:         %[[CROP:.+]] = tensor.collapse_shape %[[SLICE]] {{\[\[}}0, 1]]
// CHECK:         %[[STORED:.+]] = torq_hl.convert out(%{{.+}} : tensor<1000xi8>) in(%[[CROP]] :
// CHECK:         torq_hl.convert out(%{{.+}} : tensor<1x16xi8>) in(%[[Y]] :
// CHECK:         iree_tensor_ext.dispatch.tensor.store %[[STORED]], %[[OUT]]
func.func @output_crop_big_parent(%x: tensor<1x70000xi8, #torq_hl<enc mem_space = lram>>, %y: tensor<1x16xi8, #torq_hl<enc mem_space = lram>>, %out: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1000xi8>>, %out2: !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x16xi8>>) {
  %e = tensor.empty() : tensor<1x70000xi8>
  %stored = torq_hl.convert out(%e : tensor<1x70000xi8>) in(%x : tensor<1x70000xi8, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<1x70000xi8>
  %e2 = tensor.empty() : tensor<1x16xi8>
  %stored2 = torq_hl.convert out(%e2 : tensor<1x16xi8>) in(%y : tensor<1x16xi8, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<1x16xi8>
  %crop = tensor.extract_slice %stored[0, 0] [1, 1000] [1, 1] : tensor<1x70000xi8> to tensor<1000xi8>
  iree_tensor_ext.dispatch.tensor.store %crop, %out, offsets = [0], sizes = [1000], strides = [1] : tensor<1000xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1000xi8>>
  iree_tensor_ext.dispatch.tensor.store %stored2, %out2, offsets = [0, 0], sizes = [1, 16], strides = [1, 1] : tensor<1x16xi8> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x16xi8>>
  return
}
