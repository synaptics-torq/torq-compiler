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

// -----

// The result of the reshape is inserted into an XRAM tensor: FoldConvert applies the reshape to
// the LRAM tensor, so that the store writes it into the destination instead of a copy doing so.

// CHECK-LABEL: func.func @collapse_inserted
// CHECK-SAME:      (%[[X:[^:]+]]: tensor<1x8x4x4xi8, #torq_hl<enc mem_space = lram>>
// CHECK:         %[[C:.+]] = tensor.collapse_shape %[[X]] {{\[\[}}0, 1], [2, 3]]
// CHECK-SAME:      into tensor<8x16xi8, #torq_hl<enc mem_space = lram>>
// CHECK:         %[[S:.+]] = torq_hl.convert {{.*}} in(%[[C]] :
// CHECK:         tensor.insert_slice %[[S]]
func.func @collapse_inserted(%x: tensor<1x8x4x4xi8, #torq_hl<enc mem_space = lram>>, %dest: tensor<8x20xi8>) -> tensor<8x20xi8> {
  %e0 = tensor.empty() : tensor<1x8x4x4xi8>
  %stored = torq_hl.convert out(%e0 : tensor<1x8x4x4xi8>) in(%x : tensor<1x8x4x4xi8, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<1x8x4x4xi8>
  %collapsed = tensor.collapse_shape %stored [[0, 1], [2, 3]] : tensor<1x8x4x4xi8> into tensor<8x16xi8>
  %inserted = tensor.insert_slice %collapsed into %dest[0, 0] [8, 16] [1, 1] : tensor<8x16xi8> into tensor<8x20xi8>
  return %inserted : tensor<8x20xi8>
}

// -----

// The result of the reshape is only read in XRAM, here by a CPU program: FoldConvert leaves the
// reshape in XRAM, since applying it to the LRAM tensor would move the same data and keep the
// tensor in LRAM longer.

// CHECK-LABEL: func.func @expand_read_in_xram
// CHECK-SAME:      (%[[X:[^:]+]]: tensor<16xf32, #torq_hl<enc mem_space = lram>>)
// CHECK:         %[[S:.+]] = torq_hl.convert {{.*}} in(%[[X]] :
// CHECK:         %[[E:.+]] = tensor.expand_shape %[[S]] {{\[\[}}0, 1, 2]]
// CHECK-SAME:      : tensor<16xf32> into tensor<16x1x1xf32>
// CHECK:         linalg.generic {{.*}} ins(%[[E]] :
#map = affine_map<(d0, d1, d2) -> (d0, d1, d2)>
func.func @expand_read_in_xram(%x: tensor<16xf32, #torq_hl<enc mem_space = lram>>) -> tensor<16x1x1xf32> {
  %e0 = tensor.empty() : tensor<16xf32>
  %stored = torq_hl.convert out(%e0 : tensor<16xf32>) in(%x : tensor<16xf32, #torq_hl<enc mem_space = lram>>) {encoding = #torq_hl<enc mem_space = xram>} -> tensor<16xf32>
  %expanded = tensor.expand_shape %stored [[0, 1, 2]] output_shape [16, 1, 1] : tensor<16xf32> into tensor<16x1x1xf32>
  %e1 = tensor.empty() : tensor<16x1x1xf32>
  %r = linalg.generic {indexing_maps = [#map, #map], iterator_types = ["parallel", "parallel", "parallel"]} ins(%expanded : tensor<16x1x1xf32>) outs(%e1 : tensor<16x1x1xf32>) {
  ^bb0(%in: f32, %out: f32):
    %y = math.rsqrt %in : f32
    linalg.yield %y : f32
  } -> tensor<16x1x1xf32>
  return %r : tensor<16x1x1xf32>
}
