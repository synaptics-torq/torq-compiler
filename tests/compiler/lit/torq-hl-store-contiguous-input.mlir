// RUN: iree-opt %s --split-input-file --verify-diagnostics | FileCheck %s

#lram = #torq_hl<enc mem_space = lram>

// A torq_hl.store reads its input as one run of bytes from its start address, so a view whose
// elements are contiguous is a valid input: here the first and the last 64 rows of an LRAM buffer,
// as in the crop of a dispatch output.

// CHECK-LABEL: func.func @store_contiguous_views
// CHECK-COUNT-2: torq_hl.store
func.func @store_contiguous_views(%src: memref<66x48xi8, #lram>, %dst: memref<64x48xi8>) {
  %first = memref.subview %src[0, 0] [64, 48] [1, 1] : memref<66x48xi8, #lram> to memref<64x48xi8, strided<[48, 1]>, #lram>
  torq_hl.store %first : memref<64x48xi8, strided<[48, 1]>, #lram> to %dst : memref<64x48xi8> {element_size_bytes = 3072 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  %last = memref.subview %src[2, 0] [64, 48] [1, 1] : memref<66x48xi8, #lram> to memref<64x48xi8, strided<[48, 1], offset: 96>, #lram>
  torq_hl.store %last : memref<64x48xi8, strided<[48, 1], offset: 96>, #lram> to %dst : memref<64x48xi8> {element_size_bytes = 3072 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// A view that skips elements is not: the store would also read the elements in between.

func.func @store_gapped_view(%src: memref<66x48xi8, #lram>, %dst: memref<66x32xi8>) {
  %cols = memref.subview %src[0, 0] [66, 32] [1, 1] : memref<66x48xi8, #lram> to memref<66x32xi8, strided<[48, 1]>, #lram>
  // expected-error @+1 {{input must be a contiguous memref}}
  torq_hl.store %cols : memref<66x32xi8, strided<[48, 1]>, #lram> to %dst : memref<66x32xi8> {element_size_bytes = 2112 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}
