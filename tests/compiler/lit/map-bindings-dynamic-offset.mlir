// RUN: iree-opt %s --torq-hw=SL2610 --pass-pipeline='builtin.module(func.func(torq-map-bindings))' --split-input-file | FileCheck %s

// Binding 1 is writable. The region at the runtime offset is only read, and the result is stored
// into the second half of the same binding. The region gets a copy in and no copy back: a copy
// back would overwrite the stored result with the region's old contents.
// CHECK-LABEL: func.func @region_only_read
//       CHECK:   %[[BINDING:.+]] = "torq_hl.map_binding"() <{{.*}}binding_index = 1 : index
//       CHECK:   %[[STAGING:.+]] = memref.alloc() : memref<512xbf16>{{$}}
//       CHECK:   torq_hl.dynamic_host_copy from %[[BINDING]] to %[[STAGING]] {{.*}}pre_dispatch_read
//   CHECK-NOT:   post_dispatch_write
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#lram = #torq_hl<enc mem_space = lram>
func.func @region_only_read() {
  %c0 = arith.constant 0 : index
  %0 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(4096) offset(%c0) flags("ReadOnly|Indirect") : memref<i32>
  %1 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(4096) offset(%c0) flags(Indirect) : memref<1024xbf16>
  %2 = memref.load %0[] : memref<i32>
  %3 = arith.index_cast %2 : i32 to index
  %read = memref.subview %1[%3] [512] [1] : memref<1024xbf16> to memref<512xbf16, strided<[1], offset: ?>>
  %written = memref.subview %1[512] [512] [1] : memref<1024xbf16> to memref<512xbf16, strided<[1], offset: 512>>
  %alloc = memref.alloc() : memref<512xbf16, #lram>
  torq_hl.load %read : memref<512xbf16, strided<[1], offset: ?>> to %alloc : memref<512xbf16, #lram> {element_size_bytes = 1024 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  torq_hl.store %alloc : memref<512xbf16, #lram> to %written : memref<512xbf16, strided<[1], offset: 512>> {element_size_bytes = 1024 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

// Binding 1 is mapped at a runtime byte offset with no util.assume.int range, so it is not bound
// in place, and %region is a region of it at a runtime offset: each gets a staging buffer. The
// region is written: it is copied back into the staging buffer of binding 1 before that buffer
// is copied back to the binding.
// CHECK-LABEL: func.func @nested_region_written
//       CHECK:   %[[BINDING:.+]] = "torq_hl.map_binding"() <{{.*}}binding_index = 1 : index
//       CHECK:   %[[OUTER:.+]] = memref.alloc() : memref<1024xbf16>{{$}}
//       CHECK:   torq_hl.dynamic_host_copy from %[[BINDING]] to %[[OUTER]] {{.*}}pre_dispatch_read
//       CHECK:   %[[INNER:.+]] = memref.alloc() : memref<512xbf16>{{$}}
//       CHECK:   torq_hl.dynamic_host_copy from %[[OUTER]] to %[[INNER]] {{.*}}pre_dispatch_read
//       CHECK:   torq_hl.store
//       CHECK:   torq_hl.dynamic_host_copy from %[[INNER]] to %[[OUTER]] {{.*}}post_dispatch_write
//  CHECK-NEXT:   torq_hl.dynamic_host_copy from %[[OUTER]] to %[[BINDING]] {{.*}}post_dispatch_write
//  CHECK-NEXT:   return
#layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#lram = #torq_hl<enc mem_space = lram>
func.func @nested_region_written() {
  %c0 = arith.constant 0 : index
  %cst = hal.interface.constant.load layout(#layout) ordinal(0) : i32
  %byte = arith.index_castui %cst : i32 to index
  %0 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(4096) offset(%c0) flags("ReadOnly|Indirect") : memref<i32>
  %1 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(4096) offset(%byte) flags(Indirect) : memref<1024xbf16>
  %2 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(4096) offset(%c0) flags(Indirect) : memref<512xbf16>
  %3 = memref.load %0[] : memref<i32>
  %4 = arith.index_cast %3 : i32 to index
  %region = memref.subview %1[%4] [512] [1] : memref<1024xbf16> to memref<512xbf16, strided<[1], offset: ?>>
  %alloc = memref.alloc() : memref<512xbf16, #lram>
  torq_hl.load %2 : memref<512xbf16> to %alloc : memref<512xbf16, #lram> {element_size_bytes = 1024 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  torq_hl.store %alloc : memref<512xbf16, #lram> to %region : memref<512xbf16, strided<[1], offset: ?>> {element_size_bytes = 1024 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

// The same nested region, only read: both staging buffers get a copy in, and neither is copied
// back.
// CHECK-LABEL: func.func @nested_region_only_read
//       CHECK:   torq_hl.dynamic_host_copy {{.*}}pre_dispatch_read
//       CHECK:   torq_hl.dynamic_host_copy {{.*}}pre_dispatch_read
//   CHECK-NOT:   post_dispatch_write
#layout = #hal.pipeline.layout<constants = 1, bindings = [#hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">, #hal.pipeline.binding<storage_buffer, Indirect>, #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>
#lram = #torq_hl<enc mem_space = lram>
func.func @nested_region_only_read() {
  %c0 = arith.constant 0 : index
  %cst = hal.interface.constant.load layout(#layout) ordinal(0) : i32
  %byte = arith.index_castui %cst : i32 to index
  %0 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(4096) offset(%c0) flags("ReadOnly|Indirect") : memref<i32>
  %1 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(4096) offset(%byte) flags(Indirect) : memref<1024xbf16>
  %2 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(4096) offset(%c0) flags(Indirect) : memref<512xbf16>
  %3 = memref.load %0[] : memref<i32>
  %4 = arith.index_cast %3 : i32 to index
  %region = memref.subview %1[%4] [512] [1] : memref<1024xbf16> to memref<512xbf16, strided<[1], offset: ?>>
  %alloc = memref.alloc() : memref<512xbf16, #lram>
  torq_hl.load %region : memref<512xbf16, strided<[1], offset: ?>> to %alloc : memref<512xbf16, #lram> {element_size_bytes = 1024 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  torq_hl.store %alloc : memref<512xbf16, #lram> to %2 : memref<512xbf16> {element_size_bytes = 1024 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}
