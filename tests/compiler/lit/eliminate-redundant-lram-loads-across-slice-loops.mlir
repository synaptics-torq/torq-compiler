// RUN: iree-opt %s --split-input-file --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-eliminate-redundant-lram-loads{mode=across-slice-loops}))" | FileCheck %s
// RUN: iree-opt %s --split-input-file --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-eliminate-redundant-lram-loads{mode=block-and-tag-slice-loops}))" | FileCheck %s --check-prefix=TAG

// Each function loads the same weight columns twice, as two unrolled slice loops (torq.slice_loop_id)
// do. The stores read the loaded buffers back to XRAM.

#lram = #torq_hl<enc mem_space = lram>

// The load of loop 1 reads the same data as the load of loop 0: its readers use the buffer of
// loop 0, and the function is marked.

// CHECK-LABEL: func.func @reuse
// CHECK-SAME:    torq.slice_loop_loads_reused
// CHECK:         %[[KEEP:.*]] = memref.alloc()
// CHECK:         torq_hl.load %{{.*}} to %[[KEEP]]
// CHECK-NOT:     torq.slice_loop_id
// CHECK:         torq_hl.store %[[KEEP]] {{.*}} to %arg1
// CHECK-NOT:     torq_hl.load
// CHECK:         torq_hl.store %[[KEEP]] {{.*}} to %arg2
func.func @reuse(%w: memref<8x32xbf16>, %o0: memref<8x16xbf16>, %o1: memref<8x16xbf16>) {
  %s0 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %a0 = memref.alloc() : memref<8x16xbf16, #lram>
  torq_hl.load %s0 : memref<8x16xbf16, strided<[32, 1]>> to %a0 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 0 : i64}
  torq_hl.store %a0 : memref<8x16xbf16, #lram> to %o0 : memref<8x16xbf16> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  %s1 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %a1 = memref.alloc() : memref<8x16xbf16, #lram>
  torq_hl.load %s1 : memref<8x16xbf16, strided<[32, 1]>> to %a1 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 1 : i64}
  torq_hl.store %a1 : memref<8x16xbf16, #lram> to %o1 : memref<8x16xbf16> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// Two loads of the same slice loop (one per slice before the unroll) are never merged.

// CHECK-LABEL: func.func @same_loop
// CHECK-NOT:     torq.slice_loop_loads_reused
// CHECK-COUNT-2: torq_hl.load
func.func @same_loop(%w: memref<8x32xbf16>, %o0: memref<8x16xbf16>, %o1: memref<8x16xbf16>) {
  %s0 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %a0 = memref.alloc() : memref<8x16xbf16, #lram>
  torq_hl.load %s0 : memref<8x16xbf16, strided<[32, 1]>> to %a0 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 0 : i64}
  torq_hl.store %a0 : memref<8x16xbf16, #lram> to %o0 : memref<8x16xbf16> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  %s1 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %a1 = memref.alloc() : memref<8x16xbf16, #lram>
  torq_hl.load %s1 : memref<8x16xbf16, strided<[32, 1]>> to %a1 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 0 : i64}
  torq_hl.store %a1 : memref<8x16xbf16, #lram> to %o1 : memref<8x16xbf16> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// The source is written between the two loops: loop 1 loads the new data.

// CHECK-LABEL: func.func @source_written
// CHECK-NOT:     torq.slice_loop_loads_reused
// CHECK-COUNT-2: torq_hl.load
func.func @source_written(%w: memref<8x32xbf16>, %o0: memref<8x16xbf16>, %o1: memref<8x16xbf16>) {
  %s0 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %a0 = memref.alloc() : memref<8x16xbf16, #lram>
  torq_hl.load %s0 : memref<8x16xbf16, strided<[32, 1]>> to %a0 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 0 : i64}
  torq_hl.store %a0 : memref<8x16xbf16, #lram> to %o0 : memref<8x16xbf16> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  %w1 = memref.subview %w[0, 16] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: 16>>
  torq_hl.store %a0 : memref<8x16xbf16, #lram> to %w1 : memref<8x16xbf16, strided<[32, 1], offset: 16>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
  %s1 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %a1 = memref.alloc() : memref<8x16xbf16, #lram>
  torq_hl.load %s1 : memref<8x16xbf16, strided<[32, 1]>> to %a1 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 1 : i64}
  torq_hl.store %a1 : memref<8x16xbf16, #lram> to %o1 : memref<8x16xbf16> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// The buffer of loop 1 is written after its load: pointing its readers to the buffer of loop 0
// would let that write clobber it.

// CHECK-LABEL: func.func @destination_written
// CHECK-NOT:     torq.slice_loop_loads_reused
// CHECK-COUNT-2: torq_hl.load
func.func @destination_written(%w: memref<8x32xbf16>, %o0: memref<8x16xbf16>, %o1: memref<8x16xbf16>, %x: memref<8x16xbf16, #torq_hl<enc mem_space = lram>>) {
  %s0 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %a0 = memref.alloc() : memref<8x16xbf16, #lram>
  torq_hl.load %s0 : memref<8x16xbf16, strided<[32, 1]>> to %a0 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 0 : i64}
  torq_hl.store %a0 : memref<8x16xbf16, #lram> to %o0 : memref<8x16xbf16> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  %s1 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %a1 = memref.alloc() : memref<8x16xbf16, #lram>
  torq_hl.load %s1 : memref<8x16xbf16, strided<[32, 1]>> to %a1 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 1 : i64}
  memref.copy %x, %a1 : memref<8x16xbf16, #lram> to memref<8x16xbf16, #lram>
  torq_hl.store %a1 : memref<8x16xbf16, #lram> to %o1 : memref<8x16xbf16> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// The load of loop 1 fills a view of a larger buffer: erasing it would leave that part of the
// buffer empty.

// CHECK-LABEL: func.func @destination_not_alloc
// CHECK-NOT:     torq.slice_loop_loads_reused
// CHECK-COUNT-2: torq_hl.load
func.func @destination_not_alloc(%w: memref<8x32xbf16>, %o0: memref<8x16xbf16>, %o1: memref<512xi8>) {
  %c0 = arith.constant 0 : index
  %s0 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %a0 = memref.alloc() : memref<8x16xbf16, #lram>
  torq_hl.load %s0 : memref<8x16xbf16, strided<[32, 1]>> to %a0 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 0 : i64}
  torq_hl.store %a0 : memref<8x16xbf16, #lram> to %o0 : memref<8x16xbf16> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  %s1 = memref.subview %w[0, 0] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1]>>
  %big = memref.alloc() : memref<512xi8, #lram>
  %a1 = memref.view %big[%c0][] : memref<512xi8, #lram> to memref<8x16xbf16, #lram>
  torq_hl.load %s1 : memref<8x16xbf16, strided<[32, 1]>> to %a1 : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>, torq.slice_loop_id = 1 : i64}
  torq_hl.store %big : memref<512xi8, #lram> to %o1 : memref<512xi8> {element_size_bytes = 512 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// Before the unroll, the loads of a slice loop body are tagged with the loop's id when their
// source depends on the induction variable.

// TAG-LABEL: func.func @tag
// TAG:         scf.forall
// TAG:           torq_hl.load {{.*}}torq.slice_loop_id = 0 : i64
// TAG:           torq_hl.load
// TAG-NOT:       torq.slice_loop_id
// TAG:         return
func.func @tag(%w: memref<8x32xbf16>, %b: memref<16xbf16>, %o: memref<8x32xbf16>, %ob: memref<2x16xbf16>) {
  scf.forall (%i) = (0) to (32) step (16) {
    %s = memref.subview %w[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    %a = memref.alloc() : memref<8x16xbf16, #lram>
    torq_hl.load %s : memref<8x16xbf16, strided<[32, 1], offset: ?>> to %a : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    %c = memref.alloc() : memref<16xbf16, #lram>
    torq_hl.load %b : memref<16xbf16> to %c : memref<16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
    %so = memref.subview %o[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    torq_hl.store %a : memref<8x16xbf16, #lram> to %so : memref<8x16xbf16, strided<[32, 1], offset: ?>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    scf.forall.in_parallel {
    }
  }
  return
}
