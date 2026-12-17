// RUN: iree-opt %s --split-input-file --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-eliminate-redundant-lram-loads{mode=across-slice-loops}))" | FileCheck %s
// RUN: iree-opt %s --split-input-file --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-eliminate-redundant-lram-loads{mode=block-and-tag-slice-loops}))" | FileCheck %s --check-prefix=TAG
// RUN: iree-opt %s --split-input-file --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-eliminate-redundant-lram-loads{mode=block-and-tag-slice-loops prefetch-room=true}))" | FileCheck %s --check-prefix=ROOM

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

// -----

#lram = #torq_hl<enc mem_space = lram>

// The second slice loop loads, on each slice, what the first one loaded: the AcrossSliceLoops run
// will keep these loads (2 x 200000 bytes) from the first loop on. Before the unroll, the LRAM-size
// guard counts them as in use, and keeps room for the largest buffer (the bias, 100000 bytes) to
// be loaded ahead: the bias loaded before and after the loops is not kept across them.

// TAG-LABEL: func.func @no_reuse_across_repeating_slice_loops
// TAG:         torq_hl.load %arg0
// TAG:         scf.forall
// TAG:         scf.forall
// TAG:         torq_hl.load %arg0
func.func @no_reuse_across_repeating_slice_loops(%b: memref<50000xbf16>, %w: memref<200000xbf16>, %o: memref<200000xbf16>, %ob: memref<100000xbf16>) {
  %c0 = memref.alloc() : memref<50000xbf16, #lram>
  torq_hl.load %b : memref<50000xbf16> to %c0 : memref<50000xbf16, #lram> {element_size_bytes = 100000 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %sb0 = memref.subview %ob[0] [50000] [1] : memref<100000xbf16> to memref<50000xbf16, strided<[1]>>
  torq_hl.store %c0 : memref<50000xbf16, #lram> to %sb0 : memref<50000xbf16, strided<[1]>> {element_size_bytes = 100000 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  scf.forall (%i) = (0) to (200000) step (100000) {
    %s = memref.subview %w[%i] [100000] [1] : memref<200000xbf16> to memref<100000xbf16, strided<[1], offset: ?>>
    %a = memref.alloc() : memref<100000xbf16, #lram>
    torq_hl.load %s : memref<100000xbf16, strided<[1], offset: ?>> to %a : memref<100000xbf16, #lram> {element_size_bytes = 200000 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
    %so = memref.subview %o[%i] [100000] [1] : memref<200000xbf16> to memref<100000xbf16, strided<[1], offset: ?>>
    torq_hl.store %a : memref<100000xbf16, #lram> to %so : memref<100000xbf16, strided<[1], offset: ?>> {element_size_bytes = 200000 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
    scf.forall.in_parallel {
    }
  }
  scf.forall (%i) = (0) to (200000) step (100000) {
    %s = memref.subview %w[%i] [100000] [1] : memref<200000xbf16> to memref<100000xbf16, strided<[1], offset: ?>>
    %a = memref.alloc() : memref<100000xbf16, #lram>
    torq_hl.load %s : memref<100000xbf16, strided<[1], offset: ?>> to %a : memref<100000xbf16, #lram> {element_size_bytes = 200000 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
    %so = memref.subview %o[%i] [100000] [1] : memref<200000xbf16> to memref<100000xbf16, strided<[1], offset: ?>>
    torq_hl.store %a : memref<100000xbf16, #lram> to %so : memref<100000xbf16, strided<[1], offset: ?>> {element_size_bytes = 200000 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
    scf.forall.in_parallel {
    }
  }
  %c1 = memref.alloc() : memref<50000xbf16, #lram>
  torq_hl.load %b : memref<50000xbf16> to %c1 : memref<50000xbf16, #lram> {element_size_bytes = 100000 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %sb1 = memref.subview %ob[50000] [50000] [1] : memref<100000xbf16> to memref<50000xbf16, strided<[1], offset: 50000>>
  torq_hl.store %c1 : memref<50000xbf16, #lram> to %sb1 : memref<50000xbf16, strided<[1], offset: 50000>> {element_size_bytes = 100000 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// The same with small buffers: the bias fits next to the loads the AcrossSliceLoops run will
// keep, and is kept across the loops.

// TAG-LABEL: func.func @reuse_across_repeating_slice_loops
// TAG:         torq_hl.load %arg0
// TAG-NOT:     torq_hl.load %arg0
// TAG:         return
func.func @reuse_across_repeating_slice_loops(%b: memref<16xbf16>, %w: memref<8x32xbf16>, %o: memref<8x32xbf16>, %ob: memref<2x16xbf16>) {
  %c0 = memref.alloc() : memref<16xbf16, #lram>
  torq_hl.load %b : memref<16xbf16> to %c0 : memref<16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %sb0 = memref.subview %ob[0, 0] [1, 16] [1, 1] : memref<2x16xbf16> to memref<16xbf16, strided<[1]>>
  torq_hl.store %c0 : memref<16xbf16, #lram> to %sb0 : memref<16xbf16, strided<[1]>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  scf.forall (%i) = (0) to (32) step (16) {
    %s = memref.subview %w[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    %a = memref.alloc() : memref<8x16xbf16, #lram>
    torq_hl.load %s : memref<8x16xbf16, strided<[32, 1], offset: ?>> to %a : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    %so = memref.subview %o[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    torq_hl.store %a : memref<8x16xbf16, #lram> to %so : memref<8x16xbf16, strided<[32, 1], offset: ?>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    scf.forall.in_parallel {
    }
  }
  scf.forall (%i) = (0) to (32) step (16) {
    %s = memref.subview %w[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    %a = memref.alloc() : memref<8x16xbf16, #lram>
    torq_hl.load %s : memref<8x16xbf16, strided<[32, 1], offset: ?>> to %a : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    %so = memref.subview %o[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    torq_hl.store %a : memref<8x16xbf16, #lram> to %so : memref<8x16xbf16, strided<[32, 1], offset: ?>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    scf.forall.in_parallel {
    }
  }
  %c1 = memref.alloc() : memref<16xbf16, #lram>
  torq_hl.load %b : memref<16xbf16> to %c1 : memref<16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %sb1 = memref.subview %ob[1, 0] [1, 16] [1, 1] : memref<2x16xbf16> to memref<16xbf16, strided<[1], offset: 16>>
  torq_hl.store %c1 : memref<16xbf16, #lram> to %sb1 : memref<16xbf16, strided<[1], offset: 16>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// The slice loops load different columns: none of their loads can be kept, and the bias is kept
// across them.

// TAG-LABEL: func.func @reuse_across_other_slice_loops
// TAG:         torq_hl.load %arg0
// TAG-NOT:     torq_hl.load %arg0
// TAG:         return
func.func @reuse_across_other_slice_loops(%b: memref<16xbf16>, %w: memref<8x64xbf16>, %o: memref<8x32xbf16>, %ob: memref<2x16xbf16>) {
  %c0 = memref.alloc() : memref<16xbf16, #lram>
  torq_hl.load %b : memref<16xbf16> to %c0 : memref<16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %sb0 = memref.subview %ob[0, 0] [1, 16] [1, 1] : memref<2x16xbf16> to memref<16xbf16, strided<[1]>>
  torq_hl.store %c0 : memref<16xbf16, #lram> to %sb0 : memref<16xbf16, strided<[1]>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  scf.forall (%i) = (0) to (32) step (16) {
    %s = memref.subview %w[0, %i] [8, 16] [1, 1] : memref<8x64xbf16> to memref<8x16xbf16, strided<[64, 1], offset: ?>>
    %a = memref.alloc() : memref<8x16xbf16, #lram>
    torq_hl.load %s : memref<8x16xbf16, strided<[64, 1], offset: ?>> to %a : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 128>, shape = array<i64: 8>}
    %so = memref.subview %o[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    torq_hl.store %a : memref<8x16xbf16, #lram> to %so : memref<8x16xbf16, strided<[32, 1], offset: ?>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    scf.forall.in_parallel {
    }
  }
  %w1 = memref.subview %w[0, 32] [8, 32] [1, 1] : memref<8x64xbf16> to memref<8x32xbf16, strided<[64, 1], offset: 32>>
  scf.forall (%i) = (0) to (32) step (16) {
    %s = memref.subview %w1[0, %i] [8, 16] [1, 1] : memref<8x32xbf16, strided<[64, 1], offset: 32>> to memref<8x16xbf16, strided<[64, 1], offset: ?>>
    %a = memref.alloc() : memref<8x16xbf16, #lram>
    torq_hl.load %s : memref<8x16xbf16, strided<[64, 1], offset: ?>> to %a : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 128>, shape = array<i64: 8>}
    %so = memref.subview %o[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    torq_hl.store %a : memref<8x16xbf16, #lram> to %so : memref<8x16xbf16, strided<[32, 1], offset: ?>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    scf.forall.in_parallel {
    }
  }
  %c1 = memref.alloc() : memref<16xbf16, #lram>
  torq_hl.load %b : memref<16xbf16> to %c1 : memref<16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %sb1 = memref.subview %ob[1, 0] [1, 16] [1, 1] : memref<2x16xbf16> to memref<16xbf16, strided<[1], offset: 16>>
  torq_hl.store %c1 : memref<16xbf16, #lram> to %sb1 : memref<16xbf16, strided<[1], offset: 16>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// The slice loops repeat their loads, but these save less than 10% of the DMA-in bytes: the
// AcrossSliceLoops run will keep none of them, so no LRAM is reserved for them, and the large
// bias (300000 bytes) is kept across the loops. It then leaves less LRAM free than its own size,
// so the function is marked for a comparison with prefetch-room, which loads the bias again.

// TAG-LABEL: func.func @reuse_when_slice_loop_reserves_save_little
// TAG-SAME:    attributes {torq.prefetch_room_differs}
// TAG:         torq_hl.load %arg0
// TAG-NOT:     torq_hl.load %arg0
// TAG:         return

// ROOM-LABEL: func.func @reuse_when_slice_loop_reserves_save_little
// ROOM-NOT:     torq.prefetch_room_differs
// ROOM:         torq_hl.load %arg0
// ROOM:         torq_hl.load %arg0
func.func @reuse_when_slice_loop_reserves_save_little(%b: memref<150000xbf16>, %w: memref<8x32xbf16>, %o: memref<8x32xbf16>, %ob: memref<2x150000xbf16>) {
  %c0 = memref.alloc() : memref<150000xbf16, #lram>
  torq_hl.load %b : memref<150000xbf16> to %c0 : memref<150000xbf16, #lram> {element_size_bytes = 300000 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %sb0 = memref.subview %ob[0, 0] [1, 150000] [1, 1] : memref<2x150000xbf16> to memref<150000xbf16, strided<[1]>>
  torq_hl.store %c0 : memref<150000xbf16, #lram> to %sb0 : memref<150000xbf16, strided<[1]>> {element_size_bytes = 300000 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  scf.forall (%i) = (0) to (32) step (16) {
    %s = memref.subview %w[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    %a = memref.alloc() : memref<8x16xbf16, #lram>
    torq_hl.load %s : memref<8x16xbf16, strided<[32, 1], offset: ?>> to %a : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    %so = memref.subview %o[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    torq_hl.store %a : memref<8x16xbf16, #lram> to %so : memref<8x16xbf16, strided<[32, 1], offset: ?>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    scf.forall.in_parallel {
    }
  }
  scf.forall (%i) = (0) to (32) step (16) {
    %s = memref.subview %w[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    %a = memref.alloc() : memref<8x16xbf16, #lram>
    torq_hl.load %s : memref<8x16xbf16, strided<[32, 1], offset: ?>> to %a : memref<8x16xbf16, #lram> {element_size_bytes = 32 : i64, input_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    %so = memref.subview %o[0, %i] [8, 16] [1, 1] : memref<8x32xbf16> to memref<8x16xbf16, strided<[32, 1], offset: ?>>
    torq_hl.store %a : memref<8x16xbf16, #lram> to %so : memref<8x16xbf16, strided<[32, 1], offset: ?>> {element_size_bytes = 32 : i64, output_strides_bytes = array<i64: 64>, shape = array<i64: 8>}
    scf.forall.in_parallel {
    }
  }
  %c1 = memref.alloc() : memref<150000xbf16, #lram>
  torq_hl.load %b : memref<150000xbf16> to %c1 : memref<150000xbf16, #lram> {element_size_bytes = 300000 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %sb1 = memref.subview %ob[1, 0] [1, 150000] [1, 1] : memref<2x150000xbf16> to memref<150000xbf16, strided<[1], offset: 150000>>
  torq_hl.store %c1 : memref<150000xbf16, #lram> to %sb1 : memref<150000xbf16, strided<[1], offset: 150000>> {element_size_bytes = 300000 : i64, output_strides_bytes = array<i64>, shape = array<i64>}
  return
}
