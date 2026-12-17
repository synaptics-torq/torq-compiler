// RUN: iree-opt %s --torq-hw=SL2610 --torq-list-cap-percent=2 --pass-pipeline="builtin.module(func.func(torq-prefetch-inputs))" | FileCheck %s
// RUN: iree-opt %s --torq-hw=SL2610 --torq-list-cap-percent=1 --pass-pipeline="builtin.module(func.func(torq-prefetch-inputs))" | FileCheck %s

// Two tiles of an op sliced over the two slices of SL2610: each tile loads and starts its two
// slice programs, then waits for both and stores their results. A load takes 1000 cycles and a
// program 800, so the stream waits for slice 1 before the next tile can load. With staggered
// slice waits, the wait of slice 1 moves after the load and the start of the next tile's slice 0
// program, whose load then overlaps the compute of slice 1; the allocator places that order and
// it is faster than the input order, so it is kept. (With an LRAM cap of 2%, the list schedules
// are not faster. A cap of 1% gives caps of 0 bytes, 85% and 70% of it rounded down, which are
// skipped.)

#lram = #torq_hl<enc mem_space = lram>

// CHECK-LABEL: func.func @stagger
// CHECK:         torq_hl.start_program %[[T0S0:[a-z0-9_]+]]
// CHECK:         torq_hl.start_program %[[T0S1:[a-z0-9_]+]]
// CHECK-NEXT:    torq_hl.wait_program %[[T0S0]]
// CHECK-NEXT:    torq_hl.store
// CHECK:         torq_hl.load
// CHECK:         torq_hl.start_program %[[T1S0:[a-z0-9_]+]]
// CHECK-NEXT:    torq_hl.wait_program %[[T0S1]]
// CHECK-NEXT:    torq_hl.store
// CHECK:         torq_hl.load
// CHECK:         torq_hl.start_program %[[T1S1:[a-z0-9_]+]]
// CHECK-NEXT:    torq_hl.wait_program %[[T1S0]]
func.func @stagger() {
  %x0 = memref.alloc() : memref<4096xi8>
  %x1 = memref.alloc() : memref<4096xi8>
  %x2 = memref.alloc() : memref<4096xi8>
  %x3 = memref.alloc() : memref<4096xi8>
  %y0 = memref.alloc() : memref<256xi8>
  %y1 = memref.alloc() : memref<256xi8>
  %y2 = memref.alloc() : memref<256xi8>
  %y3 = memref.alloc() : memref<256xi8>
  %i0 = memref.alloc() : memref<4096xi8, #lram>
  %o0 = memref.alloc() : memref<256xi8, #lram>
  torq_hl.load %x0 : memref<4096xi8> to %i0 : memref<4096xi8, #lram> {element_size_bytes = 4096 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 1000 : i64}
  %p0 = torq_hl.program "p" : !torq_hl.program<slice> {
  ^bb0(%a: memref<256xi8, #lram>, %b: memref<4096xi8, #lram>):
    torq_hw.slice_profiling
     memory : 4352 bytes
     memory_info : ""
     max_cycle : 800
     ndl_cycles : dedr(800) dewr(800) debr(1) deqw(1) cedw(800) cedr(800) ceww(800) cewr(800) cepr(800) acbw(1) acbr(1) acpr(1)
    torq_hl.return
  }
  %inv0, %code0 = torq_hl.create_invocation "p" program(%p0 : !torq_hl.program<slice>) on 0 : !torq_hl.invocation<slice>, memref<64xi8>
  %c0 = memref.alloc() : memref<64xi8, #lram>
  torq_hl.load %code0 : memref<64xi8> to %c0 : memref<64xi8, #lram> {element_size_bytes = 64 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 10 : i64}
  torq_hl.start_program %inv0 : !torq_hl.invocation<slice> args(%o0, %i0 : memref<256xi8, #lram>, memref<4096xi8, #lram>) code(%c0 : memref<64xi8, #lram>) {arg_accesses = [2 : i32, 1 : i32]}
  %i1 = memref.alloc() : memref<4096xi8, #lram>
  %o1 = memref.alloc() : memref<256xi8, #lram>
  torq_hl.load %x1 : memref<4096xi8> to %i1 : memref<4096xi8, #lram> {element_size_bytes = 4096 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 1000 : i64}
  %p1 = torq_hl.program "p" : !torq_hl.program<slice> {
  ^bb0(%a: memref<256xi8, #lram>, %b: memref<4096xi8, #lram>):
    torq_hw.slice_profiling
     memory : 4352 bytes
     memory_info : ""
     max_cycle : 800
     ndl_cycles : dedr(800) dewr(800) debr(1) deqw(1) cedw(800) cedr(800) ceww(800) cewr(800) cepr(800) acbw(1) acbr(1) acpr(1)
    torq_hl.return
  }
  %inv1, %code1 = torq_hl.create_invocation "p" program(%p1 : !torq_hl.program<slice>) on 1 : !torq_hl.invocation<slice>, memref<64xi8>
  %c1 = memref.alloc() : memref<64xi8, #lram>
  torq_hl.load %code1 : memref<64xi8> to %c1 : memref<64xi8, #lram> {element_size_bytes = 64 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 10 : i64}
  torq_hl.start_program %inv1 : !torq_hl.invocation<slice> args(%o1, %i1 : memref<256xi8, #lram>, memref<4096xi8, #lram>) code(%c1 : memref<64xi8, #lram>) {arg_accesses = [2 : i32, 1 : i32]}
  torq_hl.wait_program %inv0 : !torq_hl.invocation<slice>
  torq_hl.store %o0 : memref<256xi8, #lram> to %y0 : memref<256xi8> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 100 : i64}
  torq_hl.wait_program %inv1 : !torq_hl.invocation<slice>
  torq_hl.store %o1 : memref<256xi8, #lram> to %y1 : memref<256xi8> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 100 : i64}
  %i2 = memref.alloc() : memref<4096xi8, #lram>
  %o2 = memref.alloc() : memref<256xi8, #lram>
  torq_hl.load %x2 : memref<4096xi8> to %i2 : memref<4096xi8, #lram> {element_size_bytes = 4096 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 1000 : i64}
  %p2 = torq_hl.program "p" : !torq_hl.program<slice> {
  ^bb0(%a: memref<256xi8, #lram>, %b: memref<4096xi8, #lram>):
    torq_hw.slice_profiling
     memory : 4352 bytes
     memory_info : ""
     max_cycle : 800
     ndl_cycles : dedr(800) dewr(800) debr(1) deqw(1) cedw(800) cedr(800) ceww(800) cewr(800) cepr(800) acbw(1) acbr(1) acpr(1)
    torq_hl.return
  }
  %inv2, %code2 = torq_hl.create_invocation "p" program(%p2 : !torq_hl.program<slice>) on 0 : !torq_hl.invocation<slice>, memref<64xi8>
  %c2 = memref.alloc() : memref<64xi8, #lram>
  torq_hl.load %code2 : memref<64xi8> to %c2 : memref<64xi8, #lram> {element_size_bytes = 64 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 10 : i64}
  torq_hl.start_program %inv2 : !torq_hl.invocation<slice> args(%o2, %i2 : memref<256xi8, #lram>, memref<4096xi8, #lram>) code(%c2 : memref<64xi8, #lram>) {arg_accesses = [2 : i32, 1 : i32]}
  %i3 = memref.alloc() : memref<4096xi8, #lram>
  %o3 = memref.alloc() : memref<256xi8, #lram>
  torq_hl.load %x3 : memref<4096xi8> to %i3 : memref<4096xi8, #lram> {element_size_bytes = 4096 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 1000 : i64}
  %p3 = torq_hl.program "p" : !torq_hl.program<slice> {
  ^bb0(%a: memref<256xi8, #lram>, %b: memref<4096xi8, #lram>):
    torq_hw.slice_profiling
     memory : 4352 bytes
     memory_info : ""
     max_cycle : 800
     ndl_cycles : dedr(800) dewr(800) debr(1) deqw(1) cedw(800) cedr(800) ceww(800) cewr(800) cepr(800) acbw(1) acbr(1) acpr(1)
    torq_hl.return
  }
  %inv3, %code3 = torq_hl.create_invocation "p" program(%p3 : !torq_hl.program<slice>) on 1 : !torq_hl.invocation<slice>, memref<64xi8>
  %c3 = memref.alloc() : memref<64xi8, #lram>
  torq_hl.load %code3 : memref<64xi8> to %c3 : memref<64xi8, #lram> {element_size_bytes = 64 : i64, input_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 10 : i64}
  torq_hl.start_program %inv3 : !torq_hl.invocation<slice> args(%o3, %i3 : memref<256xi8, #lram>, memref<4096xi8, #lram>) code(%c3 : memref<64xi8, #lram>) {arg_accesses = [2 : i32, 1 : i32]}
  torq_hl.wait_program %inv2 : !torq_hl.invocation<slice>
  torq_hl.store %o2 : memref<256xi8, #lram> to %y2 : memref<256xi8> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 100 : i64}
  torq_hl.wait_program %inv3 : !torq_hl.invocation<slice>
  torq_hl.store %o3 : memref<256xi8, #lram> to %y3 : memref<256xi8> {element_size_bytes = 256 : i64, output_strides_bytes = array<i64>, shape = array<i64>, "torq-async-duration-cycles" = 100 : i64}
  return
}
