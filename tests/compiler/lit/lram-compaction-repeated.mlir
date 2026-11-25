// RUN: iree-opt %s --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-assign-lram-addresses{replan=true}))" | FileCheck %s --check-prefix=STORE
// RUN: iree-opt %s --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-assign-lram-addresses{replan=true}))" | FileCheck %s --check-prefix=LOAD

// Compaction scales with the number of repeated blocks (e.g. decoder layers): each of the 18
// fragmented blocks below needs its own store/load pair. See lram-compaction.mlir.

#lram = #torq_hl<enc mem_space = lram>

// STORE-COUNT-18: torq_hl.store
// STORE-NOT:      torq_hl.store
// LOAD-COUNT-18:  torq_hl.load
// LOAD-NOT:       torq_hl.load
func.func @repeated(%first: !torq_hl.invocation<slice>, %second: !torq_hl.invocation<slice>) {
  %f0 = memref.alloc() : memref<131072xi8, #lram>
  %a0 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f0 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a0 : memref<245760xi8, #lram>)
  %b0 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b0 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b0 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a0 : memref<245760xi8, #lram>
  %f1 = memref.alloc() : memref<131072xi8, #lram>
  %a1 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f1 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a1 : memref<245760xi8, #lram>)
  %b1 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b1 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b1 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a1 : memref<245760xi8, #lram>
  %f2 = memref.alloc() : memref<131072xi8, #lram>
  %a2 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f2 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a2 : memref<245760xi8, #lram>)
  %b2 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b2 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b2 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a2 : memref<245760xi8, #lram>
  %f3 = memref.alloc() : memref<131072xi8, #lram>
  %a3 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f3 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a3 : memref<245760xi8, #lram>)
  %b3 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b3 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b3 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a3 : memref<245760xi8, #lram>
  %f4 = memref.alloc() : memref<131072xi8, #lram>
  %a4 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f4 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a4 : memref<245760xi8, #lram>)
  %b4 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b4 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b4 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a4 : memref<245760xi8, #lram>
  %f5 = memref.alloc() : memref<131072xi8, #lram>
  %a5 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f5 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a5 : memref<245760xi8, #lram>)
  %b5 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b5 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b5 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a5 : memref<245760xi8, #lram>
  %f6 = memref.alloc() : memref<131072xi8, #lram>
  %a6 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f6 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a6 : memref<245760xi8, #lram>)
  %b6 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b6 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b6 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a6 : memref<245760xi8, #lram>
  %f7 = memref.alloc() : memref<131072xi8, #lram>
  %a7 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f7 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a7 : memref<245760xi8, #lram>)
  %b7 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b7 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b7 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a7 : memref<245760xi8, #lram>
  %f8 = memref.alloc() : memref<131072xi8, #lram>
  %a8 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f8 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a8 : memref<245760xi8, #lram>)
  %b8 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b8 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b8 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a8 : memref<245760xi8, #lram>
  %f9 = memref.alloc() : memref<131072xi8, #lram>
  %a9 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f9 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a9 : memref<245760xi8, #lram>)
  %b9 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b9 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b9 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a9 : memref<245760xi8, #lram>
  %f10 = memref.alloc() : memref<131072xi8, #lram>
  %a10 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f10 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a10 : memref<245760xi8, #lram>)
  %b10 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b10 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b10 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a10 : memref<245760xi8, #lram>
  %f11 = memref.alloc() : memref<131072xi8, #lram>
  %a11 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f11 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a11 : memref<245760xi8, #lram>)
  %b11 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b11 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b11 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a11 : memref<245760xi8, #lram>
  %f12 = memref.alloc() : memref<131072xi8, #lram>
  %a12 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f12 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a12 : memref<245760xi8, #lram>)
  %b12 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b12 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b12 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a12 : memref<245760xi8, #lram>
  %f13 = memref.alloc() : memref<131072xi8, #lram>
  %a13 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f13 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a13 : memref<245760xi8, #lram>)
  %b13 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b13 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b13 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a13 : memref<245760xi8, #lram>
  %f14 = memref.alloc() : memref<131072xi8, #lram>
  %a14 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f14 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a14 : memref<245760xi8, #lram>)
  %b14 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b14 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b14 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a14 : memref<245760xi8, #lram>
  %f15 = memref.alloc() : memref<131072xi8, #lram>
  %a15 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f15 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a15 : memref<245760xi8, #lram>)
  %b15 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b15 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b15 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a15 : memref<245760xi8, #lram>
  %f16 = memref.alloc() : memref<131072xi8, #lram>
  %a16 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f16 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a16 : memref<245760xi8, #lram>)
  %b16 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b16 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b16 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a16 : memref<245760xi8, #lram>
  %f17 = memref.alloc() : memref<131072xi8, #lram>
  %a17 = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %f17 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a17 : memref<245760xi8, #lram>)
  %b17 = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b17 : memref<245760xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b17 : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a17 : memref<245760xi8, #lram>
  return
}
