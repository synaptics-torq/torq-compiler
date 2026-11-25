// RUN: iree-opt %s --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-assign-lram-addresses{replan=true}))" | FileCheck %s
// RUN: not iree-opt %s --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-assign-lram-addresses{replan=false}))" 2>&1 | FileCheck %s --check-prefix=NOREPLAN

// The filler places %a in the middle of LRAM. Once the filler dies, the free bytes fit %b,
// but neither free interval does. %a is pinned while %b is allocated, so the block needs a
// compaction (a store/load of %a) before %a's program starts.

#lram = #torq_hl<enc mem_space = lram>

// NOREPLAN: error: failed to allocate LRAM addresses

// CHECK-LABEL: func.func @fragmented
// CHECK:         torq_hl.store
// CHECK:         torq_hl.load
// CHECK:         torq_hl.start_program
// CHECK:         torq_hl.start_program
// CHECK-NOT:     torq_hl.store
func.func @fragmented(%first: !torq_hl.invocation<slice>, %second: !torq_hl.invocation<slice>) {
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
  return
}
