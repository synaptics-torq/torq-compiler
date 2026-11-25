// RUN: not iree-opt %s --split-input-file --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-assign-lram-addresses{replan=true}))" 2>&1 | FileCheck %s

#lram = #torq_hl<enc mem_space = lram>

// Two simultaneous buffers exceed SL2610's usable LRAM regardless of layout.
// CHECK: error: failed to allocate LRAM addresses
func.func @over_budget(%first: !torq_hl.invocation<slice>, %second: !torq_hl.invocation<slice>) {
  %f0 = memref.alloc() : memref<131072xi8, #lram>
  %a0 = memref.alloc() : memref<270336xi8, #lram>
  memref.dealloc %f0 : memref<131072xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a0 : memref<270336xi8, #lram>)
  %b0 = memref.alloc() : memref<270336xi8, #lram>
  torq_hl.start_program %second : !torq_hl.invocation<slice> args(%b0 : memref<270336xi8, #lram>)
  torq_hl.wait_program %second : !torq_hl.invocation<slice>
  memref.dealloc %b0 : memref<270336xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a0 : memref<270336xi8, #lram>
  return
}

// -----

#lram = #torq_hl<enc mem_space = lram>

// The obstacle %a is in use by a running program, so it cannot be moved.
// CHECK: error: failed to allocate LRAM addresses
func.func @pinned(%first: !torq_hl.invocation<slice>) {
  %f = memref.alloc() : memref<131072xi8, #lram>
  %a = memref.alloc() : memref<245760xi8, #lram>
  torq_hl.start_program %first : !torq_hl.invocation<slice> args(%a : memref<245760xi8, #lram>)
  memref.dealloc %f : memref<131072xi8, #lram>
  %b = memref.alloc() : memref<245760xi8, #lram>
  memref.dealloc %b : memref<245760xi8, #lram>
  torq_hl.wait_program %first : !torq_hl.invocation<slice>
  memref.dealloc %a : memref<245760xi8, #lram>
  return
}
