// RUN: iree-opt %s --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-prefetch-constant-loads))" | FileCheck %s

#lram = #torq_hl<enc mem_space = lram>

// Two loads read the same view of a constant, one after each of two programs. Each load moves in
// front of the wait_program of the program before it, so that its DMA runs while that program
// computes. The first move takes the shared view with it; the second leaves the view there, in
// front of both waits.

// CHECK-LABEL: func.func @shared_view
// CHECK:         torq_hl.start_program %[[INV0:[^ ]+]] :
// CHECK:         %[[VIEW:[^ ]+]] = memref.subview
// CHECK:         torq_hl.load %[[VIEW]] :
// CHECK:         torq_hl.wait_program %[[INV0]] :
// CHECK:         torq_hl.start_program %[[INV1:[^ ]+]] :
// CHECK:         torq_hl.load %[[VIEW]] :
// CHECK:         torq_hl.wait_program %[[INV1]] :
func.func @shared_view() {
  %c = "torq_hl.const"() <{value = dense<1> : tensor<1000xi8>}> : () -> memref<1000xi8>
  %big = memref.alloc() : memref<1024xi8, #lram>
  %p0 = torq_hl.program "p0" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<1024xi8, #lram>):
    torq_hl.return
  }
  %inv0, %code0 = torq_hl.create_invocation "p0" program(%p0 : !torq_hl.program<slice>) on 0 : !torq_hl.invocation<slice>, memref<16xi8>
  %c0 = memref.alloc() : memref<16xi8, #lram>
  torq_hl.load %code0 : memref<16xi8> to %c0 : memref<16xi8, #lram> {element_size_bytes = 16 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  torq_hl.start_program %inv0 : !torq_hl.invocation<slice> args(%big : memref<1024xi8, #lram>) code(%c0 : memref<16xi8, #lram>) {arg_accesses = [2 : i32]}
  torq_hl.wait_program %inv0 : !torq_hl.invocation<slice>
  memref.dealloc %c0 : memref<16xi8, #lram>
  %v = memref.subview %c[0] [500] [1] : memref<1000xi8> to memref<500xi8>
  %a0 = memref.alloc() : memref<500xi8, #lram>
  torq_hl.load %v : memref<500xi8> to %a0 : memref<500xi8, #lram> {element_size_bytes = 500 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  memref.dealloc %a0 : memref<500xi8, #lram>
  %p1 = torq_hl.program "p1" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<1024xi8, #lram>):
    torq_hl.return
  }
  %inv1, %code1 = torq_hl.create_invocation "p1" program(%p1 : !torq_hl.program<slice>) on 0 : !torq_hl.invocation<slice>, memref<16xi8>
  %c1 = memref.alloc() : memref<16xi8, #lram>
  torq_hl.load %code1 : memref<16xi8> to %c1 : memref<16xi8, #lram> {element_size_bytes = 16 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  torq_hl.start_program %inv1 : !torq_hl.invocation<slice> args(%big : memref<1024xi8, #lram>) code(%c1 : memref<16xi8, #lram>) {arg_accesses = [2 : i32]}
  torq_hl.wait_program %inv1 : !torq_hl.invocation<slice>
  memref.dealloc %c1 : memref<16xi8, #lram>
  %a1 = memref.alloc() : memref<500xi8, #lram>
  torq_hl.load %v : memref<500xi8> to %a1 : memref<500xi8, #lram> {element_size_bytes = 500 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  memref.dealloc %a1 : memref<500xi8, #lram>
  memref.dealloc %big : memref<1024xi8, #lram>
  return
}
