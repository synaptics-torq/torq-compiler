// RUN: not iree-opt %s --torq-hw=SL2610 --pass-pipeline="builtin.module(torq-create-globals)" 2>&1 | FileCheck %s

// Two descriptors may share an XRAM code address only if their code is the same: different code
// at one address would overwrite each other at runtime.

// CHECK: error: 'torq_hl.descriptor' op has different code than another descriptor at XRAM address 1048576
// Loads the memref dialect, which the pass creates globals of.
memref.global "private" @unused : memref<1xi8>

func.func @descriptor_code_address_conflict() {
  %p = torq_hl.program "p" : !torq_hl.program<slice> {
    torq_hl.return
  }
  %i0, %c0 = torq_hl.descriptor "a" on 0 program %p : !torq_hl.program<slice> code [1, 2, 3, 4] {executor_code_address = 0 : i64, xram_code_address = 1048576 : i64} : !torq_hl.invocation<slice>, memref<4xi8>
  %i1, %c1 = torq_hl.descriptor "b" on 0 program %p : !torq_hl.program<slice> code [1, 2, 3, 4] {executor_code_address = 0 : i64, xram_code_address = 1048576 : i64} : !torq_hl.invocation<slice>, memref<4xi8>
  %i2, %c2 = torq_hl.descriptor "c" on 0 program %p : !torq_hl.program<slice> code [5, 6, 7, 8] {executor_code_address = 0 : i64, xram_code_address = 1048576 : i64} : !torq_hl.invocation<slice>, memref<4xi8>
  return
}
