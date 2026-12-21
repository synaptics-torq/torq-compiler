// RUN: iree-opt %s --split-input-file --pass-pipeline="builtin.module(func.func(torq-linalg-to-torqhl-conversion))" | FileCheck %s

// The init of a sum tiled by tile-and-fuse in a nest of loops over parallel dims (batch, then
// columns) still holds the zero fill when it is read: each tile reads and writes its own slot,
// offset by both loop indices. The sum runs on the slices, with no add of the init.
// CHECK-LABEL: func.func @sum_in_batch_then_column_loops
// CHECK:         torq_hl.reduce
// CHECK-NOT:     linalg.reduce
// CHECK-NOT:     torq_hl.add
func.func @sum_in_batch_then_column_loops(%in: tensor<2x8x16xi32>) -> tensor<2x16xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<2x16xi32>
  %fill = linalg.fill ins(%zero : i32) outs(%empty : tensor<2x16xi32>) -> tensor<2x16xi32>
  %res = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc = %fill) -> (tensor<2x16xi32>) {
    %inner = scf.for %n = %c0 to %c16 step %c4 iter_args(%acc2 = %acc) -> (tensor<2x16xi32>) {
      %x = tensor.extract_slice %in[%b, 0, %n] [1, 8, 4] [1, 1, 1] : tensor<2x8x16xi32> to tensor<1x8x4xi32>
      %init = tensor.extract_slice %acc2[%b, %n] [1, 4] [1, 1] : tensor<2x16xi32> to tensor<1x4xi32>
      %sum = linalg.reduce ins(%x : tensor<1x8x4xi32>) outs(%init : tensor<1x4xi32>) dimensions = [1]
        (%e: i32, %a: i32) {
          %s = arith.addi %e, %a : i32
          linalg.yield %s : i32
        }
      %ins = tensor.insert_slice %sum into %acc2[%b, %n] [1, 4] [1, 1] : tensor<1x4xi32> into tensor<2x16xi32>
      scf.yield %ins : tensor<2x16xi32>
    }
    scf.yield %inner : tensor<2x16xi32>
  }
  return %res : tensor<2x16xi32>
}

// -----

// The same with three loops (batch, heads, columns).
// CHECK-LABEL: func.func @sum_in_three_tile_loops
// CHECK:         torq_hl.reduce
// CHECK-NOT:     linalg.reduce
// CHECK-NOT:     torq_hl.add
func.func @sum_in_three_tile_loops(%in: tensor<2x2x8x16xi32>) -> tensor<2x2x16xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<2x2x16xi32>
  %fill = linalg.fill ins(%zero : i32) outs(%empty : tensor<2x2x16xi32>) -> tensor<2x2x16xi32>
  %res = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc = %fill) -> (tensor<2x2x16xi32>) {
    %mid = scf.for %h = %c0 to %c2 step %c1 iter_args(%acc1 = %acc) -> (tensor<2x2x16xi32>) {
      %inner = scf.for %n = %c0 to %c16 step %c4 iter_args(%acc2 = %acc1) -> (tensor<2x2x16xi32>) {
        %x = tensor.extract_slice %in[%b, %h, 0, %n] [1, 1, 8, 4] [1, 1, 1, 1] : tensor<2x2x8x16xi32> to tensor<1x1x8x4xi32>
        %init = tensor.extract_slice %acc2[%b, %h, %n] [1, 1, 4] [1, 1, 1] : tensor<2x2x16xi32> to tensor<1x1x4xi32>
        %sum = linalg.reduce ins(%x : tensor<1x1x8x4xi32>) outs(%init : tensor<1x1x4xi32>) dimensions = [2]
          (%e: i32, %a: i32) {
            %s = arith.addi %e, %a : i32
            linalg.yield %s : i32
          }
        %ins = tensor.insert_slice %sum into %acc2[%b, %h, %n] [1, 1, 4] [1, 1, 1] : tensor<1x1x4xi32> into tensor<2x2x16xi32>
        scf.yield %ins : tensor<2x2x16xi32>
      }
      scf.yield %inner : tensor<2x2x16xi32>
    }
    scf.yield %mid : tensor<2x2x16xi32>
  }
  return %res : tensor<2x2x16xi32>
}

// -----

// The outer loop does not offset the slot: every iteration adds into the same slot, so from its
// second iteration on, the init is a partial sum, not the fill. The sum must not be lowered as if
// it started from zero.
// CHECK-LABEL: func.func @outer_loop_writes_the_same_slot
// CHECK:         linalg.reduce
// CHECK-NOT:     torq_hl.reduce
func.func @outer_loop_writes_the_same_slot(%in: tensor<2x8x16xi32>) -> tensor<1x16xi32> {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<1x16xi32>
  %fill = linalg.fill ins(%zero : i32) outs(%empty : tensor<1x16xi32>) -> tensor<1x16xi32>
  %res = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc = %fill) -> (tensor<1x16xi32>) {
    %inner = scf.for %n = %c0 to %c16 step %c4 iter_args(%acc2 = %acc) -> (tensor<1x16xi32>) {
      %x = tensor.extract_slice %in[%b, 0, %n] [1, 8, 4] [1, 1, 1] : tensor<2x8x16xi32> to tensor<1x8x4xi32>
      %init = tensor.extract_slice %acc2[0, %n] [1, 4] [1, 1] : tensor<1x16xi32> to tensor<1x4xi32>
      %sum = linalg.reduce ins(%x : tensor<1x8x4xi32>) outs(%init : tensor<1x4xi32>) dimensions = [1]
        (%e: i32, %a: i32) {
          %s = arith.addi %e, %a : i32
          linalg.yield %s : i32
        }
      %ins = tensor.insert_slice %sum into %acc2[0, %n] [1, 4] [1, 1] : tensor<1x4xi32> into tensor<1x16xi32>
      scf.yield %ins : tensor<1x16xi32>
    }
    scf.yield %inner : tensor<1x16xi32>
  }
  return %res : tensor<1x16xi32>
}

// -----

// The outer loop also reads the slot of batch 0 outside the inner loop: from its second
// iteration on, that slot holds the sums of batch 0, so the second sum must not start from the
// fill either.
// CHECK-LABEL: func.func @outer_loop_reads_an_earlier_slot
// CHECK:         linalg.reduce
// CHECK:         linalg.reduce
// CHECK-NOT:     torq_hl.reduce
func.func @outer_loop_reads_an_earlier_slot(%in: tensor<2x8x16xi32>) -> (tensor<2x16xi32>, tensor<1x4xi32>) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %c4 = arith.constant 4 : index
  %c16 = arith.constant 16 : index
  %zero = arith.constant 0 : i32
  %empty = tensor.empty() : tensor<2x16xi32>
  %fill = linalg.fill ins(%zero : i32) outs(%empty : tensor<2x16xi32>) -> tensor<2x16xi32>
  %empty4 = tensor.empty() : tensor<1x4xi32>
  %res:2 = scf.for %b = %c0 to %c2 step %c1 iter_args(%acc = %fill, %last = %empty4) -> (tensor<2x16xi32>, tensor<1x4xi32>) {
    %first = tensor.extract_slice %acc[0, 0] [1, 4] [1, 1] : tensor<2x16xi32> to tensor<1x4xi32>
    %y = tensor.extract_slice %in[%b, 0, 0] [1, 8, 4] [1, 1, 1] : tensor<2x8x16xi32> to tensor<1x8x4xi32>
    %again = linalg.reduce ins(%y : tensor<1x8x4xi32>) outs(%first : tensor<1x4xi32>) dimensions = [1]
      (%e: i32, %a: i32) {
        %s = arith.addi %e, %a : i32
        linalg.yield %s : i32
      }
    %inner = scf.for %n = %c0 to %c16 step %c4 iter_args(%acc2 = %acc) -> (tensor<2x16xi32>) {
      %x = tensor.extract_slice %in[%b, 0, %n] [1, 8, 4] [1, 1, 1] : tensor<2x8x16xi32> to tensor<1x8x4xi32>
      %init = tensor.extract_slice %acc2[%b, %n] [1, 4] [1, 1] : tensor<2x16xi32> to tensor<1x4xi32>
      %sum = linalg.reduce ins(%x : tensor<1x8x4xi32>) outs(%init : tensor<1x4xi32>) dimensions = [1]
        (%e: i32, %a: i32) {
          %s = arith.addi %e, %a : i32
          linalg.yield %s : i32
        }
      %ins = tensor.insert_slice %sum into %acc2[%b, %n] [1, 4] [1, 1] : tensor<1x4xi32> into tensor<2x16xi32>
      scf.yield %ins : tensor<2x16xi32>
    }
    scf.yield %inner, %again : tensor<2x16xi32>, tensor<1x4xi32>
  }
  return %res#0, %res#1 : tensor<2x16xi32>, tensor<1x4xi32>
}
