// RUN: iree-opt %s --split-input-file --torq-hw=SL2610 --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq_hl.program(torq-convert-slice-program-to-torqhw)))" | FileCheck %s

// ReduceMean steps between channels by the encoded channel stride, which can pad between
// channels independently of the row stride: here 51 rows of 256 are padded to 64 rows, so the
// channel step is 64 * 256 * 2 = 32768 bytes, not 51 * 256 * 2 = 26112.

// CHECK-LABEL: func.func @reduce_mean_padded_channels
// CHECK: op : "reduce_mean"
// CHECK: DEDR dims = [{{.*}}O(H) [51, affine_map<() -> (512)>], {{.*}}O(H) [4, affine_map<() -> (32768)>]]
func.func @reduce_mean_padded_channels() {
  %p = torq_hl.program "slice_program_torq_hl.reduce_mean_0" : !torq_hl.program<slice> {
  ^bb0(%out: memref<1x4x256xbf16, #torq_hl<enc mem_space = lram>>, %w: memref<1xbf16, #torq_hl<enc mem_space = lram>>, %sb: memref<1xf32, #torq_hl<enc mem_space = lram>>, %in: memref<1x4x51x256xbf16, strided<[65536, 16384, 256, 1]>, #torq_hl<enc mem_space = lram>>):
    "torq_hl.reduce_mean"(%out, %w, %sb, %in) <{input_zp = 0 : i32, output_zp = 0 : i32, output_min = -8388608 : i32, output_max = 2139095040 : i32, shift_factor = 0 : i32}> : (memref<1x4x256xbf16, #torq_hl<enc mem_space = lram>>, memref<1xbf16, #torq_hl<enc mem_space = lram>>, memref<1xf32, #torq_hl<enc mem_space = lram>>, memref<1x4x51x256xbf16, strided<[65536, 16384, 256, 1]>, #torq_hl<enc mem_space = lram>>) -> ()
    torq_hl.return
  }
  return
}

// -----

// A batch folds into the channel loop (N * C = 4) with the same padded channel stride.

// CHECK-LABEL: func.func @reduce_mean_padded_folded_batch
// CHECK: op : "reduce_mean"
// CHECK: DEDR dims = [{{.*}}O(H) [51, affine_map<() -> (512)>], {{.*}}O(H) [4, affine_map<() -> (32768)>]]
func.func @reduce_mean_padded_folded_batch() {
  %p = torq_hl.program "slice_program_torq_hl.reduce_mean_0" : !torq_hl.program<slice> {
  ^bb0(%out: memref<2x2x256xbf16, #torq_hl<enc mem_space = lram>>, %w: memref<1xbf16, #torq_hl<enc mem_space = lram>>, %sb: memref<1xf32, #torq_hl<enc mem_space = lram>>, %in: memref<2x2x51x256xbf16, strided<[32768, 16384, 256, 1]>, #torq_hl<enc mem_space = lram>>):
    "torq_hl.reduce_mean"(%out, %w, %sb, %in) <{input_zp = 0 : i32, output_zp = 0 : i32, output_min = -8388608 : i32, output_max = 2139095040 : i32, shift_factor = 0 : i32}> : (memref<2x2x256xbf16, #torq_hl<enc mem_space = lram>>, memref<1xbf16, #torq_hl<enc mem_space = lram>>, memref<1xf32, #torq_hl<enc mem_space = lram>>, memref<2x2x51x256xbf16, strided<[32768, 16384, 256, 1]>, #torq_hl<enc mem_space = lram>>) -> ()
    torq_hl.return
  }
  return
}
