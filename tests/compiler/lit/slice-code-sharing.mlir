// RUN: iree-opt %s --torq-hw=SL2610 --pass-pipeline="builtin.module(func.func(torq-assign-dtcm-itcm-xram-addresses))" | FileCheck %s

// Slice invocations whose code is the same (equivalent program bodies, executor, CFG/NDL split
// and LRAM placement of the code and arguments) share one XRAM code section. Any difference
// gets a section of its own.

// CHECK-LABEL: func.func @slice_code_sharing
// Each section is 336 bytes, so a new section starts 336 bytes after the previous one.
// CHECK: torq_hl.create_invocation {{.*}} xram_code_address = [[#FIRST:]] :
// CHECK: torq_hl.create_invocation {{.*}} xram_code_address = [[#FIRST]] :
// CHECK: torq_hl.create_invocation {{.*}} xram_code_address = [[#FIRST+336]] :
// CHECK: torq_hl.create_invocation {{.*}} xram_code_address = [[#FIRST+672]] :
// CHECK: torq_hl.create_invocation {{.*}} xram_code_address = [[#FIRST+1008]] :
// CHECK: torq_hl.create_invocation {{.*}} xram_code_address = [[#FIRST+1344]] :
func.func @slice_code_sharing() {
  %b = memref.alloc() {lram_address = 1280 : i64} : memref<2xi32, #torq_hl<enc mem_space = lram>>
  %w = memref.alloc() {lram_address = 1288 : i64} : memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>
  %d = memref.alloc() {lram_address = 491520 : i64} : memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>
  // The first copy of the program gets its own code section.
  %p0 = torq_hl.program "slice_program_torq_hl.matmul_0" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, %arg1: memref<2xi32, #torq_hl<enc mem_space = lram>>, %arg2: memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, %arg3: memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>):
    torq_hw.slice_task{
    op : "matmul-fast"
     D %arg3 : memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>
     W %arg2 : memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>
     B %arg1 : memref<2xi32, #torq_hl<enc mem_space = lram>>
     Q %arg0 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
     CFG {alu_op0_mode = [MUL, UNUSED], alu_op1_mode = [ACC, UNUSED], alu_d_unsigned = 0, alu_w_unsigned = 0, act_mode = ACT, act_lsh = [0, 0, 0, 0], act_clip_min = -2147483648, act_clip_max = 2147483647, weight_format = SI, alu_format = I, act_format = I,}
     [{DEBR dims = [B(L) [4, affine_map<() -> (1)>], D(L) [2, affine_map<() -> (4)>], O(H) [1, affine_map<() -> (0)>]]}, {DEWR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [8, affine_map<() -> (1)>], V(H) [4, affine_map<() -> (128)>], A(H) [16, affine_map<() -> (8)>], O(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (512)>], O(H) [1, affine_map<() -> (4096)>]]}, {DEDR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [64, affine_map<() -> (1)>], A(H) [8, affine_map<() -> (256)>], A(H) [16, affine_map<() -> (2048)>], O(H) [4, affine_map<() -> (64)>], O(H) [8, affine_map<() -> (0)>], O(H) [1, affine_map<() -> (32768)>]]}, {DEQW dims = [B(L) [2, affine_map<() -> (1)>], D(L) [16, affine_map<() -> (2)>], A(H) [4, affine_map<() -> (0)>], O(H) [4, affine_map<() -> (512)>], A(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (2048)>], O(H) [1, affine_map<() -> (16384)>], B(S) [2, affine_map<() -> (1)>], X(S) [256, affine_map<() -> (2)>]]}, {REF dims = []}]
     [{ACBW dims = [B(L) [8, 1], D(L) [1, 8], G(L) [1, 0], T(H) [1, 0]]}, {CEWW dims = [B(L) [1, 1], D(L) [8, 1], G(L) [1, 0], S(H) [4, 8], T(H) [512, 0]]}, {CEDW dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEDR dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEWR dims = [B(L) [1, 1], D(L) [1, 0], G(L) [4, 1], S(H) [8, 4], T(H) [512, 0]]}, {ACBR dims = [B(L) [8, 1], D(L) [1, 8], M(H) [512, 0], T(H) [1, 0]]}, {ACPR dims = [B(L) [4, 1], D(L) [16, 4], G(L) [1, 0], S(H) [16, 64], T(H) [32, 0]]}, {CEPR dims = [B(L) [4, 1], D(L) [256, 4], N(H) [128, 0], T(H) [32, 0]]}]
    }
    torq_hl.return
  }
  %inv0, %code0 = torq_hl.create_invocation "slice_matmul" program(%p0 : !torq_hl.program<slice>) on 0 {torq.slice_cfg_size = 192 : i32, torq.slice_ndl_size = 144 : i32} : !torq_hl.invocation<slice>, memref<336xi8>
  %c0 = memref.alloc() {lram_address = 5384 : i64} : memref<336xi8, #torq_hl<enc mem_space = lram>>
  torq_hl.load %code0 : memref<336xi8> to %c0 : memref<336xi8, #torq_hl<enc mem_space = lram>> {element_size_bytes = 336 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %q0 = memref.alloc() {lram_address = 475136 : i64} : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  torq_hl.start_program %inv0 : !torq_hl.invocation<slice> args(%q0, %b, %w, %d : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, memref<2xi32, #torq_hl<enc mem_space = lram>>, memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>) code(%c0 : memref<336xi8, #torq_hl<enc mem_space = lram>>) {arg_accesses = [2 : i32, 1 : i32, 1 : i32, 1 : i32]}
  torq_hl.wait_program %inv0 : !torq_hl.invocation<slice>
  memref.dealloc %q0 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  memref.dealloc %c0 : memref<336xi8, #torq_hl<enc mem_space = lram>>
  // The same program, executor and LRAM placement shares it.
  %p1 = torq_hl.program "slice_program_torq_hl.matmul_0" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, %arg1: memref<2xi32, #torq_hl<enc mem_space = lram>>, %arg2: memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, %arg3: memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>):
    torq_hw.slice_task{
    op : "matmul-fast"
     D %arg3 : memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>
     W %arg2 : memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>
     B %arg1 : memref<2xi32, #torq_hl<enc mem_space = lram>>
     Q %arg0 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
     CFG {alu_op0_mode = [MUL, UNUSED], alu_op1_mode = [ACC, UNUSED], alu_d_unsigned = 0, alu_w_unsigned = 0, act_mode = ACT, act_lsh = [0, 0, 0, 0], act_clip_min = -2147483648, act_clip_max = 2147483647, weight_format = SI, alu_format = I, act_format = I,}
     [{DEBR dims = [B(L) [4, affine_map<() -> (1)>], D(L) [2, affine_map<() -> (4)>], O(H) [1, affine_map<() -> (0)>]]}, {DEWR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [8, affine_map<() -> (1)>], V(H) [4, affine_map<() -> (128)>], A(H) [16, affine_map<() -> (8)>], O(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (512)>], O(H) [1, affine_map<() -> (4096)>]]}, {DEDR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [64, affine_map<() -> (1)>], A(H) [8, affine_map<() -> (256)>], A(H) [16, affine_map<() -> (2048)>], O(H) [4, affine_map<() -> (64)>], O(H) [8, affine_map<() -> (0)>], O(H) [1, affine_map<() -> (32768)>]]}, {DEQW dims = [B(L) [2, affine_map<() -> (1)>], D(L) [16, affine_map<() -> (2)>], A(H) [4, affine_map<() -> (0)>], O(H) [4, affine_map<() -> (512)>], A(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (2048)>], O(H) [1, affine_map<() -> (16384)>], B(S) [2, affine_map<() -> (1)>], X(S) [256, affine_map<() -> (2)>]]}, {REF dims = []}]
     [{ACBW dims = [B(L) [8, 1], D(L) [1, 8], G(L) [1, 0], T(H) [1, 0]]}, {CEWW dims = [B(L) [1, 1], D(L) [8, 1], G(L) [1, 0], S(H) [4, 8], T(H) [512, 0]]}, {CEDW dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEDR dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEWR dims = [B(L) [1, 1], D(L) [1, 0], G(L) [4, 1], S(H) [8, 4], T(H) [512, 0]]}, {ACBR dims = [B(L) [8, 1], D(L) [1, 8], M(H) [512, 0], T(H) [1, 0]]}, {ACPR dims = [B(L) [4, 1], D(L) [16, 4], G(L) [1, 0], S(H) [16, 64], T(H) [32, 0]]}, {CEPR dims = [B(L) [4, 1], D(L) [256, 4], N(H) [128, 0], T(H) [32, 0]]}]
    }
    torq_hl.return
  }
  %inv1, %code1 = torq_hl.create_invocation "slice_matmul" program(%p1 : !torq_hl.program<slice>) on 0 {torq.slice_cfg_size = 192 : i32, torq.slice_ndl_size = 144 : i32} : !torq_hl.invocation<slice>, memref<336xi8>
  %c1 = memref.alloc() {lram_address = 5384 : i64} : memref<336xi8, #torq_hl<enc mem_space = lram>>
  torq_hl.load %code1 : memref<336xi8> to %c1 : memref<336xi8, #torq_hl<enc mem_space = lram>> {element_size_bytes = 336 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %q1 = memref.alloc() {lram_address = 475136 : i64} : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  torq_hl.start_program %inv1 : !torq_hl.invocation<slice> args(%q1, %b, %w, %d : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, memref<2xi32, #torq_hl<enc mem_space = lram>>, memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>) code(%c1 : memref<336xi8, #torq_hl<enc mem_space = lram>>) {arg_accesses = [2 : i32, 1 : i32, 1 : i32, 1 : i32]}
  torq_hl.wait_program %inv1 : !torq_hl.invocation<slice>
  memref.dealloc %q1 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  memref.dealloc %c1 : memref<336xi8, #torq_hl<enc mem_space = lram>>
  // A different output address changes the NDLs: a new section.
  %p2 = torq_hl.program "slice_program_torq_hl.matmul_0" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, %arg1: memref<2xi32, #torq_hl<enc mem_space = lram>>, %arg2: memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, %arg3: memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>):
    torq_hw.slice_task{
    op : "matmul-fast"
     D %arg3 : memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>
     W %arg2 : memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>
     B %arg1 : memref<2xi32, #torq_hl<enc mem_space = lram>>
     Q %arg0 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
     CFG {alu_op0_mode = [MUL, UNUSED], alu_op1_mode = [ACC, UNUSED], alu_d_unsigned = 0, alu_w_unsigned = 0, act_mode = ACT, act_lsh = [0, 0, 0, 0], act_clip_min = -2147483648, act_clip_max = 2147483647, weight_format = SI, alu_format = I, act_format = I,}
     [{DEBR dims = [B(L) [4, affine_map<() -> (1)>], D(L) [2, affine_map<() -> (4)>], O(H) [1, affine_map<() -> (0)>]]}, {DEWR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [8, affine_map<() -> (1)>], V(H) [4, affine_map<() -> (128)>], A(H) [16, affine_map<() -> (8)>], O(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (512)>], O(H) [1, affine_map<() -> (4096)>]]}, {DEDR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [64, affine_map<() -> (1)>], A(H) [8, affine_map<() -> (256)>], A(H) [16, affine_map<() -> (2048)>], O(H) [4, affine_map<() -> (64)>], O(H) [8, affine_map<() -> (0)>], O(H) [1, affine_map<() -> (32768)>]]}, {DEQW dims = [B(L) [2, affine_map<() -> (1)>], D(L) [16, affine_map<() -> (2)>], A(H) [4, affine_map<() -> (0)>], O(H) [4, affine_map<() -> (512)>], A(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (2048)>], O(H) [1, affine_map<() -> (16384)>], B(S) [2, affine_map<() -> (1)>], X(S) [256, affine_map<() -> (2)>]]}, {REF dims = []}]
     [{ACBW dims = [B(L) [8, 1], D(L) [1, 8], G(L) [1, 0], T(H) [1, 0]]}, {CEWW dims = [B(L) [1, 1], D(L) [8, 1], G(L) [1, 0], S(H) [4, 8], T(H) [512, 0]]}, {CEDW dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEDR dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEWR dims = [B(L) [1, 1], D(L) [1, 0], G(L) [4, 1], S(H) [8, 4], T(H) [512, 0]]}, {ACBR dims = [B(L) [8, 1], D(L) [1, 8], M(H) [512, 0], T(H) [1, 0]]}, {ACPR dims = [B(L) [4, 1], D(L) [16, 4], G(L) [1, 0], S(H) [16, 64], T(H) [32, 0]]}, {CEPR dims = [B(L) [4, 1], D(L) [256, 4], N(H) [128, 0], T(H) [32, 0]]}]
    }
    torq_hl.return
  }
  %inv2, %code2 = torq_hl.create_invocation "slice_matmul" program(%p2 : !torq_hl.program<slice>) on 0 {torq.slice_cfg_size = 192 : i32, torq.slice_ndl_size = 144 : i32} : !torq_hl.invocation<slice>, memref<336xi8>
  %c2 = memref.alloc() {lram_address = 5384 : i64} : memref<336xi8, #torq_hl<enc mem_space = lram>>
  torq_hl.load %code2 : memref<336xi8> to %c2 : memref<336xi8, #torq_hl<enc mem_space = lram>> {element_size_bytes = 336 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %q2 = memref.alloc() {lram_address = 458752 : i64} : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  torq_hl.start_program %inv2 : !torq_hl.invocation<slice> args(%q2, %b, %w, %d : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, memref<2xi32, #torq_hl<enc mem_space = lram>>, memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>) code(%c2 : memref<336xi8, #torq_hl<enc mem_space = lram>>) {arg_accesses = [2 : i32, 1 : i32, 1 : i32, 1 : i32]}
  torq_hl.wait_program %inv2 : !torq_hl.invocation<slice>
  memref.dealloc %q2 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  memref.dealloc %c2 : memref<336xi8, #torq_hl<enc mem_space = lram>>
  // A different executor: a new section.
  %p3 = torq_hl.program "slice_program_torq_hl.matmul_0" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, %arg1: memref<2xi32, #torq_hl<enc mem_space = lram>>, %arg2: memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, %arg3: memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>):
    torq_hw.slice_task{
    op : "matmul-fast"
     D %arg3 : memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>
     W %arg2 : memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>
     B %arg1 : memref<2xi32, #torq_hl<enc mem_space = lram>>
     Q %arg0 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
     CFG {alu_op0_mode = [MUL, UNUSED], alu_op1_mode = [ACC, UNUSED], alu_d_unsigned = 0, alu_w_unsigned = 0, act_mode = ACT, act_lsh = [0, 0, 0, 0], act_clip_min = -2147483648, act_clip_max = 2147483647, weight_format = SI, alu_format = I, act_format = I,}
     [{DEBR dims = [B(L) [4, affine_map<() -> (1)>], D(L) [2, affine_map<() -> (4)>], O(H) [1, affine_map<() -> (0)>]]}, {DEWR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [8, affine_map<() -> (1)>], V(H) [4, affine_map<() -> (128)>], A(H) [16, affine_map<() -> (8)>], O(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (512)>], O(H) [1, affine_map<() -> (4096)>]]}, {DEDR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [64, affine_map<() -> (1)>], A(H) [8, affine_map<() -> (256)>], A(H) [16, affine_map<() -> (2048)>], O(H) [4, affine_map<() -> (64)>], O(H) [8, affine_map<() -> (0)>], O(H) [1, affine_map<() -> (32768)>]]}, {DEQW dims = [B(L) [2, affine_map<() -> (1)>], D(L) [16, affine_map<() -> (2)>], A(H) [4, affine_map<() -> (0)>], O(H) [4, affine_map<() -> (512)>], A(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (2048)>], O(H) [1, affine_map<() -> (16384)>], B(S) [2, affine_map<() -> (1)>], X(S) [256, affine_map<() -> (2)>]]}, {REF dims = []}]
     [{ACBW dims = [B(L) [8, 1], D(L) [1, 8], G(L) [1, 0], T(H) [1, 0]]}, {CEWW dims = [B(L) [1, 1], D(L) [8, 1], G(L) [1, 0], S(H) [4, 8], T(H) [512, 0]]}, {CEDW dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEDR dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEWR dims = [B(L) [1, 1], D(L) [1, 0], G(L) [4, 1], S(H) [8, 4], T(H) [512, 0]]}, {ACBR dims = [B(L) [8, 1], D(L) [1, 8], M(H) [512, 0], T(H) [1, 0]]}, {ACPR dims = [B(L) [4, 1], D(L) [16, 4], G(L) [1, 0], S(H) [16, 64], T(H) [32, 0]]}, {CEPR dims = [B(L) [4, 1], D(L) [256, 4], N(H) [128, 0], T(H) [32, 0]]}]
    }
    torq_hl.return
  }
  %inv3, %code3 = torq_hl.create_invocation "slice_matmul" program(%p3 : !torq_hl.program<slice>) on 1 {torq.slice_cfg_size = 192 : i32, torq.slice_ndl_size = 144 : i32} : !torq_hl.invocation<slice>, memref<336xi8>
  %c3 = memref.alloc() {lram_address = 5384 : i64} : memref<336xi8, #torq_hl<enc mem_space = lram>>
  torq_hl.load %code3 : memref<336xi8> to %c3 : memref<336xi8, #torq_hl<enc mem_space = lram>> {element_size_bytes = 336 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %q3 = memref.alloc() {lram_address = 475136 : i64} : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  torq_hl.start_program %inv3 : !torq_hl.invocation<slice> args(%q3, %b, %w, %d : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, memref<2xi32, #torq_hl<enc mem_space = lram>>, memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>) code(%c3 : memref<336xi8, #torq_hl<enc mem_space = lram>>) {arg_accesses = [2 : i32, 1 : i32, 1 : i32, 1 : i32]}
  torq_hl.wait_program %inv3 : !torq_hl.invocation<slice>
  memref.dealloc %q3 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  memref.dealloc %c3 : memref<336xi8, #torq_hl<enc mem_space = lram>>
  // A different code address: a new section.
  %p4 = torq_hl.program "slice_program_torq_hl.matmul_0" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, %arg1: memref<2xi32, #torq_hl<enc mem_space = lram>>, %arg2: memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, %arg3: memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>):
    torq_hw.slice_task{
    op : "matmul-fast"
     D %arg3 : memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>
     W %arg2 : memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>
     B %arg1 : memref<2xi32, #torq_hl<enc mem_space = lram>>
     Q %arg0 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
     CFG {alu_op0_mode = [MUL, UNUSED], alu_op1_mode = [ACC, UNUSED], alu_d_unsigned = 0, alu_w_unsigned = 0, act_mode = ACT, act_lsh = [0, 0, 0, 0], act_clip_min = -2147483648, act_clip_max = 2147483647, weight_format = SI, alu_format = I, act_format = I,}
     [{DEBR dims = [B(L) [4, affine_map<() -> (1)>], D(L) [2, affine_map<() -> (4)>], O(H) [1, affine_map<() -> (0)>]]}, {DEWR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [8, affine_map<() -> (1)>], V(H) [4, affine_map<() -> (128)>], A(H) [16, affine_map<() -> (8)>], O(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (512)>], O(H) [1, affine_map<() -> (4096)>]]}, {DEDR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [64, affine_map<() -> (1)>], A(H) [8, affine_map<() -> (256)>], A(H) [16, affine_map<() -> (2048)>], O(H) [4, affine_map<() -> (64)>], O(H) [8, affine_map<() -> (0)>], O(H) [1, affine_map<() -> (32768)>]]}, {DEQW dims = [B(L) [2, affine_map<() -> (1)>], D(L) [16, affine_map<() -> (2)>], A(H) [4, affine_map<() -> (0)>], O(H) [4, affine_map<() -> (512)>], A(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (2048)>], O(H) [1, affine_map<() -> (16384)>], B(S) [2, affine_map<() -> (1)>], X(S) [256, affine_map<() -> (2)>]]}, {REF dims = []}]
     [{ACBW dims = [B(L) [8, 1], D(L) [1, 8], G(L) [1, 0], T(H) [1, 0]]}, {CEWW dims = [B(L) [1, 1], D(L) [8, 1], G(L) [1, 0], S(H) [4, 8], T(H) [512, 0]]}, {CEDW dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEDR dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEWR dims = [B(L) [1, 1], D(L) [1, 0], G(L) [4, 1], S(H) [8, 4], T(H) [512, 0]]}, {ACBR dims = [B(L) [8, 1], D(L) [1, 8], M(H) [512, 0], T(H) [1, 0]]}, {ACPR dims = [B(L) [4, 1], D(L) [16, 4], G(L) [1, 0], S(H) [16, 64], T(H) [32, 0]]}, {CEPR dims = [B(L) [4, 1], D(L) [256, 4], N(H) [128, 0], T(H) [32, 0]]}]
    }
    torq_hl.return
  }
  %inv4, %code4 = torq_hl.create_invocation "slice_matmul" program(%p4 : !torq_hl.program<slice>) on 0 {torq.slice_cfg_size = 192 : i32, torq.slice_ndl_size = 144 : i32} : !torq_hl.invocation<slice>, memref<336xi8>
  %c4 = memref.alloc() {lram_address = 14600 : i64} : memref<336xi8, #torq_hl<enc mem_space = lram>>
  torq_hl.load %code4 : memref<336xi8> to %c4 : memref<336xi8, #torq_hl<enc mem_space = lram>> {element_size_bytes = 336 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %q4 = memref.alloc() {lram_address = 475136 : i64} : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  torq_hl.start_program %inv4 : !torq_hl.invocation<slice> args(%q4, %b, %w, %d : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, memref<2xi32, #torq_hl<enc mem_space = lram>>, memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>) code(%c4 : memref<336xi8, #torq_hl<enc mem_space = lram>>) {arg_accesses = [2 : i32, 1 : i32, 1 : i32, 1 : i32]}
  torq_hl.wait_program %inv4 : !torq_hl.invocation<slice>
  memref.dealloc %q4 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  memref.dealloc %c4 : memref<336xi8, #torq_hl<enc mem_space = lram>>
  // A different program body: a new section.
  %p5 = torq_hl.program "slice_program_torq_hl.matmul_0" : !torq_hl.program<slice> {
  ^bb0(%arg0: memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, %arg1: memref<2xi32, #torq_hl<enc mem_space = lram>>, %arg2: memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, %arg3: memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>):
    torq_hw.slice_task{
    op : "matmul-fast"
     D %arg3 : memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>
     W %arg2 : memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>
     B %arg1 : memref<2xi32, #torq_hl<enc mem_space = lram>>
     Q %arg0 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
     CFG {alu_op0_mode = [MUL, UNUSED], alu_op1_mode = [ACC, UNUSED], alu_d_unsigned = 0, alu_w_unsigned = 0, act_mode = ACT, act_lsh = [0, 0, 0, 0], act_clip_min = -2147483648, act_clip_max = 127, weight_format = SI, alu_format = I, act_format = I,}
     [{DEBR dims = [B(L) [4, affine_map<() -> (1)>], D(L) [2, affine_map<() -> (4)>], O(H) [1, affine_map<() -> (0)>]]}, {DEWR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [8, affine_map<() -> (1)>], V(H) [4, affine_map<() -> (128)>], A(H) [16, affine_map<() -> (8)>], O(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (512)>], O(H) [1, affine_map<() -> (4096)>]]}, {DEDR dims = [B(L) [1, affine_map<() -> (1)>], D(L) [64, affine_map<() -> (1)>], A(H) [8, affine_map<() -> (256)>], A(H) [16, affine_map<() -> (2048)>], O(H) [4, affine_map<() -> (64)>], O(H) [8, affine_map<() -> (0)>], O(H) [1, affine_map<() -> (32768)>]]}, {DEQW dims = [B(L) [2, affine_map<() -> (1)>], D(L) [16, affine_map<() -> (2)>], A(H) [4, affine_map<() -> (0)>], O(H) [4, affine_map<() -> (512)>], A(H) [4, affine_map<() -> (0)>], O(H) [8, affine_map<() -> (2048)>], O(H) [1, affine_map<() -> (16384)>], B(S) [2, affine_map<() -> (1)>], X(S) [256, affine_map<() -> (2)>]]}, {REF dims = []}]
     [{ACBW dims = [B(L) [8, 1], D(L) [1, 8], G(L) [1, 0], T(H) [1, 0]]}, {CEWW dims = [B(L) [1, 1], D(L) [8, 1], G(L) [1, 0], S(H) [4, 8], T(H) [512, 0]]}, {CEDW dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEDR dims = [B(L) [1, 1], D(L) [64, 1], T(H) [4096, 0]]}, {CEWR dims = [B(L) [1, 1], D(L) [1, 0], G(L) [4, 1], S(H) [8, 4], T(H) [512, 0]]}, {ACBR dims = [B(L) [8, 1], D(L) [1, 8], M(H) [512, 0], T(H) [1, 0]]}, {ACPR dims = [B(L) [4, 1], D(L) [16, 4], G(L) [1, 0], S(H) [16, 64], T(H) [32, 0]]}, {CEPR dims = [B(L) [4, 1], D(L) [256, 4], N(H) [128, 0], T(H) [32, 0]]}]
    }
    torq_hl.return
  }
  %inv5, %code5 = torq_hl.create_invocation "slice_matmul" program(%p5 : !torq_hl.program<slice>) on 0 {torq.slice_cfg_size = 192 : i32, torq.slice_ndl_size = 144 : i32} : !torq_hl.invocation<slice>, memref<336xi8>
  %c5 = memref.alloc() {lram_address = 5384 : i64} : memref<336xi8, #torq_hl<enc mem_space = lram>>
  torq_hl.load %code5 : memref<336xi8> to %c5 : memref<336xi8, #torq_hl<enc mem_space = lram>> {element_size_bytes = 336 : i64, input_strides_bytes = array<i64>, shape = array<i64>}
  %q5 = memref.alloc() {lram_address = 475136 : i64} : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  torq_hl.start_program %inv5 : !torq_hl.invocation<slice> args(%q5, %b, %w, %d : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>, memref<2xi32, #torq_hl<enc mem_space = lram>>, memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>, memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>) code(%c5 : memref<336xi8, #torq_hl<enc mem_space = lram>>) {arg_accesses = [2 : i32, 1 : i32, 1 : i32, 1 : i32]}
  torq_hl.wait_program %inv5 : !torq_hl.invocation<slice>
  memref.dealloc %q5 : memref<1x32x256xi16, #torq_hl<enc mem_space = lram>>
  memref.dealloc %c5 : memref<336xi8, #torq_hl<enc mem_space = lram>>
  memref.dealloc %b : memref<2xi32, #torq_hl<enc mem_space = lram>>
  memref.dealloc %w : memref<1x32x128xi8, #torq_hl<enc mem_space = lram>>
  memref.dealloc %d : memref<1x128x256xi8, #torq_hl<enc mem_space = lram>>
  return
}
