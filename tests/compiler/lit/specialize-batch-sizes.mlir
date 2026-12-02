// RUN: iree-opt %s --torq-batch-sizes=1,4 --split-input-file --verify-diagnostics \
// RUN:   --pass-pipeline="builtin.module(hal.executable(hal.executable.variant(torq-annotate-batch-sizes,iree-codegen-specialize-exports,builtin.module(canonicalize,cse),torq-finalize-batch-sizes,builtin.module(canonicalize))))" \
// RUN:   | FileCheck %s

#target = #hal.executable.target<"torq", "torq-fb">
#layout = #hal.pipeline.layout<constants = 1, bindings = [
  #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
  #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>

// One export per size, each fully static, and a fallback that fails the call
// in host code.
hal.executable private @matmul_exe {
  hal.executable.variant public @torq_fb target(#target) {
    hal.executable.export public @matmul ordinal(0) layout(#layout) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @matmul() {
        %c0 = arith.constant 0 : index
        %cst = arith.constant 0.000000e+00 : f32
        %w = arith.constant dense<1.000000e+00> : tensor<64x32xf32>
        %0 = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = iree_tensor_ext.dispatch.workload.ordinal %1, 0 : index
        %3 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x64xf32>>{%2}
        %4 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x32xf32>>{%2}
        %5 = iree_tensor_ext.dispatch.tensor.load %3, offsets = [0, 0], sizes = [%2, 64], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x64xf32>>{%2} -> tensor<?x64xf32>
        %6 = tensor.empty(%2) : tensor<?x32xf32>
        %7 = linalg.fill ins(%cst : f32) outs(%6 : tensor<?x32xf32>) -> tensor<?x32xf32>
        %8 = linalg.matmul ins(%5, %w : tensor<?x64xf32>, tensor<64x32xf32>) outs(%7 : tensor<?x32xf32>) -> tensor<?x32xf32>
        iree_tensor_ext.dispatch.tensor.store %8, %4, offsets = [0, 0], sizes = [%2, 32], strides = [1, 1] : tensor<?x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x32xf32>>{%2}
        return
      }
    }
  }
}
// CHECK-LABEL: hal.executable private @matmul_exe
//       CHECK:   hal.executable.export public @matmul ordinal(0)
//       CHECK:   } fallback(@matmul_0)
//       CHECK:   hal.executable.export public @matmul_0 ordinal(1)
//       CHECK:   } fallback(@matmul_0_1)
//       CHECK:   hal.executable.export public @matmul_0_1 ordinal(2)
//       CHECK:     util.status.check_ok %{{.+}}, "dynamic dim of 'matmul' is not one of the compiled sizes (--torq-batch-sizes=1,4)"
//       CHECK:   func.func @matmul()
//       CHECK:     !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x64xf32>>
//       CHECK:     !iree_tensor_ext.dispatch.tensor<writeonly:tensor<1x32xf32>>
//       CHECK:     linalg.matmul {{.*}} -> tensor<1x32xf32>
//       CHECK:   func.func @matmul_0()
//       CHECK:     !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x64xf32>>
//       CHECK:     !iree_tensor_ext.dispatch.tensor<writeonly:tensor<4x32xf32>>
//       CHECK:   func.func @matmul_0_1() {
//  CHECK-NEXT:     return

// -----

#target = #hal.executable.target<"torq", "torq-fb">
#layout = #hal.pipeline.layout<constants = 2, bindings = [
  #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
  #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>

// The output has S + 2 rows and its own workload ordinal. The stored value is
// static once S is pinned, so the output binding takes its shape.
hal.executable private @pad_rows_exe {
  hal.executable.variant public @torq_fb target(#target) {
    hal.executable.export public @pad_rows ordinal(0) layout(#layout) count(%arg0: !hal.device, %arg1: index, %arg2: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @pad_rows() {
        %c0 = arith.constant 0 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(#layout) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %s = iree_tensor_ext.dispatch.workload.ordinal %2, 0 : index
        %t = iree_tensor_ext.dispatch.workload.ordinal %3, 1 : index
        %4 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x16xf32>>{%s}
        %5 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x16xf32>>{%t}
        %6 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [%s, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x16xf32>>{%s} -> tensor<?x16xf32>
        %7 = tensor.empty(%s) : tensor<?x16xf32>
        %8 = linalg.generic {indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>], iterator_types = ["parallel", "parallel"]}
            ins(%6 : tensor<?x16xf32>) outs(%7 : tensor<?x16xf32>) {
        ^bb0(%in: f32, %out: f32):
          %n = arith.negf %in : f32
          linalg.yield %n : f32
        } -> tensor<?x16xf32>
        %rows = affine.apply affine_map<()[s0] -> (s0 + 2)>()[%s]
        %9 = tensor.empty(%rows) : tensor<?x16xf32>
        %10 = linalg.fill ins(%cst : f32) outs(%9 : tensor<?x16xf32>) -> tensor<?x16xf32>
        %11 = tensor.insert_slice %8 into %10[2, 0] [%s, 16] [1, 1] : tensor<?x16xf32> into tensor<?x16xf32>
        iree_tensor_ext.dispatch.tensor.store %11, %5, offsets = [0, 0], sizes = [%t, 16], strides = [1, 1] : tensor<?x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x16xf32>>{%t}
        return
      }
    }
  }
}
// CHECK-LABEL: hal.executable private @pad_rows_exe
//       CHECK:   func.func @pad_rows()
//       CHECK:     !iree_tensor_ext.dispatch.tensor<readonly:tensor<1x16xf32>>
//       CHECK:     !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x16xf32>>
//       CHECK:   func.func @pad_rows_0()
//       CHECK:     !iree_tensor_ext.dispatch.tensor<readonly:tensor<4x16xf32>>
//       CHECK:     !iree_tensor_ext.dispatch.tensor<writeonly:tensor<6x16xf32>>

// -----

#target = #hal.executable.target<"torq", "torq-fb">
#layout = #hal.pipeline.layout<constants = 2, bindings = [
  #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
  #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
  #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>

// Two inputs with their own dynamic sizes: only one dynamic dim is supported.
hal.executable private @two_inputs_exe {
  hal.executable.variant public @torq_fb target(#target) {
    hal.executable.export public @two_inputs ordinal(0) layout(#layout) count(%arg0: !hal.device, %arg1: index, %arg2: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      // expected-error @+1 {{dispatch inputs have 2 dynamic sizes}}
      func.func @two_inputs() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(#layout) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %s = iree_tensor_ext.dispatch.workload.ordinal %2, 0 : index
        %t = iree_tensor_ext.dispatch.workload.ordinal %3, 1 : index
        %4 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xf32>>{%s}
        %5 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xf32>>{%t}
        %6 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xf32>>{%s}
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0], sizes = [%s], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xf32>>{%s} -> tensor<?xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0], sizes = [%t], strides = [1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?xf32>>{%t} -> tensor<?xf32>
        iree_tensor_ext.dispatch.tensor.store %7, %6, offsets = [0], sizes = [%s], strides = [1] : tensor<?xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?xf32>>{%s}
        return
      }
    }
  }
}

// -----

#target = #hal.executable.target<"torq", "torq-fb">
#layout = #hal.pipeline.layout<constants = 2, bindings = [
  #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
  #hal.pipeline.binding<storage_buffer, "ReadOnly|Indirect">,
  #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>

// No op of the dispatch takes its dynamic dim from a load, so the batched
// dim is pinned through a dead fill on the input. The concat takes the static
// input once its cast is folded and the whole export becomes static.
hal.executable private @concat_exe {
  hal.executable.variant public @torq_fb target(#target) {
    hal.executable.export public @concat_state ordinal(0) layout(#layout) count(%arg0: !hal.device, %arg1: index, %arg2: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1, %arg2)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @concat_state() {
        %c0 = arith.constant 0 : index
        %0 = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %1 = hal.interface.constant.load layout(#layout) ordinal(1) : i32
        %2 = arith.index_castui %0 : i32 to index
        %3 = arith.index_castui %1 : i32 to index
        %s = iree_tensor_ext.dispatch.workload.ordinal %2, 0 : index
        %t = iree_tensor_ext.dispatch.workload.ordinal %3, 1 : index
        %4 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x16xf32>>
        %5 = hal.interface.binding.subspan layout(#layout) binding(1) alignment(64) offset(%c0) flags("ReadOnly|Indirect") : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x16xf32>>{%s}
        %6 = hal.interface.binding.subspan layout(#layout) binding(2) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x16xf32>>{%t}
        %7 = iree_tensor_ext.dispatch.tensor.load %4, offsets = [0, 0], sizes = [2, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<2x16xf32>> -> tensor<2x16xf32>
        %8 = iree_tensor_ext.dispatch.tensor.load %5, offsets = [0, 0], sizes = [%s, 16], strides = [1, 1] : !iree_tensor_ext.dispatch.tensor<readonly:tensor<?x16xf32>>{%s} -> tensor<?x16xf32>
        %9 = tensor.concat dim(0) %7, %8 : (tensor<2x16xf32>, tensor<?x16xf32>) -> tensor<?x16xf32>
        iree_tensor_ext.dispatch.tensor.store %9, %6, offsets = [0, 0], sizes = [%t, 16], strides = [1, 1] : tensor<?x16xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x16xf32>>{%t}
        return
      }
    }
  }
}
// CHECK-LABEL: hal.executable private @concat_exe
//       CHECK:   func.func @concat_state()
//       CHECK:     !iree_tensor_ext.dispatch.tensor<writeonly:tensor<3x16xf32>>
//       CHECK:     tensor.concat {{.*}} -> tensor<3x16xf32>
//   CHECK-NOT:     linalg.fill
//       CHECK:   func.func @concat_state_0()
//       CHECK:     tensor.concat {{.*}} -> tensor<6x16xf32>

// -----

#target = #hal.executable.target<"torq", "torq-fb">
#layout = #hal.pipeline.layout<constants = 1, bindings = [
  #hal.pipeline.binding<storage_buffer, Indirect>], flags = Indirect>

// No input is sized by a dynamic dim, so the dispatch is not specialized and
// its dynamic output is left as is.
hal.executable private @fill_exe {
  hal.executable.variant public @torq_fb target(#target) {
    hal.executable.export public @fill_rows ordinal(0) layout(#layout) count(%arg0: !hal.device, %arg1: index) -> (index, index, index) {
      %x, %y, %z = iree_tensor_ext.dispatch.workgroup_count_from_slice(%arg1)
      hal.return %x, %y, %z : index, index, index
    }
    builtin.module {
      func.func @fill_rows() {
        %c0 = arith.constant 0 : index
        %cst = arith.constant 0.000000e+00 : f32
        %0 = hal.interface.constant.load layout(#layout) ordinal(0) : i32
        %1 = arith.index_castui %0 : i32 to index
        %2 = iree_tensor_ext.dispatch.workload.ordinal %1, 0 : index
        %3 = hal.interface.binding.subspan layout(#layout) binding(0) alignment(64) offset(%c0) flags(Indirect) : !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x32xf32>>{%2}
        %4 = tensor.empty(%2) : tensor<?x32xf32>
        %5 = linalg.fill ins(%cst : f32) outs(%4 : tensor<?x32xf32>) -> tensor<?x32xf32>
        iree_tensor_ext.dispatch.tensor.store %5, %3, offsets = [0, 0], sizes = [%2, 32], strides = [1, 1] : tensor<?x32xf32> -> !iree_tensor_ext.dispatch.tensor<writeonly:tensor<?x32xf32>>{%2}
        return
      }
    }
  }
}

// CHECK-LABEL: hal.executable private @fill_exe
//   CHECK-NOT:   hal.executable.export public @fill_rows_0
//       CHECK:   func.func @fill_rows()
//       CHECK:     linalg.fill {{.*}} -> tensor<?x32xf32>
