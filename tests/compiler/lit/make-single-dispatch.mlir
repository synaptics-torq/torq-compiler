// RUN: iree-opt --pass-pipeline="builtin.module(util.func(torq-make-single-dispatch))" --split-input-file --mlir-print-local-scope %s | FileCheck %s
// RUN: iree-opt --pass-pipeline="builtin.module(util.func(torq-make-single-dispatch,cse))" --split-input-file --mlir-print-local-scope %s | FileCheck %s --check-prefix=CSE

util.func @simple_test() -> tensor<10x20xf32> {
  %0 = tensor.empty() : tensor<10x20xf32>
  util.return %0 : tensor<10x20xf32>
}
// CHECK-LABEL: func public @simple_test() -> tensor<10x20xf32>
//  CHECK-NEXT:   %[[DISPATCH:.+]] = flow.dispatch.region
//       CHECK:     %[[EMPTY:.+]] = tensor.empty
//       CHECK:     flow.return %[[EMPTY]]
//       CHECK:   return %[[DISPATCH]]

// -----

// Generic test exercising some basic use case.
util.func public @conv_2d(%arg0: !hal.buffer_view, %arg1: !hal.buffer_view,
    %arg2: !hal.fence, %arg3: !hal.fence) -> !hal.buffer_view {
  %cst = arith.constant 0.000000e+00 : f32
  %0 = hal.tensor.import wait(%arg2) => %arg0 : !hal.buffer_view -> tensor<4x3x234x234xbf16>
  %1 = hal.tensor.import wait(%arg2) => %arg1 : !hal.buffer_view -> tensor<10x3x3x3xbf16>
  %2 = tensor.empty() : tensor<4x10x232x232xf32>
  %3 = linalg.fill ins(%cst : f32) outs(%2 : tensor<4x10x232x232xf32>) -> tensor<4x10x232x232xf32>
  %4 = linalg.conv_2d_nchw_fchw {dilations = dense<1> : vector<2xi64>, strides = dense<1> : vector<2xi64>} ins(%0, %1 : tensor<4x3x234x234xbf16>, tensor<10x3x3x3xbf16>) outs(%3 : tensor<4x10x232x232xf32>) -> tensor<4x10x232x232xf32>
  %5 = tensor.empty() : tensor<4x10x232x232xbf16>
  %6 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>,
                       affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>],
      iterator_types = ["parallel", "parallel", "parallel", "parallel"]}
      ins(%4 : tensor<4x10x232x232xf32>) outs(%5 : tensor<4x10x232x232xbf16>) {
  ^bb0(%in: f32, %out: bf16):
    %9 = arith.truncf %in : f32 to bf16
    linalg.yield %9 : bf16
  } -> tensor<4x10x232x232xbf16>
  %7 = hal.tensor.barrier join(%6 : tensor<4x10x232x232xbf16>) => %arg3 : !hal.fence
  %8 = hal.tensor.export %7 : tensor<4x10x232x232xbf16> -> !hal.buffer_view
  util.return %8 : !hal.buffer_view
}
// CHECK-LABEL: func public @conv_2d
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: !hal.buffer_view
//  CHECK-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: !hal.buffer_view
//  CHECK-SAME:     %[[ARG2:[a-zA-Z0-9]+]]: !hal.fence
//  CHECK-SAME:     %[[ARG3:[a-zA-Z0-9]+]]: !hal.fence
//   CHECK-DAG:   %[[CST:.+]] = arith.constant 0.0
//   CHECK-DAG:   %[[IMPORT0:.+]] = hal.tensor.import wait(%[[ARG2]]) => %[[ARG0]]
//   CHECK-DAG:   %[[IMPORT1:.+]] = hal.tensor.import wait(%[[ARG2]]) => %[[ARG1]]
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region
//       CHECK:     %[[EMPTY:.+]] = tensor.empty()
//       CHECK:     %[[FILL:.+]] = linalg.fill
//  CHECK-SAME:         ins(%[[CST]] :
//  CHECK-SAME:         outs(%[[EMPTY]] :
//       CHECK:     %[[CONV:.+]] = linalg.conv_2d_nchw_fchw
//  CHECK-SAME:         ins(%[[IMPORT0]], %[[IMPORT1]] :
//  CHECK-SAME:         outs(%[[FILL]] :
//       CHECK:     %[[TRUNC:.+]] = linalg.generic
//  CHECK-SAME:         ins(%[[CONV]] :
//       CHECK:     flow.return %[[TRUNC]]
//       CHECK:   %[[JOIN:.+]] = hal.tensor.barrier join(%[[DISPATCH]] :
//       CHECK:   %[[EXPORT:.+]] = hal.tensor.export %[[JOIN]]
//       CHECK:   util.return %[[EXPORT]]

// -----

// Check handling of interleaved ABI ops
util.func @interleaved_import(%arg0 : !hal.buffer_view, %arg1 : !hal.fence,
    %arg2 : !hal.buffer_view, %arg3 : !hal.fence,
    %arg4 : !hal.buffer_view, %arg5 : !hal.fence) -> (tensor<10xf32>, tensor<10xf32>) {
  %0 = hal.tensor.import wait(%arg1) => %arg0 : !hal.buffer_view -> tensor<10xf32>
  %1 = hal.tensor.import wait(%arg3) => %arg2 : !hal.buffer_view -> tensor<10xf32>
  %2 = tensor.empty() : tensor<10xf32>
  %3 = linalg.elementwise <add> ins(%0, %1 : tensor<10xf32>, tensor<10xf32>)
      outs(%2 : tensor<10xf32>) -> tensor<10xf32>
  %4 = hal.tensor.import wait(%arg5) => %arg4 : !hal.buffer_view -> tensor<10xf32>
  %5 = linalg.elementwise <add> ins(%3, %4 : tensor<10xf32>, tensor<10xf32>)
      outs(%2 : tensor<10xf32>) -> tensor<10xf32>
  util.return %3, %5 : tensor<10xf32>, tensor<10xf32>
}
// CHECK-LABEL: func public @interleaved_import(
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: !hal.buffer_view
//  CHECK-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: !hal.fence
//  CHECK-SAME:     %[[ARG2:[a-zA-Z0-9]+]]: !hal.buffer_view
//  CHECK-SAME:     %[[ARG3:[a-zA-Z0-9]+]]: !hal.fence
//  CHECK-SAME:     %[[ARG4:[a-zA-Z0-9]+]]: !hal.buffer_view
//  CHECK-SAME:     %[[ARG5:[a-zA-Z0-9]+]]: !hal.fence
//   CHECK-DAG:   %[[IMPORT0:.+]] = hal.tensor.import wait(%[[ARG1]]) => %[[ARG0]]
//   CHECK-DAG:   %[[IMPORT1:.+]] = hal.tensor.import wait(%[[ARG3]]) => %[[ARG2]]
//   CHECK-DAG:   %[[IMPORT2:.+]] = hal.tensor.import wait(%[[ARG5]]) => %[[ARG4]]
//       CHECK:   %[[DISPATCH:.+]]:2 = flow.dispatch.region
//       CHECK:     %[[EMPTY:.+]] = tensor.empty()
//       CHECK:     %[[ADD1:.+]] = linalg.elementwise <add> ins(%[[IMPORT0]], %[[IMPORT1]] :
//       CHECK:     %[[ADD2:.+]] = linalg.elementwise <add> ins(%[[ADD1]], %[[IMPORT2]] :
//       CHECK:     flow.return %[[ADD1]], %[[ADD2]]
//       CHECK:   return %[[DISPATCH]]#0, %[[DISPATCH]]#1

// -----

// Check handling of interleaved result ABI ops
util.func @interleaved_export(%arg0 : tensor<10xf32>, %arg1 : tensor<10xf32>,
    %arg2 : tensor<10xf32>, %arg3 : !hal.fence)
    -> (!hal.buffer_view, !hal.buffer_view) {
  %0 = tensor.empty() : tensor<10xf32>
  %1 = linalg.elementwise <add> ins(%arg0, %arg1 : tensor<10xf32>, tensor<10xf32>)
      outs(%0 : tensor<10xf32>) -> tensor<10xf32>
  %2 = hal.tensor.barrier join(%1 : tensor<10xf32>) => %arg3 : !hal.fence
  %3 = hal.tensor.export %2 : tensor<10xf32> -> !hal.buffer_view
  %4 = linalg.elementwise <add> ins(%arg2, %1 : tensor<10xf32>, tensor<10xf32>)
      outs(%0 : tensor<10xf32>) -> tensor<10xf32>
  %5 = hal.tensor.barrier join(%4 : tensor<10xf32>) => %arg3 : !hal.fence
  %6 = hal.tensor.export %5 : tensor<10xf32> -> !hal.buffer_view
  util.return %3, %6 : !hal.buffer_view, !hal.buffer_view
}
// CHECK-LABEL: func public @interleaved_export(
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<10xf32>
//  CHECK-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: tensor<10xf32>
//  CHECK-SAME:     %[[ARG2:[a-zA-Z0-9]+]]: tensor<10xf32>
//  CHECK-SAME:     %[[ARG3:[a-zA-Z0-9]+]]: !hal.fence
//       CHECK:   %[[DISPATCH:.+]]:2 = flow.dispatch.region
//       CHECK:     %[[EMPTY:.+]] = tensor.empty()
//       CHECK:     %[[ADD1:.+]] = linalg.elementwise <add> ins(%[[ARG0]], %[[ARG1]] :
//       CHECK:     %[[ADD2:.+]] = linalg.elementwise <add> ins(%[[ARG2]], %[[ADD1]] :
//       CHECK:     flow.return %[[ADD1]], %[[ADD2]]
//   CHECK-DAG:   %[[BARRIER0:.+]] = hal.tensor.barrier join(%[[DISPATCH]]#0 :
//   CHECK-DAG:   %[[EXPORT0:.+]] = hal.tensor.export %[[BARRIER0]]
//   CHECK-DAG:   %[[BARRIER1:.+]] = hal.tensor.barrier join(%[[DISPATCH]]#1 :
//   CHECK-DAG:   %[[EXPORT1:.+]] = hal.tensor.export %[[BARRIER1]]
//       CHECK:   return %[[EXPORT0]], %[[EXPORT1]]

// -----

// Check handling of values returned from dispatches used multiple times outside
// of it.
util.func @multi_use_return(%arg0 : tensor<10xf32>, %arg1 : tensor<10xf32>,
    %arg2 : tensor<10xf32>, %arg3 : !hal.fence)
    -> (!hal.buffer_view, !hal.buffer_view) {
  %0 = tensor.empty() : tensor<10xf32>
  %1 = linalg.elementwise <add> ins(%arg0, %arg1 : tensor<10xf32>, tensor<10xf32>)
      outs(%0 : tensor<10xf32>) -> tensor<10xf32>
  %2 = hal.tensor.barrier join(%1 : tensor<10xf32>) => %arg3 : !hal.fence
  %3 = hal.tensor.export %2 : tensor<10xf32> -> !hal.buffer_view
  %5 = hal.tensor.barrier join(%1 : tensor<10xf32>) => %arg3 : !hal.fence
  %6 = hal.tensor.export %5 : tensor<10xf32> -> !hal.buffer_view
  util.return %3, %6 : !hal.buffer_view, !hal.buffer_view
}
// CHECK-LABEL: func public @multi_use_return
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region
//       CHECK:   hal.tensor.barrier join(%[[DISPATCH]]
//       CHECK:   hal.tensor.barrier join(%[[DISPATCH]]

// -----

// A reshape of an input that only feeds the output stays outside, so a function
// that only reshapes gets no dispatch region.
util.func public @edge_reshape(%arg0: !hal.buffer_view) -> !hal.buffer_view {
  %0 = hal.tensor.import %arg0 : !hal.buffer_view -> tensor<2x3x4xf32>
  %1 = tensor.collapse_shape %0 [[0], [1, 2]] : tensor<2x3x4xf32> into tensor<2x12xf32>
  %2 = hal.tensor.export %1 : tensor<2x12xf32> -> !hal.buffer_view
  util.return %2 : !hal.buffer_view
}
// CHECK-LABEL: func public @edge_reshape
//  CHECK-NEXT:   %[[IMPORT:.+]] = hal.tensor.import
//  CHECK-NEXT:   %[[COLLAPSE:.+]] = tensor.collapse_shape %[[IMPORT]]
//  CHECK-NEXT:   %[[EXPORT:.+]] = hal.tensor.export %[[COLLAPSE]]
//  CHECK-NEXT:   util.return %[[EXPORT]]

// -----

// An edge reshape stays outside while the computation still forms one region.
util.func public @edge_reshape_with_compute(%arg0: tensor<2x3x4xf32>, %arg1: tensor<10xf32>)
    -> (tensor<2x12xf32>, tensor<10xf32>) {
  %0 = tensor.collapse_shape %arg0 [[0], [1, 2]] : tensor<2x3x4xf32> into tensor<2x12xf32>
  %1 = tensor.empty() : tensor<10xf32>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%arg1 : tensor<10xf32>) outs(%1 : tensor<10xf32>) {
  ^bb0(%in: f32, %out: f32):
    %3 = arith.negf %in : f32
    linalg.yield %3 : f32
  } -> tensor<10xf32>
  util.return %0, %2 : tensor<2x12xf32>, tensor<10xf32>
}
// CHECK-LABEL: func public @edge_reshape_with_compute
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<2x3x4xf32>
//       CHECK:   %[[COLLAPSE:.+]] = tensor.collapse_shape %[[ARG0]]
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region
//   CHECK-NOT:     tensor.collapse_shape
//       CHECK:     linalg.generic
//       CHECK:     flow.return
//       CHECK:   util.return %[[COLLAPSE]], %[[DISPATCH]]

// -----

// Reshapes that feed or read computed values stay inside the region.
util.func public @reshape_inside(%arg0: tensor<2x3x4xf32>) -> tensor<2x3x4xf32> {
  %0 = tensor.collapse_shape %arg0 [[0], [1, 2]] : tensor<2x3x4xf32> into tensor<2x12xf32>
  %1 = tensor.empty() : tensor<2x12xf32>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
      iterator_types = ["parallel", "parallel"]}
      ins(%0 : tensor<2x12xf32>) outs(%1 : tensor<2x12xf32>) {
  ^bb0(%in: f32, %out: f32):
    %4 = arith.negf %in : f32
    linalg.yield %4 : f32
  } -> tensor<2x12xf32>
  %3 = tensor.expand_shape %2 [[0], [1, 2]] output_shape [2, 3, 4] : tensor<2x12xf32> into tensor<2x3x4xf32>
  util.return %3 : tensor<2x3x4xf32>
}
// CHECK-LABEL: func public @reshape_inside
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region
//       CHECK:     tensor.collapse_shape
//       CHECK:     linalg.generic
//       CHECK:     %[[EXPAND:.+]] = tensor.expand_shape
//       CHECK:     flow.return %[[EXPAND]]
//       CHECK:   util.return %[[DISPATCH]]

// -----

// Dynamic dims of a result are computed before the dispatch region from the
// function arguments.
util.func public @dynamic_matmul_chain(%arg0: tensor<?x16xf32>,
    %arg1: tensor<16x32xf32>, %arg2: tensor<32x8xf32>) -> tensor<?x8xf32> {
  %c0 = arith.constant 0 : index
  %cst = arith.constant 0.0 : f32
  %d0 = tensor.dim %arg0, %c0 : tensor<?x16xf32>
  %0 = tensor.empty(%d0) : tensor<?x32xf32>
  %1 = linalg.fill ins(%cst : f32) outs(%0 : tensor<?x32xf32>) -> tensor<?x32xf32>
  %2 = linalg.matmul ins(%arg0, %arg1 : tensor<?x16xf32>, tensor<16x32xf32>)
      outs(%1 : tensor<?x32xf32>) -> tensor<?x32xf32>
  %3 = tensor.empty(%d0) : tensor<?x8xf32>
  %4 = linalg.fill ins(%cst : f32) outs(%3 : tensor<?x8xf32>) -> tensor<?x8xf32>
  %5 = linalg.matmul ins(%2, %arg2 : tensor<?x32xf32>, tensor<32x8xf32>)
      outs(%4 : tensor<?x8xf32>) -> tensor<?x8xf32>
  util.return %5 : tensor<?x8xf32>
}
// CHECK-LABEL: func public @dynamic_matmul_chain
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?x16xf32>
//       CHECK:   %[[DIM:.+]] = tensor.dim %[[ARG0]], %{{.+}}
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region -> (tensor<?x8xf32>{%[[DIM]]})
//       CHECK:     linalg.matmul
//       CHECK:     %[[MM:.+]] = linalg.matmul
//       CHECK:     flow.return %[[MM]]
//       CHECK:   util.return %[[DISPATCH]]

// -----

// A dim that a reshape inside the region derives from an input dim.
util.func public @dynamic_collapse(%arg0: tensor<?x4xf32>) -> tensor<?xf32> {
  %0 = tensor.collapse_shape %arg0 [[0, 1]] : tensor<?x4xf32> into tensor<?xf32>
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %0, %c0 : tensor<?xf32>
  %1 = tensor.empty(%d0) : tensor<?xf32>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%0 : tensor<?xf32>) outs(%1 : tensor<?xf32>) {
  ^bb0(%in: f32, %out: f32):
    %3 = arith.negf %in : f32
    linalg.yield %3 : f32
  } -> tensor<?xf32>
  util.return %2 : tensor<?xf32>
}
// CHECK-LABEL: func public @dynamic_collapse
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?x4xf32>
//       CHECK:   %[[DIM:.+]] = tensor.dim %[[ARG0]], %{{.+}}
//       CHECK:   %[[BARRIER:.+]] = util.optimization_barrier %[[DIM]]
//       CHECK:   %[[SIZE:.+]] = affine.apply affine_map<()[s0] -> (s0 * 4)>()[%[[BARRIER]]]
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region -> (tensor<?xf32>{%[[SIZE]]})
//       CHECK:     tensor.collapse_shape
//       CHECK:     %[[NEG:.+]] = linalg.generic
//       CHECK:     flow.return %[[NEG]]
//       CHECK:   util.return %[[DISPATCH]]

// -----

// A scalar used outside the region, here the dim of a dynamic result, is
// recomputed before the region instead of being returned from it.
util.func public @scalar_result(%arg0: tensor<?xf32>) -> (tensor<?xf32>, index) {
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %arg0, %c0 : tensor<?xf32>
  %0 = tensor.empty(%d0) : tensor<?xf32>
  %1 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<?xf32>) outs(%0 : tensor<?xf32>) {
  ^bb0(%in: f32, %out: f32):
    %3 = arith.negf %in : f32
    linalg.yield %3 : f32
  } -> tensor<?xf32>
  %2 = tensor.dim %1, %c0 : tensor<?xf32>
  util.return %1, %2 : tensor<?xf32>, index
}
// CHECK-LABEL: func public @scalar_result
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?xf32>
//   CHECK-DAG:   %[[DIM0:.+]] = tensor.dim %[[ARG0]], %{{.+}}
//   CHECK-DAG:   %[[DIM1:.+]] = tensor.dim %[[ARG0]], %{{.+}}
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region -> (tensor<?xf32>{%[[DIM1]]})
//       CHECK:     %[[NEG:.+]] = linalg.generic
//       CHECK:     flow.return %[[NEG]] :
//       CHECK:   util.return %[[DISPATCH]], %[[DIM0]]

// -----

// Shape arithmetic on a dim from inside the region moves into the region with
// it. The copy before the region reads the dim through a barrier, so CSE cannot
// replace the region's own arithmetic with it and the dispatch captures only
// the dim.
util.func public @dynamic_concat(%arg0: tensor<3xf32>, %arg1: tensor<?xf32>)
    -> tensor<?xf32> {
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %arg1, %c0 : tensor<?xf32>
  %size = affine.apply affine_map<()[s0] -> (s0 + 3)>()[%d0]
  %0 = tensor.empty(%size) : tensor<?xf32>
  %1 = tensor.insert_slice %arg0 into %0[0] [3] [1]
      : tensor<3xf32> into tensor<?xf32>
  %2 = tensor.insert_slice %arg1 into %1[3] [%d0] [1]
      : tensor<?xf32> into tensor<?xf32>
  util.return %2 : tensor<?xf32>
}
// CHECK-LABEL: func public @dynamic_concat
//  CHECK-SAME:     %[[ARG1:[a-zA-Z0-9]+]]: tensor<?xf32>
//       CHECK:   %[[DIM:.+]] = tensor.dim %[[ARG1]], %{{.+}}
//       CHECK:   %[[BARRIER:.+]] = util.optimization_barrier %[[DIM]]
//       CHECK:   %[[SIZE:.+]] = affine.apply affine_map<()[s0] -> (s0 + 3)>()[%[[BARRIER]]]
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region -> (tensor<?xf32>{%[[SIZE]]})
//       CHECK:     %[[INNER_DIM:.+]] = tensor.dim %[[ARG1]]
//       CHECK:     affine.apply affine_map<()[s0] -> (s0 + 3)>()[%[[INNER_DIM]]]
//       CHECK:     tensor.insert_slice
//       CHECK:     %[[INSERT:.+]] = tensor.insert_slice
//       CHECK:     flow.return %[[INSERT]]
//       CHECK:   util.return %[[DISPATCH]]

// After CSE the region still computes its size from the dim.
// CSE-LABEL: func public @dynamic_concat
//       CSE:   %[[DIM:.+]] = tensor.dim
//       CSE:   util.optimization_barrier %[[DIM]]
//       CSE:   flow.dispatch.region
//       CSE:     affine.apply affine_map<()[s0] -> (s0 + 3)>()[%[[DIM]]]

// -----

// A result dim through an elementwise op on tensors resolves to the dim of its
// operand.
util.func public @elementwise_dim(%arg0: tensor<?xf32>) -> tensor<?xbf16> {
  %0 = arith.truncf %arg0 : tensor<?xf32> to tensor<?xbf16>
  %c0 = arith.constant 0 : index
  %d0 = tensor.dim %0, %c0 : tensor<?xbf16>
  %1 = tensor.empty(%d0) : tensor<?xbf16>
  %2 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%0 : tensor<?xbf16>) outs(%1 : tensor<?xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    %3 = arith.negf %in : bf16
    linalg.yield %3 : bf16
  } -> tensor<?xbf16>
  util.return %2 : tensor<?xbf16>
}
// CHECK-LABEL: func public @elementwise_dim
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?xf32>
//       CHECK:   %[[DIM:.+]] = tensor.dim %[[ARG0]], %{{.+}}
//       CHECK:   %[[DISPATCH:.+]] = flow.dispatch.region -> (tensor<?xbf16>{%[[DIM]]})
//       CHECK:     arith.truncf
//       CHECK:     linalg.generic
//       CHECK:   util.return %[[DISPATCH]]

// -----

// Shape math in i32 on a tensor dim (as torch-mlir emits it) is rebuilt on
// index, so the size folds back to the dim.
util.func public @shape_math_i32(%arg0: tensor<?xf32>) -> tensor<?xf32> {
  %c0 = arith.constant 0 : index
  %c2 = arith.constant 2 : index
  %c2_i32 = arith.constant 2 : i32
  %d0 = tensor.dim %arg0, %c0 : tensor<?xf32>
  %0 = arith.addi %d0, %c2 : index
  %1 = arith.index_cast %0 : index to i32
  %2 = arith.subi %1, %c2_i32 : i32
  %3 = arith.index_cast %2 : i32 to index
  %4 = tensor.empty(%3) : tensor<?xf32>
  %5 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<?xf32>) outs(%4 : tensor<?xf32>) {
  ^bb0(%in: f32, %out: f32):
    %6 = arith.negf %in : f32
    linalg.yield %6 : f32
  } -> tensor<?xf32>
  util.return %5 : tensor<?xf32>
}
// CHECK-LABEL: func public @shape_math_i32
//  CHECK-SAME:     %[[ARG0:[a-zA-Z0-9]+]]: tensor<?xf32>
//       CHECK:   %[[DIM:.+]] = tensor.dim %[[ARG0]], %{{.+}}
//  CHECK-NEXT:   flow.dispatch.region -> (tensor<?xf32>{%[[DIM]]})
//   CHECK-NOT:     arith.index_cast
//       CHECK:     %[[INNER:.+]] = tensor.dim %[[ARG0]]
//       CHECK:     tensor.empty(%[[INNER]])

// -----

// The same i32 math on an index that is not a tensor dim is left alone.
util.func public @int_math_not_a_dim(%arg0: tensor<4xf32>, %arg1: index) -> (tensor<4xf32>, index) {
  %c2_i32 = arith.constant 2 : i32
  %0 = arith.index_cast %arg1 : index to i32
  %1 = arith.subi %0, %c2_i32 : i32
  %2 = arith.index_cast %1 : i32 to index
  %3 = tensor.empty() : tensor<4xf32>
  %4 = linalg.generic {
      indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
      iterator_types = ["parallel"]}
      ins(%arg0 : tensor<4xf32>) outs(%3 : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %5 = arith.negf %in : f32
    linalg.yield %5 : f32
  } -> tensor<4xf32>
  util.return %4, %2 : tensor<4xf32>, index
}
// CHECK-LABEL: func public @int_math_not_a_dim
//       CHECK:   arith.subi %{{.+}}, %{{.+}} : i32
//       CHECK:   arith.index_cast %{{.+}} : i32 to index
