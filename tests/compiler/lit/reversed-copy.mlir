// RUN: iree-opt %s --split-input-file --mlir-print-local-scope --pass-pipeline="builtin.module(func.func(torq-optimize-linalg-for-torq))" | FileCheck %s

// The left side of a reflect pad of 3: columns 3, 2 and 1 of the input, in that order. The
// reversed copy becomes one single-column copy per position.
// CHECK-LABEL: func.func @reversed_copy_3
// CHECK-SAME:    (%[[IN:.+]]: tensor<1x32x8xbf16>)
// CHECK-NOT:     linalg.generic
// CHECK:         %[[SRC:.+]] = tensor.extract_slice %[[IN]][0, 0, 1] [1, 32, 3] [1, 1, 1]
// CHECK:         %[[EMPTY:.+]] = tensor.empty() : tensor<1x32x3xbf16>
// CHECK:         %[[C2:.+]] = tensor.extract_slice %[[SRC]][0, 0, 2] [1, 32, 1] [1, 1, 1]
// CHECK:         %[[I0:.+]] = tensor.insert_slice %[[C2]] into %[[EMPTY]][0, 0, 0] [1, 32, 1] [1, 1, 1]
// CHECK:         %[[C1:.+]] = tensor.extract_slice %[[SRC]][0, 0, 1] [1, 32, 1] [1, 1, 1]
// CHECK:         %[[I1:.+]] = tensor.insert_slice %[[C1]] into %[[I0]][0, 0, 1] [1, 32, 1] [1, 1, 1]
// CHECK:         %[[C0:.+]] = tensor.extract_slice %[[SRC]][0, 0, 0] [1, 32, 1] [1, 1, 1]
// CHECK:         %[[I2:.+]] = tensor.insert_slice %[[C0]] into %[[I1]][0, 0, 2] [1, 32, 1] [1, 1, 1]
// CHECK:         return %[[I2]]
func.func @reversed_copy_3(%arg0: tensor<1x32x8xbf16>) -> tensor<1x32x3xbf16> {
  %src = tensor.extract_slice %arg0[0, 0, 1] [1, 32, 3] [1, 1, 1] : tensor<1x32x8xbf16> to tensor<1x32x3xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, -d2 + 2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%src : tensor<1x32x3xbf16>) outs(%src : tensor<1x32x3xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    linalg.yield %in : bf16
  } -> tensor<1x32x3xbf16>
  return %0 : tensor<1x32x3xbf16>
}

// -----

// A reflect pad of 1 reverses a single column: the copy folds away.
// CHECK-LABEL: func.func @reversed_copy_1
// CHECK-SAME:    (%[[IN:.+]]: tensor<1x64x8xi8>)
// CHECK-NOT:     linalg.generic
// CHECK:         %[[SRC:.+]] = tensor.extract_slice %[[IN]][0, 0, 1] [1, 64, 1] [1, 1, 1]
// CHECK-NEXT:    return %[[SRC]]
func.func @reversed_copy_1(%arg0: tensor<1x64x8xi8>) -> tensor<1x64x1xi8> {
  %src = tensor.extract_slice %arg0[0, 0, 1] [1, 64, 1] [1, 1, 1] : tensor<1x64x8xi8> to tensor<1x64x1xi8>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, -d2)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%src : tensor<1x64x1xi8>) outs(%src : tensor<1x64x1xi8>) {
  ^bb0(%in: i8, %out: i8):
    linalg.yield %in : i8
  } -> tensor<1x64x1xi8>
  return %0 : tensor<1x64x1xi8>
}

// -----

// Left as is: the copy reverses part of a wider input (columns 3, 2 and 1 of 4).
// CHECK-LABEL: func.func @shifted_reversed_copy
// CHECK:         linalg.generic
func.func @shifted_reversed_copy(%arg0: tensor<1x8x4xbf16>) -> tensor<1x8x3xbf16> {
  %empty = tensor.empty() : tensor<1x8x3xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, -d2 + 3)>, affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} ins(%arg0 : tensor<1x8x4xbf16>) outs(%empty : tensor<1x8x3xbf16>) {
  ^bb0(%in: bf16, %out: bf16):
    linalg.yield %in : bf16
  } -> tensor<1x8x3xbf16>
  return %0 : tensor<1x8x3xbf16>
}

// -----

// The left side of a reflect pad of 3, as torch-mlir lowers it since llvm/torch-mlir#4822: the
// copy reads columns 3, 2 and 1 of the whole input with tensor.extract. Here the input lost its
// unit dimension, as in a dispatch. One single-column copy per position.
// CHECK-LABEL: func.func @reversed_extract_3
// CHECK-SAME:    (%[[IN:.+]]: tensor<32x8xbf16>)
// CHECK-NOT:     linalg.generic
// CHECK:         %[[EMPTY:.+]] = tensor.empty() : tensor<1x32x3xbf16>
// CHECK:         %[[C3:.+]] = tensor.extract_slice %[[IN]][0, 3] [32, 1] [1, 1]
// CHECK:         %[[I0:.+]] = tensor.insert_slice %[[C3]] into %[[EMPTY]][0, 0, 0] [1, 32, 1] [1, 1, 1]
// CHECK:         %[[C2:.+]] = tensor.extract_slice %[[IN]][0, 2] [32, 1] [1, 1]
// CHECK:         %[[I1:.+]] = tensor.insert_slice %[[C2]] into %[[I0]][0, 0, 1] [1, 32, 1] [1, 1, 1]
// CHECK:         %[[C1:.+]] = tensor.extract_slice %[[IN]][0, 1] [32, 1] [1, 1]
// CHECK:         %[[I2:.+]] = tensor.insert_slice %[[C1]] into %[[I1]][0, 0, 2] [1, 32, 1] [1, 1, 1]
// CHECK:         return %[[I2]]
func.func @reversed_extract_3(%arg0: tensor<32x8xbf16>) -> tensor<1x32x3xbf16> {
  %c1 = arith.constant 1 : index
  %c2 = arith.constant 2 : index
  %empty = tensor.empty() : tensor<1x32x3xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} outs(%empty : tensor<1x32x3xbf16>) {
  ^bb0(%out: bf16):
    %i1 = linalg.index 1 : index
    %i2 = linalg.index 2 : index
    %reflected = arith.subi %c2, %i2 : index
    %column = arith.addi %c1, %reflected : index
    %value = tensor.extract %arg0[%i1, %column] : tensor<32x8xbf16>
    linalg.yield %value : bf16
  } -> tensor<1x32x3xbf16>
  return %0 : tensor<1x32x3xbf16>
}

// -----

// A side of 1 reads one column, at a constant index: one slice, reshaped to the result.
// CHECK-LABEL: func.func @reversed_extract_1
// CHECK-SAME:    (%[[IN:.+]]: tensor<32x64xi8>)
// CHECK-NOT:     linalg.generic
// CHECK:         %[[COLUMN:.+]] = tensor.extract_slice %[[IN]][0, 62] [32, 1] [1, 1]
// CHECK:         %[[RESULT:.+]] = tensor.expand_shape %[[COLUMN]] {{\[\[}}0, 1], [2]] output_shape [1, 32, 1]
// CHECK:         return %[[RESULT]]
func.func @reversed_extract_1(%arg0: tensor<32x64xi8>) -> tensor<1x32x1xi8> {
  %c62 = arith.constant 62 : index
  %empty = tensor.empty() : tensor<1x32x1xi8>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} outs(%empty : tensor<1x32x1xi8>) {
  ^bb0(%out: i8):
    %i1 = linalg.index 1 : index
    %value = tensor.extract %arg0[%i1, %c62] : tensor<32x64xi8>
    linalg.yield %value : i8
  } -> tensor<1x32x1xi8>
  return %0 : tensor<1x32x1xi8>
}

// -----

// Left as is: column 8 - d2 is past the end of the input for d2 = 0.
// CHECK-LABEL: func.func @reversed_extract_out_of_bounds
// CHECK:         linalg.generic
func.func @reversed_extract_out_of_bounds(%arg0: tensor<32x8xbf16>) -> tensor<1x32x3xbf16> {
  %c8 = arith.constant 8 : index
  %empty = tensor.empty() : tensor<1x32x3xbf16>
  %0 = linalg.generic {indexing_maps = [affine_map<(d0, d1, d2) -> (d0, d1, d2)>], iterator_types = ["parallel", "parallel", "parallel"]} outs(%empty : tensor<1x32x3xbf16>) {
  ^bb0(%out: bf16):
    %i1 = linalg.index 1 : index
    %i2 = linalg.index 2 : index
    %column = arith.subi %c8, %i2 : index
    %value = tensor.extract %arg0[%i1, %column] : tensor<32x8xbf16>
    linalg.yield %value : bf16
  } -> tensor<1x32x3xbf16>
  return %0 : tensor<1x32x3xbf16>
}
