// A select operation with broadcasting on inner dimension of the condition tensor
// and a 16-element block vector broadcast over the other dims, so the two inputs of the kernel
// have different strides
module attributes {tf_saved_model.semantics} {
  func.func @main() -> tensor<1x4x16x16xbf16> {
    %cond = arith.constant dense<
      [[[[true], [false], [false], [true], [true], [true], [false], [true], [true], [true]
      , [true], [true], [false], [true], [false], [true]]]]
    > : tensor<1x1x16x1xi1>
    %keep = arith.constant dense<0.5> : tensor<1x1x16x16xbf16>
    %block = arith.constant dense<-2.0> : tensor<16xbf16>
    %e = tensor.empty() : tensor<1x4x16x16xbf16>
    %r = "linalg.generic"(%cond, %keep, %block, %e) <{indexing_maps = [
      affine_map<(d0, d1, d2, d3) -> (d0, 0, d2, 0)>,
      affine_map<(d0, d1, d2, d3) -> (d0, 0, d2, d3)>,
      affine_map<(d0, d1, d2, d3) -> (d2)>,
      affine_map<(d0, d1, d2, d3) -> (d0, d1, d2, d3)>
    ], iterator_types = [#linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>, #linalg.iterator_type<parallel>], operandSegmentSizes = array<i32: 3, 1>}> ({
    ^bb0(%x: i1, %y: bf16, %z: bf16, %w: bf16):
      %s = "arith.select"(%x, %y, %z) : (i1, bf16, bf16) -> bf16
      "linalg.yield"(%s) : (bf16) -> ()
    }) : (tensor<1x1x16x1xi1>, tensor<1x1x16x16xbf16>, tensor<16xbf16>, tensor<1x4x16x16xbf16>) -> tensor<1x4x16x16xbf16>
    return %r : tensor<1x4x16x16xbf16>
  }
}
