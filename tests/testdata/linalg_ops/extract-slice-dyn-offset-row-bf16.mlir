// One row read at an offset loaded from a tensor<1xi32> argument, with the row dimension
// dropped: the slice has no first dimension of its own, and one step of the offset is still
// a whole row of the source, 64 elements.
module {
  func.func @main(%input: tensor<64x64xbf16>, %off_tensor: tensor<1xi32>) -> tensor<64xbf16> {
    %c0 = arith.constant 0 : index
    %off_i32 = tensor.extract %off_tensor[%c0] : tensor<1xi32>
    %off = arith.index_cast %off_i32 : i32 to index
    %s = tensor.extract_slice %input[%off, 0] [1, 64] [1, 1] : tensor<64x64xbf16> to tensor<64xbf16>
    %e = tensor.empty() : tensor<64xbf16>
    %r = linalg.generic {
        indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>],
        iterator_types = ["parallel"]
    } ins(%s : tensor<64xbf16>) outs(%e : tensor<64xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      %m = arith.mulf %in, %in : bf16
      linalg.yield %m : bf16
    } -> tensor<64xbf16>
    return %r : tensor<64xbf16>
  }
}
