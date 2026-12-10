// Rows read at an offset loaded from a tensor<1xi32> argument: one step of the offset is a
// whole row, 64 elements.
module {
  func.func @main(%input: tensor<64x64xbf16>, %off_tensor: tensor<1xi32>) -> tensor<32x64xbf16> {
    %c0 = arith.constant 0 : index
    %off_i32 = tensor.extract %off_tensor[%c0] : tensor<1xi32>
    %off = arith.index_cast %off_i32 : i32 to index
    %s = tensor.extract_slice %input[%off, 0] [32, 64] [1, 1] : tensor<64x64xbf16> to tensor<32x64xbf16>
    %e = tensor.empty() : tensor<32x64xbf16>
    %r = linalg.generic {
        indexing_maps = [affine_map<(d0, d1) -> (d0, d1)>, affine_map<(d0, d1) -> (d0, d1)>],
        iterator_types = ["parallel", "parallel"]
    } ins(%s : tensor<32x64xbf16>) outs(%e : tensor<32x64xbf16>) {
    ^bb0(%in: bf16, %out: bf16):
      %m = arith.mulf %in, %in : bf16
      linalg.yield %m : bf16
    } -> tensor<32x64xbf16>
    return %r : tensor<32x64xbf16>
  }
}
