// Per-channel symmetric (splat-0 zp) i8 DequantizeLinear + MatMul, activation
// first, as the importer emits it: matmul(x[M,K] bf16, dequant(wq[K,N] i8,
// scale[N])). End-to-end case for the weight-first cast-on-load rewrite:
// compiles for the torq (NSS-only) backend and matches the dequant-exact
// reference.
// Named "gemm", not "matmul": the "matmul"+"bf16" filename heuristic in
// tests/test_linalg_ops.py would route this single-input, constant-weight
// case to the two-input numpy matmul golden.
#id = affine_map<(d0, d1) -> (d0, d1)>
#col = affine_map<(d0, d1) -> (d1)>
module {
  func.func @main(%arg0: tensor<2x4xbf16>) -> tensor<2x3xbf16> {
    %wq = arith.constant dense<[[1, -2, 3], [4, 5, -6], [7, -8, 9], [0, 1, -1]]> : tensor<4x3xi8>
    %sc = arith.constant dense<[1.000000e-02, 2.000000e-02, 3.000000e-02]> : tensor<3xbf16>
    %zp = arith.constant dense<0> : tensor<3xi8>
    %e = tensor.empty() : tensor<4x3xbf16>
    %dq = linalg.generic {indexing_maps = [#id, #col, #col, #id], iterator_types = ["parallel", "parallel"]} ins(%wq, %sc, %zp : tensor<4x3xi8>, tensor<3xbf16>, tensor<3xi8>) outs(%e : tensor<4x3xbf16>) {
    ^bb0(%w: i8, %s: bf16, %z: i8, %init: bf16):
      %we = arith.extsi %w : i8 to i32
      %ze = arith.extsi %z : i8 to i32
      %sd = arith.subi %we, %ze : i32
      %f = arith.sitofp %sd : i32 to bf16
      %m = arith.mulf %f, %s : bf16
      linalg.yield %m : bf16
    } -> tensor<4x3xbf16>
    %i = tensor.empty() : tensor<2x3xbf16>
    %y = linalg.matmul ins(%arg0, %dq : tensor<2x4xbf16>, tensor<4x3xbf16>) outs(%i : tensor<2x3xbf16>) -> tensor<2x3xbf16>
    return %y : tensor<2x3xbf16>
  }
}
