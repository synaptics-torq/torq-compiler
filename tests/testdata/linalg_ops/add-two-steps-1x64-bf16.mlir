// Two adds in a row with constant addends. They stay two separate compute
// dispatches, adjacent in the command buffer (only the input and the output
// copies surround them), so the deferred command buffer has a boundary it can
// try to chain. Fusion would merge them into one dispatch.
//
// The intermediate is rounded to bf16 between the two dispatches while the
// LLVM-CPU reference may keep a wider intermediate, so allow a bf16 ulp.
// TORQ_FP_MAX_TOL: 0.5
module {
  func.func @main(%a: tensor<1x64xbf16>) -> tensor<1x64xbf16> {
    %c1 = arith.constant dense<1.0> : tensor<1x64xbf16>
    %c2 = arith.constant dense<0.5> : tensor<1x64xbf16>
    %0 = "tosa.add"(%a, %c1) : (tensor<1x64xbf16>, tensor<1x64xbf16>) -> tensor<1x64xbf16>
    %1 = "tosa.add"(%0, %c2) : (tensor<1x64xbf16>, tensor<1x64xbf16>) -> tensor<1x64xbf16>
    return %1 : tensor<1x64xbf16>
  }
}
