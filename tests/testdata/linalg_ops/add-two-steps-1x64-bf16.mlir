// Two adds in a row with constant addends. They stay two separate compute
// dispatches, adjacent in the command buffer (only the input and the output
// copies surround them), so the deferred command buffer has a boundary it can
// try to chain. Fusion would merge them into one dispatch.
//
// The intermediate is rounded to bf16 between the two dispatches, while the
// LLVM-CPU reference may round once: over every finite bf16 input that differs
// by at most 0.008 in relative terms (0.004 with round to nearest even), so the
// default tolerance holds. A skipped second add (x + 1) fails it for |x| below
// about 24, which covers most of the default input range (-40, 40).
module {
  func.func @main(%a: tensor<1x64xbf16>) -> tensor<1x64xbf16> {
    %c1 = arith.constant dense<1.0> : tensor<1x64xbf16>
    %c2 = arith.constant dense<0.5> : tensor<1x64xbf16>
    %0 = "tosa.add"(%a, %c1) : (tensor<1x64xbf16>, tensor<1x64xbf16>) -> tensor<1x64xbf16>
    %1 = "tosa.add"(%0, %c2) : (tensor<1x64xbf16>, tensor<1x64xbf16>) -> tensor<1x64xbf16>
    return %1 : tensor<1x64xbf16>
  }
}
