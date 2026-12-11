// Two adds in a row, compiled so the two dispatches end up in different LRAM
// descriptor slots: the predecessor frees slot 0x280 and the successor was
// compiled to enter slot 0x000. Cross-dispatch chaining must move the
// successor into the free slot, not fall back to two host round trips.
//
// The tests compile this model with --torq-nss-block-size=4 to force the
// mismatch, and the runs on Astra boards, emulated or not, pass
// --torq_chain_require so a silent fallback fails. The default tolerance
// holds, as in add-two-steps-1x64-bf16.mlir.
module {
  func.func @main(%a: tensor<1x64xbf16>) -> tensor<1x64xbf16> {
    %c1 = arith.constant dense<1.0> : tensor<1x64xbf16>
    %c2 = arith.constant dense<0.5> : tensor<1x64xbf16>
    %0 = "tosa.add"(%a, %c1) : (tensor<1x64xbf16>, tensor<1x64xbf16>) -> tensor<1x64xbf16>
    %1 = "tosa.add"(%0, %c2) : (tensor<1x64xbf16>, tensor<1x64xbf16>) -> tensor<1x64xbf16>
    return %1 : tensor<1x64xbf16>
  }
}
