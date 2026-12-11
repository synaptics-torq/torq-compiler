// RUN: echo '{"op_assignments":{"21:3":{"executor":"host"},"22:3":{"executor":"nss"}}}' > %t.json
// RUN: torq-compile %s -o %t.vmfb --torq-hw=SL2610 --torq-target-host-triple=native --torq-convert-dtypes --torq-executor-map=%t.json --mlir-disable-threading --mlir-print-ir-after=torq-executor-assignment 2>&1 | FileCheck %s

// Torch lowers ONNX softmax to several operations with one source location. The softmax
// raiser must retain its FP32 precision and executor after narrowing the next operation.
module {
  func.func @main(%x: !torch.vtensor<[1,8,4,16],f32>) -> !torch.vtensor<[1,8,4,16],f32> attributes {torch.onnx_meta.opset_version = 18 : si64} {
    %s = torch.operator "onnx.Softmax"(%x) {torch.onnx.axis = 3 : si64} : (!torch.vtensor<[1,8,4,16],f32>) -> !torch.vtensor<[1,8,4,16],f32> loc("model":21:3)
    %r = torch.operator "onnx.Mul"(%s, %x) : (!torch.vtensor<[1,8,4,16],f32>, !torch.vtensor<[1,8,4,16],f32>) -> !torch.vtensor<[1,8,4,16],f32> loc("model":22:3)
    return %r : !torch.vtensor<[1,8,4,16],f32>
  }
}

// CHECK: IR Dump After ExecutorAssignment
// CHECK: linalg.softmax {"torq-executor" = #torq_hl.executor<host>} dimension(3) ins({{.*}} : tensor<1x8x4x16xf32>)
// CHECK: arith.truncf {{.*}} : f32 to bf16
// CHECK: linalg.generic {{.*}} #torq_hl.executor<slice>
// CHECK: arith.mulf {{.*}} : bf16
