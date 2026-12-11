// RUN: echo '{"op_assignments":{"20:5":{"executor":"css"},"21:5":{"executor":"host"},"22:5":{"executor":"nss"},"99:5":{"executor":"host"}}}' > %t.json
// RUN: iree-opt %s --torq-executor-map=%t.json --pass-pipeline="builtin.module(torq-convert-all-dtypes)" | FileCheck %s
// RUN: iree-opt %s --torq-executor-map=%t.json --pass-pipeline="builtin.module(torq-convert-all-dtypes)" -o /dev/null 2>&1 | FileCheck %s --check-prefix=DIAG
// RUN: iree-opt %s --torq-executor-map=%t.json --torq-convert-io-dtype --pass-pipeline="builtin.module(torq-convert-all-dtypes)" | FileCheck %s --check-prefix=CONVERTED-IO

#id = affine_map<(d0) -> (d0)>
func.func @mixed(%arg: tensor<4xf32>, %int: tensor<4xi64>) -> (tensor<4xf32>, tensor<4xi64>, tensor<4xf32>, tensor<4xi64>) {
  %weight = arith.constant dense<1.00390625> : tensor<4xf32>
  %large = arith.constant dense<9223372036854775807> : tensor<4xi64>
  %fe = tensor.empty() : tensor<4xf32>
  %ie = tensor.empty() : tensor<4xi64>
  %f = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]} ins(%arg, %weight : tensor<4xf32>, tensor<4xf32>) outs(%fe : tensor<4xf32>) {
  ^bb0(%input: f32, %bias: f32, %out: f32):
    %sum = arith.addf %input, %bias : f32
    linalg.yield %sum : f32
  } -> tensor<4xf32> loc("model":20:5)
  %i = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]} ins(%int, %large : tensor<4xi64>, tensor<4xi64>) outs(%ie : tensor<4xi64>) {
  ^bb0(%input: i64, %bias: i64, %out: i64):
    %sum = arith.addi %input, %bias : i64
    linalg.yield %sum : i64
  } -> tensor<4xi64> loc("model":21:5)
  %lowf = arith.addf %f, %weight : tensor<4xf32> loc("model":22:5)
  %lowi = arith.subi %large, %i : tensor<4xi64>
  return %f, %i, %lowf, %lowi : tensor<4xf32>, tensor<4xi64>, tensor<4xf32>, tensor<4xi64>
}

// DIAG-DAG: remark: preserving original dtypes at CSS/Host locations 20:5, 21:5
// DIAG-DAG: warning: CSS/Host executor map locations unmatched before dtype conversion: 99:5
// CHECK: func.func @mixed(%[[ARG:.*]]: tensor<4xf32>, %[[INT:.*]]: tensor<4xi64>)
// CHECK-DAG: %[[WIDE_F:.*]] = arith.constant dense<1.00390625> : tensor<4xf32>
// CHECK-DAG: %[[LOW_F:.*]] = arith.constant dense<1.000000e+00> : tensor<4xbf16>
// CHECK-DAG: %[[WIDE_I:.*]] = arith.constant dense<9223372036854775807> : tensor<4xi64>
// CHECK-DAG: %[[LOW_I:.*]] = arith.constant dense<2147483647> : tensor<4xi32>
// CHECK: %[[F:.*]] = linalg.generic {{.*}} ins(%[[ARG]], %[[WIDE_F]] : tensor<4xf32>, tensor<4xf32>)
// CHECK: arith.addf {{.*}} : f32
// A value that a kept op computes saturates when it is narrowed for a converted op.
// CHECK: %[[TO_BF16:.*]] = arith.truncf %[[F]] : tensor<4xf32> to tensor<4xbf16>
// CHECK-DAG: %[[MAX_F:.*]] = arith.constant dense<3.389530e+38> : tensor<4xbf16>
// CHECK-DAG: %[[MIN_F:.*]] = arith.constant dense<-3.389530e+38> : tensor<4xbf16>
// CHECK: %[[UPPER_F:.*]] = arith.minimumf %[[TO_BF16]], %[[MAX_F]] : tensor<4xbf16>
// CHECK: %[[SAT_F:.*]] = arith.maximumf %[[UPPER_F]], %[[MIN_F]] : tensor<4xbf16>
// CHECK: %[[I:.*]] = linalg.generic {{.*}} ins(%[[INT]], %[[WIDE_I]] : tensor<4xi64>, tensor<4xi64>)
// CHECK: arith.addi {{.*}} : i64
// CHECK-DAG: %[[MAX_I:.*]] = arith.constant dense<2147483647> : tensor<4xi64>
// CHECK-DAG: %[[MIN_I:.*]] = arith.constant dense<-2147483648> : tensor<4xi64>
// CHECK: %[[UPPER_I:.*]] = arith.minsi %[[I]], %[[MAX_I]] : tensor<4xi64>
// CHECK: %[[SAT_I:.*]] = arith.maxsi %[[UPPER_I]], %[[MIN_I]] : tensor<4xi64>
// CHECK: %[[TO_I32:.*]] = arith.trunci %[[SAT_I]] : tensor<4xi64> to tensor<4xi32>
// CHECK: arith.addf %[[SAT_F]], %[[LOW_F]] : tensor<4xbf16>
// CHECK: arith.subi %[[LOW_I]], %[[TO_I32]] : tensor<4xi32>
// CHECK: return %[[F]], %[[I]],

// CONVERTED-IO: func.func @mixed(%{{.*}}: tensor<4xbf16>, %{{.*}}: tensor<4xi32>) -> (tensor<4xbf16>, tensor<4xi32>, tensor<4xbf16>, tensor<4xi32>)
// CONVERTED-IO-DAG: arith.extf {{.*}} : tensor<4xbf16> to tensor<4xf32>
// CONVERTED-IO-DAG: arith.extsi {{.*}} : tensor<4xi32> to tensor<4xi64>

// FP16 and BF16 need an FP32 bridge in either direction.
func.func @mixed_f16(%x: tensor<4xf16>) -> tensor<4xf16> {
  %y = arith.addf %x, %x : tensor<4xf16>
  %z = arith.mulf %y, %y : tensor<4xf16> loc("model":20:5)
  return %z : tensor<4xf16>
}

// The public input is cast as without an executor map, and f16 to bf16 cannot overflow. The
// bf16 sum saturates to the f16 range for the kept product.
// CHECK-LABEL: func.func @mixed_f16
// CHECK: arith.extf {{.*}} : tensor<4xf16> to tensor<4xf32>
// CHECK: %[[X:.*]] = arith.truncf {{.*}} : tensor<4xf32> to tensor<4xbf16>
// CHECK-NOT: arith.minimumf
// CHECK: arith.addf %[[X]], %[[X]] : tensor<4xbf16>
// CHECK: arith.extf {{.*}} : tensor<4xbf16> to tensor<4xf32>
// CHECK: arith.truncf {{.*}} : tensor<4xf32> to tensor<4xf16>
// CHECK: arith.minimumf {{.*}} : tensor<4xf16>
// CHECK: %[[SAT:.*]] = arith.maximumf {{.*}} : tensor<4xf16>
// CHECK: arith.mulf %[[SAT]], %[[SAT]] : tensor<4xf16>
