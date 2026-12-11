// RUN: echo '{"op_assignments":{"10:3":{"executor":"host"},"11:3":{"executor":"nss"},"12:3":{"executor":"css"},"13:3":{"executor":"host"},"14:3":{"executor":"host"}}}' > %t.json
// RUN: iree-opt %s --torq-executor-map=%t.json --pass-pipeline="builtin.module(torq-convert-all-dtypes)" | FileCheck %s
// RUN: iree-opt %s --torq-executor-map=%t.json --pass-pipeline="builtin.module(torq-convert-all-dtypes)" -o /dev/null 2>&1 | FileCheck %s --check-prefix=DIAG

#id = affine_map<(d0) -> (d0)>

// CSE can merge the init fill of a host op and of an NSS op. The host op keeps a wide copy of
// the fill and the NSS op gets a converted fill, not a cast of the wide one.
func.func @shared_fill(%a: tensor<4xf32>, %b: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %zero = arith.constant 0.0 : f32 loc("model":10:3)
  %empty = tensor.empty() : tensor<4xf32> loc("model":10:3)
  %fill = linalg.fill ins(%zero : f32) outs(%empty : tensor<4xf32>) -> tensor<4xf32> loc("model":10:3)
  %host = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%a : tensor<4xf32>) outs(%fill : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %sum = arith.addf %in, %out : f32
    linalg.yield %sum : f32
  } -> tensor<4xf32> loc("model":10:3)
  %nss = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%b : tensor<4xf32>) outs(%fill : tensor<4xf32>) {
  ^bb0(%in: f32, %out: f32):
    %sum = arith.addf %in, %out : f32
    linalg.yield %sum : f32
  } -> tensor<4xf32> loc("model":11:3)
  return %host, %nss : tensor<4xf32>, tensor<4xf32>
}

// CHECK-LABEL: func.func @shared_fill
// CHECK-DAG: %[[WIDE:.*]] = linalg.fill ins(%{{.*}} : f32) outs(%{{.*}} : tensor<4xf32>)
// CHECK-DAG: %[[LOW:.*]] = linalg.fill ins(%{{.*}} : bf16) outs(%{{.*}} : tensor<4xbf16>)
// CHECK: linalg.generic {{.*}} outs(%[[WIDE]] : tensor<4xf32>)
// CHECK: linalg.generic {{.*}} outs(%[[LOW]] : tensor<4xbf16>)

// A constant that a kept op uses and the function returns stays wide for both.
func.func @returned_constant(%a: tensor<4xf32>) -> (tensor<4xf32>, tensor<4xf32>) {
  %c = arith.constant dense<1.00390625> : tensor<4xf32>
  %kept = arith.addf %a, %c : tensor<4xf32> loc("model":12:3)
  return %kept, %c : tensor<4xf32>, tensor<4xf32>
}

// CHECK-LABEL: func.func @returned_constant
// CHECK: %[[C:.*]] = arith.constant dense<1.00390625> : tensor<4xf32>
// CHECK-NOT: arith.extf
// CHECK: return %{{.*}}, %[[C]] : tensor<4xf32>, tensor<4xf32>

// Executor assignment does not assign iree_linalg_ext ops, so a sort at a host location is
// converted, and its location is not reported as preserved.
func.func @sort_on_host(%x: tensor<4xf32>) -> tensor<4xf32> {
  %empty = tensor.empty() : tensor<4xf32>
  %sorted = iree_linalg_ext.sort dimension(0) ins(%x : tensor<4xf32>) outs(%empty : tensor<4xf32>) {
  ^bb0(%l: f32, %r: f32):
    %cmp = arith.cmpf oge, %l, %r : f32
    iree_linalg_ext.yield %cmp : i1
  } -> tensor<4xf32> loc("model":13:3)
  return %sorted : tensor<4xf32>
}

// CHECK-LABEL: func.func @sort_on_host
// CHECK: iree_linalg_ext.sort dimension(0) ins(%{{.*}} : tensor<4xbf16>) outs(%{{.*}} : tensor<4xbf16>)

// The casts at the boundary of kept ops do not handle complex values, so an op with complex
// values at a host location is converted.
func.func @complex_on_host(%re: tensor<4xf32>, %im: tensor<4xf32>) -> tensor<4xf32> {
  %ce = tensor.empty() : tensor<4xcomplex<f32>>
  %c = linalg.generic {indexing_maps = [#id, #id, #id], iterator_types = ["parallel"]} ins(%re, %im : tensor<4xf32>, tensor<4xf32>) outs(%ce : tensor<4xcomplex<f32>>) {
  ^bb0(%r: f32, %i: f32, %out: complex<f32>):
    %v = complex.create %r, %i : complex<f32>
    linalg.yield %v : complex<f32>
  } -> tensor<4xcomplex<f32>> loc("model":14:3)
  %ae = tensor.empty() : tensor<4xf32>
  %abs = linalg.generic {indexing_maps = [#id, #id], iterator_types = ["parallel"]} ins(%c : tensor<4xcomplex<f32>>) outs(%ae : tensor<4xf32>) {
  ^bb0(%v: complex<f32>, %out: f32):
    %a = complex.abs %v : complex<f32>
    linalg.yield %a : f32
  } -> tensor<4xf32>
  return %abs : tensor<4xf32>
}

// CHECK-LABEL: func.func @complex_on_host
// CHECK: complex.create %{{.*}}, %{{.*}} : complex<bf16>

// DIAG-DAG: remark: preserving original dtypes at CSS/Host locations 10:3, 12:3
// DIAG-DAG: warning: cannot preserve the original dtypes of iree_linalg_ext.sort at CSS/Host location 13:3
// DIAG-DAG: warning: cannot preserve the original dtypes of linalg.generic at CSS/Host location 14:3
