// RUN: iree-opt %s --pass-pipeline="builtin.module(torq-inline-dense-resources,torq-release-unreferenced-resource-blobs)" | FileCheck %s
// RUN: iree-opt %s --pass-pipeline="builtin.module(torq-inline-dense-resources,torq-release-unreferenced-resource-blobs,torq-release-unreferenced-resource-blobs)" --mlir-pass-statistics -o /dev/null 2>&1 | FileCheck %s --check-prefix=STATS
// RUN: iree-opt %s --pass-pipeline="builtin.module(torq-inline-dense-resources,torq-release-unreferenced-resource-blobs)" --torq-disable-resource-blob-release --mlir-pass-statistics -o /dev/null 2>&1 | FileCheck %s --check-prefix=OFF

// blob_inlined is only used by the arith.constant, so its data is released once the constant is
// inlined. blob_nested sits in an ArrayAttr, which torq-inline-dense-resources does not inline, so
// it stays referenced and keeps its data. A second run finds no blob left to release.

// CHECK:     module attributes {test.nested = [dense_resource<blob_nested> : tensor<2xi32>]}
// CHECK:       arith.constant dense<[1, 2, 3, 4]> : tensor<4xi32>
// CHECK:     blob_nested: "0x040000000500000006000000"
// CHECK-NOT: blob_inlined

// STATS:      ReleaseUnreferencedResourceBlobs
// STATS-NEXT:   (S) 1 released-blobs
// STATS:      ReleaseUnreferencedResourceBlobs
// STATS-NEXT:   (S) 0 released-blobs

// OFF:      ReleaseUnreferencedResourceBlobs
// OFF-NEXT:   (S) 0 released-blobs
module attributes {test.nested = [dense_resource<blob_nested> : tensor<2xi32>]} {
  func.func @inlined() -> tensor<4xi32> {
    %0 = arith.constant dense_resource<blob_inlined> : tensor<4xi32>
    return %0 : tensor<4xi32>
  }
}

{-#
  dialect_resources: {
    builtin: {
      blob_inlined: "0x0400000001000000020000000300000004000000",
      blob_nested: "0x040000000500000006000000"
    }
  }
#-}
