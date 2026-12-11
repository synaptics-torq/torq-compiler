// RUN: iree-opt %s --torq-hw=SL2610 --pass-pipeline="builtin.module(hal.executable(hal.executable.variant(builtin.module(torq-assign-dtcm-itcm-xram-addresses))))" | FileCheck %s

// The functions of an executable with several exports share one XRAM layout (ADR0010): an
// identical constant is placed once, also when another function views it with another shape, the scratch of every function starts at one base after all
// initialized data, and the order of the functions follows the export ordinals.

// CHECK-LABEL: func.func @second
// CHECK: torq_hl.const{{.*}}xram_address = [[#W:]]
// CHECK: memref.alloc() {{.*}}xram_address = [[SCRATCH:[0-9]+]]
// CHECK-LABEL: func.func @first
// CHECK: torq_hl.const{{.*}}xram_address = [[#W]]
// CHECK: torq_hl.const{{.*}}xram_address = [[#W+4]]
// CHECK: memref.alloc() {{.*}}xram_address = [[SCRATCH]]
// CHECK-LABEL: func.func @third
// CHECK: torq_hl.const{{.*}}xram_address = [[#W]]
#layout = #hal.pipeline.layout<bindings = [#hal.pipeline.binding<storage_buffer>]>
hal.executable @e {
  hal.executable.variant @torq_fb target(<"torq", "torq-fb">) {
    hal.executable.export @first ordinal(0) layout(#layout)
    hal.executable.export @second ordinal(1) layout(#layout)
    hal.executable.export @third ordinal(2) layout(#layout)
    builtin.module {
      func.func @second() {
        %w = "torq_hl.const"() <{value = dense<[1, 2, 3, 4]> : tensor<4xi8>}> : () -> memref<4xi8>
        %s = memref.alloc() : memref<32xi8>
        return
      }
      func.func @first() {
        %w = "torq_hl.const"() <{value = dense<[1, 2, 3, 4]> : tensor<4xi8>}> : () -> memref<4xi8>
        %v = "torq_hl.const"() <{value = dense<[5, 6, 7, 8]> : tensor<4xi8>}> : () -> memref<4xi8>
        %s = memref.alloc() : memref<16xi8>
        return
      }
      func.func @third() {
        %w = "torq_hl.const"() <{value = dense<[[1, 2], [3, 4]]> : tensor<2x2xi8>}> : () -> memref<2x2xi8>
        return
      }
    }
  }
}
