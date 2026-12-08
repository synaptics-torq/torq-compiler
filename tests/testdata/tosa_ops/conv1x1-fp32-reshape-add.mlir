// conv1x1-fp32-reshape with a runtime input added after the reshape: the float fusion search
// stops at that add, and must not keep the reshape in the conv's group either.
// TORQ_USE_ABS_TOL_GATE: 1
// TORQ_FP_ABS_TOL_FRAC: 0.01
module {
  func.func @main(%x: tensor<1x4x1029x16xf32>, %r: tensor<1x4x1029xf32>) -> tensor<1x4x1029xf32> {
    %w = tosa.const values(dense<[[[[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0]]]]> : tensor<1x1x1x16xf32>) : () -> tensor<1x1x1x16xf32>
    %b = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
    %zp = tosa.const values(dense<0.0> : tensor<1xf32>) : () -> tensor<1xf32>
    %s0 = tosa.const_shape values(dense<[1, 4, 1029]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %o0 = tosa.const_shape values(dense<0> : tensor<3xindex>) : () -> !tosa.shape<3>
    %o2 = tosa.const_shape values(dense<[0, 2, 0]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %sz = tosa.const_shape values(dense<[1, 2, 1029]> : tensor<3xindex>) : () -> !tosa.shape<3>
    %c = tosa.conv2d %x, %w, %b, %zp, %zp pad([0, 0, 0, 0]) stride([1, 1]) dilation([1, 1]) acc_type(f32) : (tensor<1x4x1029x16xf32>, tensor<1x1x1x16xf32>, tensor<1xf32>, tensor<1xf32>, tensor<1xf32>) -> tensor<1x4x1029x1xf32>
    %f = tosa.reshape %c, %s0 : (tensor<1x4x1029x1xf32>, !tosa.shape<3>) -> tensor<1x4x1029xf32>
    %ra = tosa.add %f, %r : (tensor<1x4x1029xf32>, tensor<1x4x1029xf32>) -> tensor<1x4x1029xf32>
    %lo = tosa.slice %ra, %o0, %sz : (tensor<1x4x1029xf32>, !tosa.shape<3>, !tosa.shape<3>) -> tensor<1x2x1029xf32>
    %hi = tosa.slice %ra, %o2, %sz : (tensor<1x4x1029xf32>, !tosa.shape<3>, !tosa.shape<3>) -> tensor<1x2x1029xf32>
    %d = tosa.sub %hi, %lo : (tensor<1x2x1029xf32>, tensor<1x2x1029xf32>) -> tensor<1x2x1029xf32>
    %s = tosa.add %hi, %lo : (tensor<1x2x1029xf32>, tensor<1x2x1029xf32>) -> tensor<1x2x1029xf32>
    %y = tosa.concat %d, %s axis(1) : (tensor<1x2x1029xf32>, tensor<1x2x1029xf32>) -> tensor<1x4x1029xf32>
    return %y : tensor<1x4x1029xf32>
  }
}
