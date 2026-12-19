// Copyright 2024 SYNAPTICS Inc.
//
// Licensed under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception

#ifndef TORQHL_DIALECT_IR_TORQHLOPS
#define TORQHL_DIALECT_IR_TORQHLOPS

include "torq/Dialect/TorqHL/TorqHLBase.td"
include "torq/Dialect/TorqHL/TorqHLAttrs.td"
include "mlir/Interfaces/SideEffectInterfaces.td"
include "mlir/Interfaces/ControlFlowInterfaces.td"
include "mlir/Interfaces/TilingInterface.td"
include "mlir/Interfaces/DestinationStyleOpInterface.td"
include "mlir/IR/BuiltinAttributeInterfaces.td"
include "mlir/IR/Traits.td"

include "mlir/Dialect/Linalg/IR/LinalgInterfaces.td"
include "mlir/Interfaces/CastInterfaces.td"
include "mlir/Interfaces/InferTypeOpInterface.td"
include "mlir/Interfaces/ViewLikeInterface.td"

// Marks a layer op whose init is updated instead of replaced: the prior init
// contents are read, or merely left in place by a partial write (e.g. scatter
// writes only the scattered elements). An op without this trait declares its
// init a pure output, fully overwritten without reading; consumers may then
// drop the init's prior contents, so an op that writes only part of its init
// must take this trait.
def UpdateInPlaceTrait: NativeOpTrait<"UpdateInPlaceTrait">;

def TensorOrMemref :
  AnyTypeOf<[AnyMemRef, AnyRankedTensor], "", "::mlir::ShapedType">;

class TorqHL_LayerOp<string mnemonic, list<Trait> traits = []>: 
        TorqHL_Op<mnemonic, !listconcat(traits, [
                              DeclareOpInterfaceMethods<KernelInterface, ["getKernelEncoding"]>,
                              MemoryEffectsOpInterface,
                              ConditionallySpeculatable])> {
  dag commonArgs = (ins
    TensorOrMemref:$init
  );

  let results = (outs
    Optional<AnyRankedTensor>:$output
  );

  let extraClassDeclaration = [{
    MutableOperandRange getDpsInitsMutable() { return getInitMutable(); }

    void getEffects(SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>> &effects) {
      return getLayerOpEffects(getOperation(), effects);
    }

    ::mlir::Speculation::Speculatability getSpeculatability() {
      return getLayerOpSpeculatability(getOperation());
    }
  }];
}

def TorqHL_AddOp: TorqHL_LayerOp<"add"> {

  let summary = "Add operation";
  let description = [{
    Add two tensors
  }];

  let arguments = !con(commonArgs, (ins
    StrAttr:$name, // addOp will be reused by subOp, naming to differentiate
    I32Attr:$input_zp,
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    I32Attr:$shift_factor,
    TensorOrMemref:$weights,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input1,
    TensorOrMemref:$input2,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$segment_output,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$rhs_is_scalar
  ));
}

def TorqHL_SelectOp: TorqHL_LayerOp<"select"> {

  let summary = "Select operation";
  let description = [{
    A ternary select operation; Select elements from input tensors based on a condition tensor.
  }];

  let arguments = !con(commonArgs, (ins
    TensorOrMemref:$input1, // condition tensor
    TensorOrMemref:$input2, // true tensor
    TensorOrMemref:$input3 // false tensor
  ));
}

def TorqHL_MatMulOp: TorqHL_LayerOp<"matmul"> {
  let summary = "MatMul operation";
  let description = [{
    Matrix multiply two tensors
  }];
  let arguments = !con(commonArgs, (ins
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    I32Attr:$shift,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input1,
    TensorOrMemref:$input2,
    DefaultValuedAttr<BoolAttr, "false">:$input1_unsigned
  ));
}

def TorqHL_ZeroPointBiasTableOp: TorqHL_LayerOp<"zero_point_bias_table"> {
  let summary = "Build the runtime {bias, scale} record for the MatMulInteger column correction";
  let description = [{
    `init[i] = input[i] * weights[0] + scale_bias[i % 2][0]`, building the `[2*L]` i32 interleaved `{bias, scale}` record `torq_hl.zero_point_correct` reads.

    `input` holds the values in its even entries and 0 in its odd ones, `weights` is the `<1xi8>` factor, and `scale_bias` is the two-entry ACT record `{0, 1, 1, 1}`. The whole record is written in one pass because a strided write of only the bias slots leaves the DEQW without a dense inner dimension.

    The column correction passes `-colsum_W` interleaved with zeros and the runtime activation zero point, read unsigned. The row correction passes the `delta * rowsum_A` matmul's `[M, 2]` result collapsed -- already interleaved -- and a constant `-1`, read signed.
  }];
  let arguments = !con(commonArgs, (ins
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$weights,
    TensorOrMemref:$input,
    DefaultValuedAttr<BoolAttr, "true">:$weights_unsigned
  ));
}

def TorqHL_ZeroPointCorrectOp: TorqHL_LayerOp<"zero_point_correct"> {
  let summary = "MatMulInteger zero-point correction, in i32";
  let description = [{
    `init = input[.., m, n] + bias[n]`, or `+ bias[m]` when `per_row` is set, clamped to [`output_min`, `output_max`], all i32.

    `input` is the `[.., M, N]` i32 accumulator of a raised `onnx.MatMulInteger`. `scale_bias` is the `{bias, scale}` record from `torq_hl.zero_point_bias_table`, `[2*N]` for the column correction and `[2*M]` for the row one, holding `-a_zp * colsum_W[n]` and `-delta * rowsum_A[m]` with every scale slot 1.

    The correction rides the ACT's BRAM bias record, a separate NDL stream: a slice task has one data stream and `input` needs it, so an `[N]` or `[M]` operand on the data path would have to be broadcast to `[M, N]` first. There is one record per ACT pass, so a chain needing both corrections uses two of these, and the int-to-float cast that follows stays its own task -- on the board a bias record combined with `ACTMode::I2F` hangs the NPU.
  }];
  let arguments = !con(commonArgs, (ins
    I32Attr:$output_min,
    I32Attr:$output_max,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input,
    DefaultValuedAttr<BoolAttr, "false">:$per_row
  ));
}

def TorqHL_MixedQuantMatMulOp: TorqHL_LayerOp<"mixed_quant_matmul", [AttrSizedOperandSegments]> {
  let summary = "bf16 x block-quantized-int-weight matmul (cast-on-load, optional zp)";
  let description = [{
    Y[N] = x[1,K] . dequant(wq[K,N]), wq int8/int4 with a per-block
    (block_size along K, nB = K/block_size blocks) per-column bf16 scale and
    optional zero-point. The weight is widened to bf16 on the WRAM load and
    consumed directly (never materialized in LRAM); the scale is applied once
    per block. $scale and $zp are tile windows of constants other users of
    the same weight read too (the dequant's scale, and the zero point or the
    expand_weights bias -zp), so their bytes are stored once. Symmetric mode:
    $scratch holds the inter-task partials [nB*N] bf16. Zero-point mode ($zp
    and $zp_sign present): the correction (zp_sign * xsum) * zp, i.e.
    -xsum*zp, is computed per block and $scratch grows to [2*nB*N + 8*nB] for
    the broadcast rows and the xsum staging. $init is the Y output [N];
    $scratch is never an output.
  }];
  let arguments = !con(commonArgs, (ins
    I64Attr:$block_size,
    TensorOrMemref:$x,                  // [K, lanes] bf16, replicated across lanes
    TensorOrMemref:$wq,                 // [K, N] i8/i4
    TensorOrMemref:$scale,              // [nB, 1, N] bf16
    TensorOrMemref:$scratch,            // [nB*N] or [2*nB*N + 8*nB] bf16
    Optional<TensorOrMemref>:$zp,       // [nB, 1, N] or [nB, N] i8/i4/bf16
    Optional<TensorOrMemref>:$zp_sign   // [lanes] bf16, all -1 (zp) or all +1 (-zp)
  ));
}

def TorqHL_MulOp: TorqHL_LayerOp<"mul"> {

  let summary = "Mul operation";
  let description = [{
    Elementwise multiply two tensors, computing `input1 * input2 + scale_bias`.

    `scale_bias` is normally an interleaved `[2]xi32` {bias, scale} pair applied to
    every element. It may instead be an `[N]xf32` vector, where N is the last
    dimension of the output: then the bias is per-output-channel and the ACT applies
    it straight out of BRAM, at no cost in ACT width for a float result. A float
    `scale_bias` carries no scale, so `shift` must be 0.

    The optional `input1_offset` is a 1-D tensor of the input1 element type that holds
    one value: the negated zero point of a quantized input1. Its size is at least the
    vector size of the kernel. The kernel adds it to each input1 vector before the
    multiply, so the product is `(input1 + input1_offset) * input2`. Then input1 needs
    no separate rescale. With an offset, `scale_bias` must be a single record.
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    TensorOrMemref:$scale_bias,
    I8Attr:$shift, // result right shift, used with i32 data type only
    TensorOrMemref:$input1,
    TensorOrMemref:$input2,
    Optional<TensorOrMemref>:$input1_offset
  ));
}

def TorqHL_Conv2DOp: TorqHL_LayerOp<"conv2d"> {
  let summary = "2-D Convolution operation";
  let description = [{
    2-D convolution operation
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$input_zp,
    I32Attr:$weight_zp,
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    I32Attr:$shift_factor,
    I32Attr:$groups,
    DenseI64ArrayAttr:$pad,
    DenseI64ArrayAttr:$stride,
    DenseI64ArrayAttr:$dilation,
    TorqHL_VectorizationModeEnum:$vectorization_mode,
    TensorOrMemref:$weights,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$nhwc_input,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$segment_output
  ));
}

def TorqHL_DepthwiseConv2DOp: TorqHL_LayerOp<"depthwise_conv2d"> {
  let summary = "Depthwise 2-D Convolution operation";
  let description = [{
    Depthwise 2-D convolution operation
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$input_zp,
    I32Attr:$weight_zp,
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    I32Attr:$shift_factor,
    I32Attr:$groups,
    DenseI64ArrayAttr:$pad,
    DenseI64ArrayAttr:$stride,
    DenseI64ArrayAttr:$dilation,
    TorqHL_VectorizationModeEnum:$vectorization_mode,
    TensorOrMemref:$weights,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$nhwc_input,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$segment_output,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$is_dw1d_stride1
  ));
}

def TorqHL_FullyConnectedOp: TorqHL_LayerOp<"fully_connected"> {
  let summary = "Fully connected operation";
  let description = [{
    Fully connected operation
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$input_zp,
    I32Attr:$weight_zp,
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    I32Attr:$shift_factor,
    TorqHL_VectorizationModeEnum:$vectorization_mode,
    TensorOrMemref:$weights,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$is_batch_scaled
  ));
}

def TorqHL_AvgPool2DOp: TorqHL_LayerOp<"avg_pool2d"> {
  let summary = "Average 2-D pooling operation";
  let description = [{
    Global pooling by default. With sliding_pool=true, accumulate a sliding
    NHWC window described by kernel, stride and dilation, then apply the fused
    fixed-point scale/bias, zero point and clamp. Padding must be explicit in
    the input. The scale includes the averaging divisor.
    Sliding pooling uses one i8 weight and i32 [bias, multiplier] pairs,
    broadcast across channels. Without scale_regions, one pair and shift_factor
    apply to the entire output. Otherwise scale_regions contains flattened
    [y, x, height, width, shift] records in output coordinates; scale_bias is a
    flat tensor with one pair per record. The non-overlapping regions must cover
    the output frame. EasyKernel handles their input/output addressing and
    fixed-point rescaling without splitting this operation into tensor slices.
    Fold any input zero-point correction into bias and set input_zp to zero.
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$input_zp,
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    I32Attr:$shift_factor,
    TensorOrMemref:$weights,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$sliding_pool,
    OptionalAttr<DenseI64ArrayAttr>:$kernel,
    OptionalAttr<DenseI64ArrayAttr>:$stride,
    OptionalAttr<DenseI64ArrayAttr>:$dilation,
    OptionalAttr<DenseI64ArrayAttr>:$scale_regions
  ));
  let hasVerifier = 1;
}

def TorqHL_ReduceMeanOp: TorqHL_LayerOp<"reduce_mean"> {
  let summary = "Average 2-D pooling operation";
  let description = [{
    Reduce mean last axis operation
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$input_zp,
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    I32Attr:$shift_factor,
    TensorOrMemref:$weights,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input
  ));
}

def TorqHL_ReduceOp: TorqHL_LayerOp<"reduce"> {
  let summary = "Reduce operator";
  let description = [{
    Reduce operation
  }];

  let arguments = !con(commonArgs, (ins
    // we use $name to differentiate different tosa reduce ops
    StrAttr:$name,
    I32Attr:$axis,
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,     // for output rescale
    I32Attr:$shift_factor,   // for input rescale
    TensorOrMemref:$weights, // for input rescale
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input
  ));
}

def TorqHL_DeriveQuantParamsOp: TorqHL_LayerOp<"derive_quant_params"> {
  let summary = "Derive dynamic-quantize scale/zero-point from a min/max pair";
  let description = [{
    Compute the per-tensor DynamicQuantizeLinear parameters from the reduced
    min and max of the input, as a single kernel.
    Lowers to a short sequence of slice_tasks inside one program body.

    Operands:
    [outputs]
      * `init`: <11xbf16>, slots for holding final and intermediate results.
    [runtime tensors]
      * `min_x`, `max_x`: <1xbf16>, the reduced min and max of the tensor being quantized.
    [compile-time constants]
      * `mul_weight`: <2xbf16> {255.0, 1/255}, the quantized range and its inverse as WRAM
        weights (for uint8 output).
      * `sub_scale_bias`: <2xi32> {bias, scale} = {-0x7E81, -1}. The ACT affine pair that
        computes the exponent term of the bf16 reciprocal, `(bits16(v) + bias) * scale`,
        i.e. `0x7E81 - bits16(v)`, where bits16(v) is the bf16 bit pattern read as i16
        (one above BfloatReciprocalPattern's 0x7E80; the LUT entries are one lower).
      * `table_scale_bias`: <2xi32> {bias, scale} = {-128, 128}. The ACT affine pair that
        maps the low byte of bits16(v) to an index into the reciprocal's 256-entry mantissa
        LUT (the LUT itself is a constant of the lowering; entries are packed as int8 << 8).

      max_adj     = max(max_x, 0)
      neg_min_adj = max(-min_x, 0)                    // = -min(min_x, 0)
      range_safe  = max(max_adj + neg_min_adj, eps)   // eps = 1e-12, div-by-zero guard
      inv_scale   = recip(range_safe) * mul_weight[0] // = 255 / range_safe (approx, see below)
      scale       = range_safe * mul_weight[1]        // = range_safe / 255, ONNX's y_scale
      zp          = neg_min_adj * inv_scale           // unrounded, in [0, 255]

    The outputs land in `init[0]` = inv_scale, `init[1]` = zp, `init[2]` = scale,
    `init[3]` = neg_min_adj. See DeriveQuantParamsPattern.cpp for full slot layout.

    `neg_min_adj` is the zero point expressed in real units (`zp * scale` without
    the rounding mismatch below) which is what a consumer subtracting the zero
    point from a dequantized value wants.
    NOTE:
    `scale` and `inv_scale` are each correctly rounded, but they are rounded *separately*, so
    they are not exact inverses: `scale * inv_scale = 1 + eps` with eps measured over all bf16
    ranges at median 0.5 and max 1.7 bf16 ULP (0.2% / 0.65%), and exactly 1.0 for only 1.6% of
    inputs.
  }];

  let arguments = !con(commonArgs, (ins
    TensorOrMemref:$min_x,
    TensorOrMemref:$max_x,
    TensorOrMemref:$sub_scale_bias,
    TensorOrMemref:$table_scale_bias,
    TensorOrMemref:$mul_weight
  ));
}

def TorqHL_ElementWiseBinaryOp: TorqHL_LayerOp<"elementwisebinary"> {
  let summary = "Elementwise Binary operator";
  let description = [{
    Elementwise Binary operation
  }];

  let arguments = !con(commonArgs, (ins
    TorqHL_ElementwiseOpEnum:$op_type,
    TensorOrMemref:$input1,
    TensorOrMemref:$input2,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$is_unsigned
  ));
}

def TorqHL_ElementWiseUnaryOp: TorqHL_LayerOp<"elementwiseunary"> {
  let summary = "Elementwise Unary operator";
  let description = [{
    Elementwise Unary operation
  }];

  let arguments = !con(commonArgs, (ins
    // we use $op_type to differentiate different tosa ops
    TorqHL_ElementwiseOpEnum:$op_type,
    TensorOrMemref:$input
  ));
}

def TorqHL_ElementWiseShiftOp: TorqHL_LayerOp<"elementwiseshift",
    [SameOperandsShape, SameOperandsElementType]> {
  let summary = "Elementwise Shift operator";
  let description = [{
    Elementwise Shift operation
  }];

  let arguments = !con(commonArgs, (ins
    // we use $op_type to differentiate different tosa ops
    TorqHL_ShiftModeEnum:$op_type,
    BoolAttr:$round,
    TensorOrMemref:$input1,
    TensorOrMemref:$input2
  ));
}

def TorqHL_ActOp: TorqHL_LayerOp<"act"> {
  let summary = "activation operator";
  let description = [{
    Activation operation
  }];

  let hasCanonicalizer = 1;

  let arguments = !con(commonArgs, (ins
    // we use $name to differentiate various activation ops
    StrAttr:$name,
    I32Attr:$input_zp,  // only for quantize NEGATE op
    I32Attr:$output_zp, // only for quantize NEGATE op
    I64Attr:$min_int,   // only for CLAMP op
    I64Attr:$max_int,   // only for CLAMP op
    F32Attr:$min_fp,    // only for CLAMP op
    F32Attr:$max_fp,    // only for CLAMP op
    TensorOrMemref:$input,
    Optional<TensorOrMemref>:$weights
  ));
}

def TorqHL_TableOp : TorqHL_LayerOp<"table"> {
  let summary = "Table lookup op";

  let description = [{
    Table lookup operation using a precomputed lookup table.
    $dynamic_table is a tensor<256xi32> where each entry encodes a piecewise-linear
    segment word: (slope << 16) | (base & 0xFFFF). For i8 LUTs the slope is 0 and
    the base is the original value shifted left by 8.

    The ACT rescales the input before the lookup:
    tc = s16(clamp((x - input_zp) * scale >> shift) + output_zp), where
    (input_zp, scale) come from the scale_bias operand and shift/output_zp from
    the attributes (both default to 0). By default the clamp is in the i32
    domain, so the rescale result wraps at the s16 table index (used e.g. by
    the reciprocal's (0, 256) rescale, where only x mod 256 is meaningful);
    tables that fuse a torq_hl.fma input rescale set `saturate_i16` so the
    rescale saturates to the i16 domain exactly as the pre-fusion FMA did.
    Note: the table's P read path (ALU bypass) always reads the i16 input
    signed; an unsigned input rescale must stay a separate torq_hl.fma.
  }];

  let arguments = !con(commonArgs, (ins
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input,
    Optional<TensorOrMemref>:$dynamic_table,
    OptionalAttr<DenseI32ArrayAttr>:$static_table,
    DefaultValuedOptionalAttr<I32Attr, "0">:$shift,
    DefaultValuedOptionalAttr<I32Attr, "0">:$output_zp,
    DefaultValuedAttr<BoolAttr, "false">:$saturate_i16
  ));
}

def TorqHL_ArgMaxOp: TorqHL_LayerOp<"argmax"> {
  let summary = "ArgMax operator";
  let description = [{
    ArgMax operation on one axis
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$axis,
    TensorOrMemref:$input
  ));
}

def TorqHL_GatherOp: TorqHL_LayerOp<"gather"> {
  let summary = "Gather operation";
  let description = [{
    Gather operation 
    }];

    let arguments = !con(commonArgs, (ins
      TensorOrMemref: $values,
      TensorOrMemref: $indices
      ));
}

def TorqHl_IdentityOp: TorqHL_LayerOp<"identity"> {
  let summary = "Identity operator";
  let description = [{
    Returns a tensor with the same shape, size, type
    and content as the input.
  }];

  let arguments = !con(commonArgs, (ins
    TensorOrMemref:$input
  ));
}

def TorqHl_BitcastOp: TorqHL_Op<"bitcast", [
    Pure,
    SameOperandsAndResultShape,
    DeclareOpInterfaceMethods<CastOpInterface>
]> {
  let summary = "Re-interpret a tensor's bytes as a same-width element type";
  let description = [{
    Returns a view of the source with the same shape but a different element
    type of the same bit width (e.g. bf16 <-> i16). The bytes in memory are
    unchanged. Bufferization turns this into a free torq_hl.reinterpret_cast
    (see BufferizationInterfaces.cpp), so a bitcast never causes a
    data-movement slice.

    Verification is the community cast pattern (as for memref.cast and the
    arith casts): SameOperandsAndResultShape checks the shape compatibility,
    CastOpInterface (areCastCompatible) the element type compatibility, and
    the same interface folds the no-op cast (identical source/result type).
  }];

  let arguments = (ins
    TensorOrMemref:$source
  );

  let results = (outs
    TensorOrMemref:$result
  );

  let hasCanonicalizer = 1;
}

def TorqHl_ReinterpretCastOp: TorqHL_Op<"reinterpret_cast", [
    Pure,
    AttrSizedOperandSegments,
    OffsetSizeAndStrideOpInterface,
    ViewLikeOpInterface
]> {
  let summary = "Re-interpret a memref's bytes as a same-width element type (free view)";
  let description = [{
    A memref-level view (the bufferized form of torq_hl.bitcast): same shape,
    layout and memory space as the source, but a different element type of the
    same bit width (e.g. bf16 <-> i16). The bytes in memory are unchanged and
    the view shares the source's address, so it lowers to nothing.

    It mirrors memref.reinterpret_cast, which in this MLIR - and in current
    upstream MLIR - forbids changing the element type.

    ```mlir
    %i16 = torq_hl.reinterpret_cast %bf16 to
      offset: [0], sizes: [1, 1024, 64], strides: [65536, 64, 1]
    : memref<1x1024x64xbf16> to memref<1x1024x64xi16>
    ```
  }];

  let arguments = (ins
    AnyNon0RankedMemRef:$source,
    Variadic<Index>:$offsets,
    Variadic<Index>:$sizes,
    Variadic<Index>:$strides,
    DenseI64ArrayAttr:$static_offsets,
    DenseI64ArrayAttr:$static_sizes,
    DenseI64ArrayAttr:$static_strides
  );

  let results = (outs AnyStridedMemRef:$result);

  let assemblyFormat = [{
    $source `to` `offset` `` `:`
    custom<DynamicIndexList>($offsets, $static_offsets)
    `` `,` `sizes` `` `:`
    custom<DynamicIndexList>($sizes, $static_sizes)
    `` `,` `strides` `` `:`
    custom<DynamicIndexList>($strides, $static_strides)
    attr-dict `:` type($source) `to` type($result)
  }];

  let builders = [
    // Build a ReinterpretCastOp with mixed static and dynamic entries.
    OpBuilder<(ins "MemRefType":$resultType, "Value":$source,
      "OpFoldResult":$offset, "ArrayRef<OpFoldResult>":$sizes,
      "ArrayRef<OpFoldResult>":$strides,
      CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs)>,
    // Build a ReinterpretCastOp with static entries.
    OpBuilder<(ins "MemRefType":$resultType, "Value":$source,
      "int64_t":$offset, "ArrayRef<int64_t>":$sizes,
      "ArrayRef<int64_t>":$strides,
      CArg<"ArrayRef<NamedAttribute>", "{}">:$attrs)>
  ];

  let extraClassDeclaration = [{
    // The result of the op is always a ranked strided memref.
    MemRefType getType() { return getResult().getType(); }

    /// ViewLikeOpInterface: the view's source is its first operand.
    Value getViewSource() { return getSource(); }

    /// Return the rank of the result type.
    unsigned getResultRank() { return getType().getRank(); }

    /// Return the expected rank of each of the `static_offsets`,
    /// `static_sizes` and `static_strides` attributes.
    std::array<unsigned, 3> getArrayAttrMaxRanks() {
      unsigned resultRank = getType().getRank();
      return {1, resultRank, resultRank};
    }

    /// Return the number of leading operands before the `offsets`, `sizes`
    /// and `strides` operands.
    static unsigned getOffsetSizeAndStrideStartOperandIndex() { return 1; }

    /// A vector of all the static or dynamic sizes (resp. strides, offset)
    /// of the op, with statically known entries (from the result type, or
    /// from a constant operand) returned as index attributes.
    SmallVector<OpFoldResult> getConstifiedMixedSizes();
    SmallVector<OpFoldResult> getConstifiedMixedStrides();
    OpFoldResult getConstifiedMixedOffset();
  }];

  let hasVerifier = 1;
  let hasFolder = 1;
  let hasCanonicalizer = 1;
}

def TorqHL_ScatterOp: TorqHL_LayerOp<"scatter", [UpdateInPlaceTrait]> {
  let summary = "Scatter operation";
  let description = [{
    Scatter operation 
    }];

    let arguments = !con(commonArgs, (ins
      TensorOrMemref: $indices,
      TensorOrMemref: $input,
      TensorOrMemref:$scale_bias
      ));
}

def TorqHL_TransposeOp: TorqHL_LayerOp<"transpose"> {
  let summary = "Transpose operation";
  let description = [{
    Transpose operation
  }];

  let arguments = !con(commonArgs, (ins
    DenseI64ArrayAttr:$perm,
    TensorOrMemref:$input
  ));
}

def TorqHL_FillOp: TorqHL_LayerOp<"fill"> {
  let summary = "Fill operation";
  let description = [{
    Fill operation to populate a tensor or memory reference with a specified value.
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$value
  ));
}

def TorqHL_SegmentationOp: TorqHL_LayerOp<"segmentation"> {
  let summary = "Segmentation operation";
  let description = [{
    Segmentation operation
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$h_segments,
    I32Attr:$w_segments,
    TensorOrMemref:$weights,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input
  ));
}

def TorqHL_MaxPool2dOp: TorqHL_LayerOp<"maxpool2d"> {
  let summary = "2-D Max Pooling operation";
  let description = [{
    Performs 2-D max pooling on the input tensor, reducing spatial dimensions by applying a max filter over a defined window.
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$input_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    DenseI64ArrayAttr:$stride,
    DenseI64ArrayAttr:$pad,
    DenseI64ArrayAttr:$kernel,
    TensorOrMemref:$weights,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$segment_output
  ));
}

def TorqHL_ConvertOp : TorqHL_LayerOp<"convert"> {
  let summary = "Convert the tensor to a different encoding";
  let description = [{
    Copies a tensor to a new tensor with a given encoding.
    
    The operation either converts the input tensor to the specified encoding
    if this is set or to an encoding satisfiying the requirements in the 
    requirements attribute.
  }];

  let arguments = !con(commonArgs, (ins
    TensorOrMemref:$input,
    OptionalAttr<TorqHL_TensorEncodingRequirementsAttr>:$requirements,
    OptionalAttr<TorqHL_TensorEncodingAttr>:$encoding
  ));

  let hasVerifier = 1;

  let hasCanonicalizer = true;

  let assemblyFormat = [{    
    `out` `(` $init `:` type($init) `)` `in` `(` $input `:` type($input) `)` attr-dict ( `->` type($output)^ )?
  }];
}

def TorqHL_MapBindingOp: TorqHL_Op<"map_binding"> {
  let summary = "Map binding";
  let description = [{
    Maps the given binding to a specific address in XRAM
  }];

  let arguments = (ins
    IndexAttr:$offset,
    IndexAttr:$binding_index,
    BoolAttr:$is_read_only,
    BoolAttr:$is_write_only,
    DefaultValuedAttr<I32Attr, "-1">:$address_constant_index,
    DefaultValuedAttr<I64Attr, "1">:$address_index_unit_bytes,
    DefaultValuedAttr<I32Attr, "0">:$address_index_max
  );

  let results = (outs
    AnyMemRef:$output
  );

}

def TorqHL_ConstOp: TorqHL_Op<"const"> {
  let summary = "Inlined constant";
  let description = [{
    Inlined constant
  }];

  let arguments = (ins
    TypedAttrInterface:$value    
  );

  let results = (outs
    TensorOrMemref:$output
  );

}

def TorqHL_LoadOp: TorqHL_Op<"load"> {
  let summary = "Copy contents XRAM to LRAM";
  let description = [{
    Copy contents XRAM to LRAM.

    Unsafe loads may overwrite the padding bytes of the output memref.
  }];

  let arguments = (ins
    Arg<AnyMemRef, "LRAM destination", [MemWrite<DefaultResource, 0, FullEffect>]>:$output,
    Arg<AnyMemRef, "XRAM source", [MemRead]>:$input,
    DenseI64ArrayAttr:$input_strides_bytes,
    DenseI64ArrayAttr:$shape,
    I64Attr:$element_size_bytes,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$unsafe
  );

  let hasCanonicalizer = 1;

  let hasVerifier = 1;

  let assemblyFormat = [{
    $input `:` type($input) `to` $output `:` type($output) attr-dict
  }];
}


def TorqHL_CdmaCopyOp: TorqHL_Op<"cdma_copy", [DestinationStyleOpInterface]> {
  let summary = "Copy contents with the CDMA, started by the CSS program itself";
  let description = [{
    Copy `src` to `dest` with the CDMA. The op lives in a CSS program: the CSS
    kernel starts the transfer and waits for it. It moves the data of one tile
    between a binding of the program (LRAM) and a buffer on the CSS stack (DTCM).
  }];

  let arguments = (ins
    TensorOrMemref:$dest,
    TensorOrMemref:$src
  );

  let results = (outs
    Optional<AnyRankedTensor>:$output
  );

  let assemblyFormat = [{
    `src` `(` $src `:` type($src) `)` `dest` `(` $dest `:` type($dest) `)` attr-dict ( `->` type($output)^)?
  }];

  let hasVerifier = 1;

  let extraClassDeclaration = [{
    MutableOperandRange getDpsInitsMutable() { return getDestMutable(); }
  }];
}


def TorqHL_HostCopyOp: TorqHL_Op<"host_copy"> {
  let summary = "Copy between memrefs using the host";

  let arguments = (ins
    Arg<AnyMemRef, "copy destination", [MemWrite]>:$output,
    Arg<AnyMemRef, "copy source", [MemRead]>:$input,
    DenseI64ArrayAttr:$input_strides_bytes,
    DenseI64ArrayAttr:$output_strides_bytes,
    DenseI64ArrayAttr:$shape,
    I64Attr:$element_size_bytes
  );

  let hasVerifier = 1;

  let hasCanonicalizer = 1;

  let assemblyFormat = [{
    $input `:` type($input) `to` $output `:` type($output) attr-dict
  }];

}

def TorqHL_DynamicHostCopyOp : TorqHL_Op<"dynamic_host_copy"> {
    let summary = "Copy a runtime-offset region between memrefs using the host";
    let description = [{
    Copies a region of `input` into `output` at a runtime byte offset.
    Exactly one of `input_byte_offset_constant_index` or
    `input_byte_offset_binding_index` selects the runtime index value;
    final byte offset is `index * index_unit_bytes`, where
    `index_unit_bytes` is the byte width of one index step (1 when the
    index is already a byte offset, `element_width_bytes` when the index
    counts memref elements).
  }];

    let arguments = (ins Arg<AnyMemRef, "copy destination", [MemWrite]>:$output,
        Arg<AnyMemRef, "copy source", [MemRead]>:$input,
        DenseI64ArrayAttr:$input_strides_bytes,
        DenseI64ArrayAttr:$output_strides_bytes, DenseI64ArrayAttr:$shape,
        I64Attr:$element_size_bytes,
        OptionalAttr<I32Attr>:$input_byte_offset_constant_index,
        OptionalAttr<I32Attr>:$input_byte_offset_binding_index,
        DefaultValuedAttr<I64Attr, "1">:$index_unit_bytes,
        TorqHL_DynamicHostCopyDirection:$direction);

    let hasVerifier = 1;

    let assemblyFormat = [{
    `from` $input `to` $output
    `:` type($input) `,` type($output) attr-dict
  }];
}

def TorqHL_StoreOp: TorqHL_Op<"store"> {
  let summary = "Copy contents LRAM to XRAM";
  let description = [{
    Copy contents LRAM to XRAM

    Unsafe stores may write the padding bytes of the output memref.
  }];

  let arguments = (ins
    Arg<AnyMemRef, "XRAM destination", [MemWrite]>:$output,
    Arg<AnyMemRef, "LRAM source", [MemRead]>:$input,
    DenseI64ArrayAttr:$output_strides_bytes,
    DenseI64ArrayAttr:$shape,
    I64Attr:$element_size_bytes,
    DefaultValuedOptionalAttr<BoolAttr, "false">:$unsafe
  );

  let hasCanonicalizer = 1;

  let hasVerifier = 1;

  let assemblyFormat = [{
    $input `:` type($input) `to` $output `:` type($output) attr-dict
  }];
}

def TorqHl_ReturnOp: TorqHL_Op<"return", [Terminator]> {
  let summary = "Terminator for a program";

  let description = [{
    Terminator of the region of a a torq_hl.program.
  }];

  let arguments = (ins
    Variadic<TensorOrMemref>:$outputs
  );

  let assemblyFormat = [{
    ($outputs^ `:` type($outputs))? attr-dict
  }];

}

def MemRefOrInvocation :
  AnyTypeOf<[AnyMemRef, TorqHL_Invocation], "">;


def TorqHl_NextOp: TorqHL_Op<"next", [Terminator]> {
  let summary = "Jump to next block in segmented program";

  let description = [{
    Jumps to the next block in a segmented torq_hl.program,
    passing live-in arguments to the next block.
  }];

  let arguments = (ins
    Variadic<MemRefOrInvocation>:$arguments,
    AnyMemRef:$lramArea,
    OptionalAttr<I64Attr>:$lramAddress
  );

  let successors = (successor AnySuccessor:$dest);

  let assemblyFormat = [{
    ($arguments^ `:` type($arguments))? `lram_area` `(` $lramArea `:` type($lramArea) `)` `to` $dest attr-dict
  }];

  let hasVerifier = 1;

}


def TorqHl_ProgramOp: TorqHL_Op<"program", [IsolatedFromAbove]> {
  let summary = "A sequence of operations that can be executed on an executor";

  let description = [{
    Represents a sequence of operations that can be executed on an executor.
    
    The program can have a series of arguments, that are listed as block arguments.

    The arguments are memrefs that can be written and read by the operations in 
    the program.

    The operation returns a reference to the program that can be used by
    the torq_hl.bound_program operation to associate some arguments to the program.    

    `arg_accesses` holds, for each block argument, how the program body accesses
    it. When absent, every argument must be assumed both read and written.
  }];

  let arguments = (ins
    StrAttr:$name,
    OptionalAttr<DenseI32ArrayAttr>:$block_sizes,
    OptionalAttr<TorqHL_ArgAccessArrayAttr>:$arg_accesses
  );

  let regions = (region
    AnyRegion:$body
  );

  let results = (outs
    TorqHL_Program:$program
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    $name attr-dict `:` qualified(type($program)) regions
  }];

  let extraClassDeclaration = [{
    // Byte offsets of the blocks from the start of the program's packed code, with the
    // total code size as the last entry
    ::llvm::SmallVector<int64_t> getBlockOffsets();
  }];

  let hasCanonicalizer = 1;

  let hasVerifier = 1;

}

def TorqHl_CreateInvocationOp: TorqHL_Op<"create_invocation"> {
  let summary = "Creates an invocation of a program on a given executor";

  let description = [{
    Represents an invocation of a program on a specific executor.

    The optional address and executor attributes store the actual addresses and 
    executor id that are known only by after the torq_hl.start_program operation 
    was executed.
  }];

  let arguments = (ins
    StrAttr:$name,
    TorqHL_Program:$program,
    OptionalAttr<IndexAttr>:$executor_id,
    OptionalAttr<I64Attr>:$executor_code_address,
    OptionalAttr<I64Attr>:$xram_code_address,
    OptionalAttr<ArrayAttr>:$invocation_args
  );

  let results = (outs
    TorqHL_Invocation:$invocation,
    Optional<AnyMemRef>:$code_section
  );

  let assemblyFormat = [{
    $name `program` `(` $program `:` qualified(type($program)) `)` (`on` $executor_id^ )?  attr-dict `:` qualified(type($invocation)) (`,` type($code_section)^)?
  }];

}


def TorqHL_DescriptorOp: TorqHL_Op<"descriptor"> {
  let summary = "Descriptor for program invocation";

  let arguments = (ins
    StrAttr:$name,
    IndexAttr:$executor_id,
    TorqHL_Program:$program, // keep this for the moment to help with profiling
    I64Attr:$executor_code_address,
    I64Attr:$xram_code_address,
    DenseI8ArrayAttr:$code
  );

  let results = (outs
    TorqHL_Invocation:$invocation, AnyMemRef:$code_section
  );

  let hasVerifier = 1;

  let assemblyFormat = [{
    $name `on` $executor_id `program` $program `:` type($program) `code` $code attr-dict `:` qualified(type($invocation)) `,` type($code_section)
  }];


}


def TorqHl_CallProgramOp: TorqHL_Op<"call_program", [DestinationStyleOpInterface, AttrSizedOperandSegments]> {
  let summary = "Call program";

  let arguments = (ins
    TorqHL_Program:$program,
    Variadic<TensorOrMemref>:$inits,
    Variadic<TensorOrMemref>:$inputs
  );

  let results = (outs Variadic<AnyRankedTensor>);

  let extraClassDeclaration = [{
    MutableOperandRange getDpsInitsMutable() { return getInitsMutable(); }
  }];

  let assemblyFormat = [{
    $program `inits` `(` $inits `)` `inputs` `(` $inputs `)` attr-dict `:` functional-type(operands, results)
  }];

}

def TorqHl_GetBlockOp: TorqHL_Op<"get_block", [Pure]> {
  let summary = "Get a XRAM memref containing a given block of an invocation";

  let arguments = (ins
    TorqHL_Invocation:$invocation,
    IndexAttr:$block_index
  );

  let results = (outs
    AnyMemRef:$block_data
  );

  let assemblyFormat = [{
    $invocation `block` $block_index attr-dict `:` qualified(type($invocation)) `->` type($block_data)
  }];

}

def TorqHl_StartProgramOp: TorqHL_Op<"start_program", [
    AttrSizedOperandSegments, DeclareOpInterfaceMethods<TorqHL_AsyncAccessOpInterface>]> {
  let summary = "Starts execution of an invocation";

  let description = [{
    `arg_accesses` holds, for each entry of `args`, how the program accesses
    that argument. When absent, every argument must be assumed both read and
    written.
  }];

  let arguments = (ins
    TorqHL_Invocation:$invocation,
    Variadic<AnyMemRef>:$code_sections,
    Variadic<MemRefOrInvocation>:$args,
    OptionalAttr<TorqHL_ArgAccessArrayAttr>:$arg_accesses
  );

  let assemblyFormat = [{
    $invocation `:` qualified(type($invocation)) `args` `(` $args `:` type($args) `)` (`code` `(` $code_sections^ `:` type($code_sections) `)`)? attr-dict
  }];
  
  let hasCanonicalizer = 1;

  let hasVerifier = 1;

}

def TorqHl_WaitProgramOp: TorqHL_Op<"wait_program"> {
  let summary = "Wait for a executor to complete a program";
  let arguments = (ins
    TorqHL_Invocation:$invocation,
    OptionalAttr<DenseI64ArrayAttr>:$result_addresses
  );

  let results = (outs
    Variadic<AnyMemRef>:$outputs
  );

  let assemblyFormat = [{
    $invocation `:` qualified(type($invocation)) attr-dict (`:` type($outputs)^)?
  }];

}

def TorqHl_ImportProgramOp: TorqHL_Op<"import_program", [ConstantLike, Pure]> {
  let summary = "Import externally defined program";

  let description = [{
    `arg_accesses` carries over the accesses recorded on the torq_hl.program op
    this import replaced, so call sites can still see how the outlined body uses
    each argument. When absent, every argument must be assumed both read and
    written.
  }];

  let arguments = (ins
    FlatSymbolRefAttr:$name,
    OptionalAttr<TorqHL_ArgAccessArrayAttr>:$arg_accesses
  );

  let results = (outs
    TorqHL_Program:$program
  );

  let hasFolder = 1;

}

def TorqHl_ProgramCodeOp: TorqHL_Op<"program_code", [Pure]> {
  let summary = "Projects the code section of a program as a memref";

  let description = [{
    Returns the program's code section as a memref. The code is a property of the
    program (one binary per program symbol), not of any single invocation, so all
    invocations of the same program share this one value. Placing the code in XRAM
    is then done exactly once instead of once per invocation. See
    synaptics-torq/torq-compiler-dev#1615.

    Only CSS programs have a position-independent shared code section. NSS and
    Slice bitstreams bake in LRAM/XRAM addresses, so their code is not shareable
    this way; this op is restricted to CSS programs.
  }];

  let arguments = (ins
    TorqHL_Program:$program
  );

  let results = (outs
    AnyMemRef:$code
  );

  let assemblyFormat = [{
    $program attr-dict `:` qualified(type($program)) `->` type($code)
  }];

  let hasVerifier = 1;

}

def TorqHL_FMAOp: TorqHL_LayerOp<"fma"> {
  let summary = "Fused Multiply-Add operation";
  let description = [{
    Fused Multiply-Add operation: input * weights + scale_bias

    When `input_unsigned` is set, the (integer) `input` is read unsigned by the ALU:
    both byte lanes of an i16 input are zero-extended, so the multiply produces the
    full u16 value instead of the sign-extended i16 value. This is used by the
    makeScaledLut input rescale for bf16 bit-cast domains that span the sign change
    (e.g. softmax's x - max), where +0.0 must clip toward -0.0 rather than toward +inf.
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$output_zp,
    I32Attr:$output_min,
    I32Attr:$output_max,
    I32Attr:$shift_factor,
    TensorOrMemref:$weights,
    TensorOrMemref:$scale_bias,
    TensorOrMemref:$input,
    DefaultValuedAttr<BoolAttr, "false">:$input_unsigned
  ));
}

def TorqHL_ExpandWeightsOp: TorqHL_LayerOp<"expand_weights"> {
  let summary = "Block quantized expand weights operation";
  let description = [{
    Expands a quantized weight tensor using per-block scales and optional bias.
  }];

  let arguments = !con(commonArgs, (ins
    I32Attr:$output_min,
    I32Attr:$output_max,
    TensorOrMemref:$scale,
    TensorOrMemref:$input,
    I32Attr:$block_size,
    Optional<TensorOrMemref>:$bias
  ));
}

def TorqHL_ResizeNearestNeighborOp: TorqHL_LayerOp<"ResizeNearestNeighbor"> {
  let summary = "Resize Nearest Neighbor Operation";
  let description =[{
    Resize Nearest Neighbor: scale up the spatial dimensions by integer factors by copying the
    nearest pixel.
  }];
  let arguments = !con(commonArgs, (ins
    I64Attr:$scale_h,
    I64Attr:$scale_w,
    TensorOrMemref: $input,
    DefaultValuedAttr<BoolAttr, "false">:$nhwc
  ));
  let hasVerifier = 1;
}

def TorqHL_InterleavedInsertOp: TorqHL_LayerOp<"interleaved_insert"> {
  let summary = "Interleaved Insert Operation";
  let description = [{
    Inserts a source tensor into a destination tensor with strided/interleaved pattern.
    This operation is used for upsampling in transposed convolutions where elements
    are inserted with a stride > 1, creating zeros between the source elements.
    
    Example: inserting [a, b, c] with stride=2 into a zero-filled tensor creates:
    [0, a, 0, b, 0, c, 0]
    
    The weights tensor contains interleaving pattern values (e.g., [0, 1, 1, 0] for stride-2).
  }];
  
  let arguments = !con(commonArgs, (ins
    I32Attr:$stride_value,
    I32Attr:$output_min,
    I32Attr:$output_max,
    TensorOrMemref:$weights,
    TensorOrMemref:$input
  ));
}

def TorqHL_BroadcastOp: TorqHL_LayerOp<"broadcast"> {
  let summary = "broadcast operator";
  let description = [{
    Broadcasts the input tensor to a specified shape.
    The input tensor is repeated along the specified dimensions to match the output shape
  }];

  let arguments = !con(commonArgs, (ins
    DenseI64ArrayAttr:$dimensions,
    TensorOrMemref:$input
  ));
}

def TorqHL_DepthToSpaceOp: TorqHL_LayerOp<"DepthToSpace"> {
  let summary = "Depth to space operator";
  let description = [{
    Depth to space operator converts a tensor fo 4CxHxW to Cx2Hx2W 
  }];
  let arguments = !con(commonArgs, (ins 
    I32Attr:$blockSize,
    TorqHL_DepthToSpaceModeEnum:$mode_type,
    TensorOrMemref:$weights,
    TensorOrMemref:$input
  ));
}

def TorqHL_CompileInputToConstOp: TorqHL_Op<"compile_input_to_const", [Pure]> {
  let summary = "Mark a value as a compile-time constant";
  let description = [{
    Wraps the result of an operation to mark it as a compile-time constant,
    indicating that it should be evaluated on the host at compile time.
    The output type is the same as the input type.
  }];

  let arguments = (ins AnyType:$input);
  let results = (outs AnyType:$output);
}


def TorqHL_ExternalCallOp: TorqHL_Op<"external_call"> {
  let summary = "Call external CSS function";
  let description = [{
    Represents a call to an external pre-compiled function for CSS.
    Tensor inputs and results must have static ranked shapes and byte-addressable
    elements. Bufferization produces dense input memrefs followed by dense output
    memrefs, with no SSA results. LLVM lowering calls a statically linked C function
    returning void and taking only pointers, in that input-then-output order.
    The operation is outlined for CSS and is not tiled.
  }];

  let arguments = (ins StrAttr:$function_name, Variadic<AnyType>:$inputs);
  let results = (outs Variadic<AnyType>:$outputs);
  let assemblyFormat = [{
    $function_name `(` $inputs `)` attr-dict `:` functional-type($inputs, $outputs)
  }];
}

#endif // TORQHL_DIALECT_IR_TORQHLOPS
