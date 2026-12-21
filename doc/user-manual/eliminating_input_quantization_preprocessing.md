# Eliminating Input Quantization Preprocessing

`--torq-eliminate-input-quantize-prefix` is disabled by default for Torq's
TOSA input-conversion pipeline. When enabled, it removes a specific
in-model preprocessing sequence used by some quantized image models, notably
Ultralytics LiteRT exports. **When it matches, the compiled model's input
changes from NCHW FP32 to NCHW signed INT8.** Applications must supply the
new input format; the
compiler does not convert the host's data at runtime.

## What the compiler recognizes

Some exports accept normalized FP32 image values (approximately `pixel / 255`,
with `pixel` in `[0, 255]`) and quantize them just before a convolution:

```text
NCHW FP32 input -> multiply by ~255 -> cast to i32 -> add -128
                -> cast to i8 -> NCHW-to-NHWC transpose -> conv2d
```

The pass recognizes this exact TOSA `mul`/`cast`/`add`/`cast` chain,
followed by a `[0, 2, 3, 1]` transpose feeding `tosa.conv2d`. The
multiplier must be within 0.0001 of 255, the multiply shift must be zero,
and the integer zero point must be -128. The FP32 argument and intermediate
results must not have other users; otherwise the pass leaves the input
unchanged. Other input quantization patterns are not rewritten.

On a match, the compiler removes the quantization chain and changes that
function argument to NCHW i8 of the same shape. It keeps the transpose
before the convolution. The application supplies each raw UINT8 pixel
re-encoded as signed INT8 (`pixel - 128`) in NCHW order. This moves the
input encoding to the host and avoids uploading FP32 data (four bytes per
pixel) and executing the quantization prefix on the device (one byte per
pixel for the new input). The pass does **not** decode images, resize,
letterbox, rearrange HWC to CHW, or quantize arbitrary normalized floats.

## Supplying the input

For an HWC `uint8` image after the model's required resize/letterbox step:

```python
import numpy as np

# Preserve the model's channel order and add a batch dimension.
chw = np.transpose(image, (2, 0, 1))
input_nchw_i8 = (chw.astype(np.int16) - 128).astype(np.int8)[None, ...]
```

Supply `input_nchw_i8` with the compiled input's NCHW shape and i8 dtype.
Do not pass normalized FP32 values or unsigned pixel bytes to an optimized
model: their values and/or tensor type no longer satisfy its input contract.
Check the compiled model signature before choosing a host input format.
This optimization changes only matching inputs; models without this prefix
retain their original input types.

To enable the optimization, compile with:

```shell
torq-compile model.mlir -o model.vmfb \
  --torq-eliminate-input-quantize-prefix
```

Without the flag, the model keeps its original FP32 input interface.

The flag affects compilation, not a runtime setting. It applies to the
TOSA input pipeline, not the Torch, Linalg, or StableHLO input pipelines.
When using `--torq-convert-dtypes`, leave `--torq-convert-io-dtype` off
if the application supplies the signed INT8 input directly.

## Expected benefit and verification

In the evaluation accompanying the pass's introduction, SL2610 yolov8n
model-invoke time improved by about 14–15% at 224, 320, and 640 pixels,
with input DMA reduced by 42–48%. These are measurements for that model
and board, not a guarantee for other workloads. Compare
the compiled input signature and outputs against the FP32-input build
(compiled without the flag) before deploying.

For the recognized pattern the two paths are numerically equivalent: when
the host sends `pixel / 255`, the in-model `×255` recovers the integer
pixel exactly in FP32, so the i8 bytes the device would compute match the
host's `pixel − 128` encoding for every input in `[0, 255]`. Differences
can only appear if the application supplies FP32 values that are not
exactly `pixel / 255` (for example a different normalization or
scaling), so verify numerical equivalence on representative inputs if
your preprocessing deviates from that form. For more on compiler input
types and dtype conversion, see the [Input Guide](input_guide.md).
