# Compile and Run with torq-compile and torq-run-module

This guide is for advanced users who drive the compiler and the runtime tools themselves: it
converts, compiles and runs models with `torq-compile` and `torq-run-module`, the tools that
`torq-lab` calls. For most tasks, `torq-lab` is simpler: see [Getting Started](getting_started.md).

Install the compiler and runtime wheels first, as described in [Installation](installation.md).

## Prepare Model (Convert to MLIR)

Before compiling, your model must be converted to MLIR. See [Model Conversion](./model_conversion.md) for full instructions on each framework.

Here is a quick summary of conversion commands:

**TFLite:**
```{code} shell
$ tosa-converter-for-tflite path/to/model.tflite --bytecode -o model.mlirbc
```

**ONNX:**
```{code} shell
$ python -m iree.compiler.tools.import_onnx path/to/model.onnx -o model.mlir --data-prop
```

**Torch:**
See {ref}`Convert Torch Model to MLIR <convert-torch-model-to-mlir>` for the Python-based conversion workflow.

## Compile for Device

Use `torq-compile` to compile the MLIR model into a Torq runtime executable (`.vmfb`).

The key flags are:

| Flag | Description |
|------|-------------|
| `--iree-input-type=<type>` | Specifies the MLIR dialect of the input file. See table below. |
| `-o <file>.vmfb` | Output path for the compiled model. |

**Input types by source framework:**

| Source Framework | Input Type | Typical File Extension |
|-----------------|------------|----------------------|
| Auto (default) | `auto` | all |
| TFLite | `tosa-torq` | `.mlir` |
| ONNX | `onnx-torq` | `.mlir` |
| Torch | `torch-torq` | `.mlir` |
| Linalg | `linalg-torq` | `.mlir` |

```{note}
Input type defaults to `auto`, which defers input type detection and conversion to the compiler. This behavior can be overridden by manually specifying `--iree-input-type`.
```

### Example: TFLite model (MobileNetV2)

**Model Source:** The MobileNetV2 model is generated from `tf.keras.applications` and quantized to int8 with random calibration data. Download the TFLite model before running the conversion example.

```{code} shell
# Download the TFLite model from Hugging Face
$ curl -L https://huggingface.co/Synaptics/MobileNetV2/resolve/main/MobileNetV2_int8.tflite?download=true -o MobileNetV2_int8.tflite

# Convert TFLite to TOSA
$ tosa-converter-for-tflite MobileNetV2_int8.tflite --bytecode -o mobilenetv2.mlirbc

# Compile for device
$ torq-compile mobilenetv2.mlirbc -o mobilenetv2.vmfb
```

### Example: ONNX model

```{code} shell
# Convert ONNX to MLIR
$ python -m iree.compiler.tools.import_onnx path/to/model.onnx -o model.mlir --data-prop

# Compile for device
$ torq-compile model.mlir -o model.vmfb
```

## Run Inference on Torq

Use the compiled model with `torq-run-module` to run inference:

```{code} shell
$ torq-run-module \
    --module=mobilenetv2.vmfb \
    --function=main \
    --input="1x224x224x3xi8=1"
```

```{note}
To use an actual image as input, preprocess the image and save it as a NumPy array (`.npy` file). Then provide the path to the `.npy` file as input, as described in the {ref}`image conversion section <converting-images-to-npy-or-bin>`.
```

### Using the Python Bindings

You can also run inference programmatically using the `torq-runtime` Python package:

```python
from torq.runtime import VMFBInferenceRunner

runner = VMFBInferenceRunner("mobilenetv2.vmfb", device_uri="torq")
outputs = runner.infer(inputs)
print(f"Inference took {runner.infer_time_ms} ms")
```

The `VMFBInferenceRunner` class supports options such as `function` and `load_method`. See the [Torq Runtime](./torq_runtime.md) page for the full API reference (Python and C/C++).

## Compiling for Host (Simulation)

To compile for the current host machine (e.g., for testing without device hardware), add simulator-specific flags:

```{code} shell
$ torq-compile mobilenetv2.mlirbc \
    --torq-target-host-triple=native \
    -o mobilenetv2.vmfb
```

## Handling Unsupported Operations

For information about handling unsupported operations and CSS fallback, see [Handling Unsupported Ops](./css_host_fallback.md).