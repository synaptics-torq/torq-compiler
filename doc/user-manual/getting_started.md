# Getting Started

`torq-lab` is the entry point to the Torq compiler and runtime: one command compiles a model, runs
it on the Torq simulator or on a board, checks its outputs and profiles it.

| You want to | Read |
|---|---|
| Run and compile your first model | This page, the tutorial below |
| Install on macOS, pick a release, add optional features | [Installation](installation.md) |
| Do a specific task with `torq-lab`: verify outputs, run on a board, use the emulator, quantize | [torq-lab How-to Guides](torq_lab_howto.md) |
| Understand what `torq-lab` does with your model and where its files go | [How torq-lab Works](torq_lab.md) |
| Look up a command, an option or a file format | [torq-lab Reference](torq_lab_reference.md) |
| Drive `torq-compile` and `torq-run-module` yourself | [Compile and Run with torq-compile and torq-run-module](step_by_step_examples.md) |

## Tutorial: your first model on Torq

In this tutorial you run a MobileNetV2 image classifier that is already compiled for Torq, read
its result, then compile the same model yourself and profile it. Everything runs on the Torq
simulator, on your computer. It takes about 15 minutes.

### Before you start

You need a Linux x86-64 computer with Ubuntu 24.04 or later (or glibc 2.39 or later) and Python
3.12. On macOS, first set up the Linux container described in
[Installation](installation.md#macos).

Create a virtual environment and install the compiler and runtime wheels:

```shell
$ python3 -m venv torq-env
$ source torq-env/bin/activate
$ pip install "torq-compiler[tflite,profile]" torq-runtime
```

The `tflite` extra lets `torq-lab` read TFLite models, and `profile` renders profiles as
Perfetto traces. Check the installation:

```shell
$ torq-lab --help
```

### 1. Run a compiled model

A compiled Torq model is a `.vmfb` file. Download a MobileNetV2 compiled for the SL2610, its
description (`manifest.json`), a sample input and the names of its 1000 classes from Hugging Face:

```shell
$ mkdir mobilenet_v2 && cd mobilenet_v2
$ HF=https://huggingface.co/Synaptics/mobilenet_v2-int8-torq/resolve/main
$ curl -L -o mobilenet_v2-int8.vmfb "$HF/mobilenet_v2-int8.vmfb?download=true"
$ curl -L -o manifest.json "$HF/manifest.json?download=true"
$ curl -L -o sample_input.npy "$HF/sample_input.npy?download=true"
$ curl -L -o labels.json "$HF/labels.json?download=true"
```

Ask `torq-lab` what the model is:

```shell
$ torq-lab inspect mobilenet_v2-int8.vmfb
VMFB: mobilenet_v2-int8.vmfb
Function: main [manifest.json]
Inputs: ['1x224x224x3xi8'] [manifest.json]
Outputs: ['1x1000xi8'] [manifest.json]
Chip: SL2610
...
```

The model takes one 224×224 RGB image (`1x224x224x3xi8`: int8 values, channels last) and returns
1000 scores, one per class. `inspect` read this from `manifest.json`.

Run it on the sample input:

```shell
$ torq-lab run mobilenet_v2-int8.vmfb --input-npy sample_input.npy
Ran model; manifest: mobilenet_v2-int8-run/manifest.json
run: ok
  run: 6.84s
  target: sim
  inputs: npy: ['sample_input.npy']
  ...
```

`target: sim` means the model ran on the Torq simulator, which computes what the NPU computes,
bit for bit. It is much slower than the NPU: the time shown is the simulator's, not the
hardware's.

### 2. Read the result

`torq-lab` wrote everything it produced into the work directory `mobilenet_v2-int8-run/`. The
output is the raw tensor `outputs/output_0.bin`. Print the five best classes:

```shell
$ python - <<'EOF'
import json
import numpy as np

labels = json.load(open("labels.json"))["labels"]
scores = np.fromfile("mobilenet_v2-int8-run/outputs/output_0.bin", dtype=np.int8)
for i in np.argsort(scores)[::-1][:5]:
    print(f"{scores[i]:5d}  {labels[i]}")
EOF
    9  tabby, tabby cat
  -90  tiger cat
 -117  Persian cat
 -124  Egyptian cat
 -126  doormat, welcome mat
```

The sample image is a photo of a tabby cat: the model's best guesses are cats. The scores are int8
values; the higher, the more likely.

### 3. Compile the model

Now compile MobileNetV2 yourself, from its TFLite source:

```shell
$ curl -L -o MobileNetV2_int8.tflite \
    "https://huggingface.co/Synaptics/MobileNetV2/resolve/main/MobileNetV2_int8.tflite?download=true"
$ torq-lab compile MobileNetV2_int8.tflite
Compiled: MobileNetV2_int8-run/MobileNetV2_int8.vmfb
compile: ok
  compile: 2.59s
  ...
```

`torq-lab` converted the TFLite model to the compiler's input format, then compiled it for the
default chip, SL2610. Run your model on the same input:

```shell
$ torq-lab run MobileNetV2_int8-run/MobileNetV2_int8.vmfb --input-npy sample_input.npy
```

Run the Python snippet of step 2 again, with `MobileNetV2_int8-run/outputs/output_0.bin`: the
classes are the same as with the downloaded model.

`run` also accepts the TFLite file directly: it compiles it first when needed.

### 4. Profile the model

`profile` compiles the model with profiling on, runs it, and writes a timeline of what the NPU did:

```shell
$ torq-lab profile MobileNetV2_int8.tflite --input-npy sample_input.npy
Profiled (annotated: MobileNetV2_int8-run_a2a0ff25/profiles/20261127T145549925644Z/perfetto_viewer.html); ...
profile: ok
  ...
  profile: annotated
```

`MobileNetV2_int8-run` already holds the run of step 3, so `profile` writes into a new work
directory, with a suffix: each run keeps its own files. Open the `perfetto_viewer.html` it prints
in a browser, or drag the `trace.pb` of the same directory onto
[ui.perfetto.dev](https://ui.perfetto.dev). Each row
is a unit of the NPU (DMA, slices, CSS); each block, an operation of the model. See
[Performance Profiling](profiling.md) for what the timeline shows.

### What you did

You ran a compiled model on the Torq simulator, read its result, compiled the same model from
TFLite, and profiled it. The same commands run the model on a board: add
`--runtime-hw-type astra_machina --remote <board address>` (see
[Run on a board](torq_lab_howto.md#run-a-model-on-a-board)).

Next:

- [Classify your own picture](input_guide.md#converting-images-to-npy-or-bin): convert it with
  `torq-image-to-tensor`, then subtract 128 for this model's int8 input
- [Check a model's outputs against a reference](torq_lab_howto.md#check-the-outputs-of-a-model)
- [Compile an ONNX model](torq_lab_howto.md#compile-a-model), and
  [what to do when it doesn't compile](debugging_compile_errors.md)
- [Choose where each operation runs (NPU, CSS, host)](torq-gen-config.md)
- [Compile for SR200 or a custom configuration](custom_hw.md)
