# Installation

The Torq compiler and runtime are two Python wheels:

| Wheel | Provides | Published for |
|---|---|---|
| `torq-compiler` | `torq-lab`, `torq-compile`, `torq-gen-config` and the model tools | Linux x86-64 |
| `torq-runtime` | `torq-run-module`, the runtime Python API and the Torq simulator | Linux x86-64 (with the simulator) and Linux aarch64 (boards) |

```{important}
On Linux x86-64, the wheels need Ubuntu 24.04 or later, or another distribution with glibc 2.39 or
later. On older releases, pip does not install them.
```

Install both on the computer where you compile and simulate models. A board only needs
`torq-runtime`, or the runtime installed by `torq-lab boards setup` (see
[Run a model on a board](torq_lab_howto.md#run-a-model-on-a-board)).

## Install the latest release

```shell
$ python3 -m venv torq-env
$ source torq-env/bin/activate
$ pip install torq-compiler torq-runtime
```

A virtual environment keeps these packages apart from the system Python. Recent Ubuntu and Debian
releases refuse `pip install` outside of one.

## Add optional features

Some features need extra packages. Install them with the extras of `torq-compiler`:

| Extra | Needed for |
|---|---|
| `onnx` | ONNX models: import, `verify` against the ONNX model, `gen_config`, `quantize`, `analyze`, `convert_dtype` |
| `tflite` | TFLite models (installs `tosa-converter-for-tflite`) |
| `tf` | `convert_static` (TFLite dynamic shapes to static) and TensorFlow SavedModel import |
| `profile` | Annotated profiles and Perfetto traces |
| `image` | `torq-image-to-tensor` (images to input tensors) |
| `all` | All of the above |

Combine them as needed:

```shell
$ pip install "torq-compiler[onnx,tflite,profile]"
```

A command that needs a missing extra stops with an error that names the package to install.

## Install a specific release

Releases from 2.2.1 on are on PyPI ([torq-compiler](https://pypi.org/project/torq-compiler/),
[torq-runtime](https://pypi.org/project/torq-runtime/)). Pin the same version for both wheels:

```shell
$ pip install torq-compiler==2.3.1 torq-runtime==2.3.1
```

A model compiled with one release may not load in the runtime of another: compile and run with
the same release.

Older releases are on the [GitHub Releases](https://github.com/synaptics-torq/torq-compiler/releases)
page. Replace `<version>` with the release:

```shell
$ curl -LO https://github.com/synaptics-torq/torq-compiler/releases/download/<version>/torq_compiler-<version>-cp312-cp312-manylinux_2_28_x86_64.whl
$ curl -LO https://github.com/synaptics-torq/torq-compiler/releases/download/<version>/torq_runtime-<version>-cp312-cp312-manylinux_2_28_x86_64.whl
$ pip install torq_compiler-<version>-cp312-cp312-manylinux_2_28_x86_64.whl torq_runtime-<version>-cp312-cp312-manylinux_2_28_x86_64.whl
```

## macOS

No macOS wheel exists yet. Run the Linux wheels in an x86-64 Ubuntu container, with
[Colima](https://github.com/abiosoft/colima) as a lightweight Docker environment:

1. Install Docker and Colima with [Homebrew](https://brew.sh):

   ```shell
   $ brew install docker colima
   ```

2. Start the virtual machine that runs the containers. Give it enough CPUs and memory for your
   models (the default, 2 CPUs and 2 GiB, is too little to compile large models):

   ```shell
   $ colima start --cpu 4 --memory 4
   ```

3. Start an Ubuntu container that shares the current directory with macOS:

   ```shell
   $ docker run --rm -it --platform linux/amd64 -v $(pwd):$(pwd) -w $(pwd) -u root:$(id -g) ubuntu:24.04 bash
   ```

   `--platform linux/amd64` is needed because the compiler wheel is x86-64 only.
   `-u root:$(id -g)` gives the files you create in the shared directory your macOS group, so
   you can still read and write them from macOS.

4. In the container, install Python:

   ```shell
   $ apt-get update && apt-get install -y curl python3 python3-pip python3-venv
   ```

5. Continue with [Install the latest release](#install-the-latest-release), in the container.
