# Build and setup

## Prerequisites

The recommended development is a native Ubuntu 24.04 machine or WSL 2 with an Ubuntu 24.04 image.

## Download the code

1. Ensure you have both `git` and `git-lfs` pre-installed on your machine:

   ```{code} shell
   $ git lfs --version
   ```

2. Clone the root repository:

   ```{code} shell
   $ git clone https://github.com/synaptics-torq/torq-compiler.git
   ```

3. Go to the directory that was cloned:

    ```{code} shell
    $ cd torq-compiler
    ```

4. Clone the required submodules (some submodules are not necessary for the build):

   ```{code} shell
   $ scripts/checkout_submodules.sh   
   ```

## Install required system packages

If you are using an Ubunutu 24.04 environment you can install system packages required for the build with the following command: 

   ```{code} shell
   $ scripts/install_dependencies.sh
   ```
If you are using a different environment you can use a Docker image:

1. Log-in to the GitHub docker registry

   ```{code} shell
   $ echo $CR_PAT | docker login ghcr.io -u $GITHUB_USERNAME --password-stdin
   ```

   You can use your GitHub username and a GitHub personal *classic* access token as password.
   The access token must be configured with the following permissions: read:packages, repo
   The $CR_PAT varible must be set to the github access token.

   Please refer to [Github documentation for the creation and usage of a
   personal access token](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens#creating-a-personal-access-token-classic).
   
   Please refer to the official docker documentation to install docker on your machine.
   Some hints for linux, Windows and MacOS are also available in the [SyNAP guide](https://synaptics-synap.github.io/doc/v/latest/docs/manual/working_with_models.html#installing-docker).

2. Start a development container with access to the current directory and your ssh configuration:

   **Note:** To build and mount volumes correctly, Docker needs access to the entire `torq-compiler` project directory. Running this command from the parent directory allows Docker to mount the full project directory inside the container.

   ```{code} shell
   $ cd .. && torq-compiler/scripts/dev.sh
   ```

   In alternative you can customize the docker execution with an alias such as the one in the example here below:

   ```{code} shell
   $ alias torq-dev='docker run -it --rm -u $(id -u):$(id -g) -v $MOUNT_PATH:$MOUNT_PATH -w $(pwd) -e PATH=$VENV_PATH:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin -e CCACHE_DIR=$CCACHE_PATH -e HOME=$HOME_PATH -e IREE_BUILD_DIR=$BUILD_PATH -e ADB_SERVER_SOCKET=tcp:host.docker.internal:5037 ghcr.io/synaptics-torq/torq-compiler/builder'
   ```

   where the variables have the following meaning:
   ``$MOUNT_PATH`` root directory to be mounted inside the docker container
   ``$VENV_PATH`` path to the ``bin`` directory inside the python virtual env to be used
   ``CCACHE_PATH`` path to the ``ccache`` working directory
   ``HOME_PATH`` path to the home directory (some utilities store info inside the home dir)
   ``BUILD_PATH`` path to the build directory (if not using the default ``iree-build``)

   The alias can then be used directly to start the torq development environment:

   ```{code} shell
   $ torq-dev
   ```
   
   Some tests download items from HuggingFace, in order for this to work you have to login
   to HuggingFace as well. This has to be done only once using an HuggingFace token,
   the registration information will be stored inside the ``$HOME_PATH`` directory:
   
   ```{code} shell
   hf auth login --token $HF_PAT
   ```
   
   where ``$HF_PAT`` is the personal access token received from HuggingFace.
   
   The docker comes with ``adb`` preinstalled and it is possible to use it to connect
   to an astra board via TCP/IP or USB.

3. Inside the container, go to the `torq-compiler` directory and continue with the build steps:

   ```{code} shell
   $ cd torq-compiler
   ```

## Download pre-built or build mpact library

To enable CSS simulation on the host you need the mpact library.

You can obtain the pre-built library for Linux (x86_64) or macOS (arm64) compatible
with the code in main branch with the following steps:

1. (optional) If you work on a private fork setup gh client tool the (see [official documentation](https://github.com/cli/cli/blob/trunk/docs/install_linux.md#installing-gh-on-linux-and-bsd])).

2. (optional) Log in to github:

   ```{code} shell
   $ gh auth login
   ```

3. Download mpact and uncompress library:

   ```{code} shell
   ./scripts/setup_mpact.sh
   ```

   To use the library built by a CI run instead, pass its `mpact` (Linux) or `mpact-macos`
   artifact: `./scripts/setup_mpact.sh mpact-macos.zip`.

To build mpact from sources use the following steps:

1. Check out the `third_party/coralnpu/mpact` submodule, which points to the
   commit built by CI:

   ```{code} shell
   git submodule update --init third_party/coralnpu/mpact
   ```

2. Install bazelisk (see the [official documentation](https://github.com/bazelbuild/bazelisk))

3. Build MPACT with bazel:

   ```{code} shell
   cd third_party/coralnpu/mpact
   bazel build sim/hw_sim:libcoralnpu_simulator_mpact.so
   ```

In order to use the manually built version of mpact set the following CMake
variables in the CMakeCache.txt file of the tree you will create in the next 
step as follows:

```{code} shell
TORQ_MPACT_SIMULATOR_INC_DIR:PATH=YOUR_TORQ_DIR/third_party/coralnpu/mpact/sim/hw_sim
TORQ_MPACT_SIMULATOR_LIB:FILEPATH=YOUR_TORQ_DIR/third_party/coralnpu/mpact/bazel-bin/sim/hw_sim/libcoralnpu_simulator_mpact.so
```

## Download pre-built QEMU and Astra SL image

To run the Astra SL QEMU machine, install its system dependencies (QEMU needs some that
an older install may lack), then download the pre-built QEMU binary and prepared Astra SL
image. From the repository root:

```{code} shell
$ sudo ./scripts/install_dependencies.sh
$ export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
$ python3 -m torq.lab emulator install
$ python3 -m torq.lab emulator image pull astra-sl
```
 For a private fork, set `GITHUB_TOKEN` to a token with read access to the 
 repository's contents, or authenticate with `gh auth login`.

To use QEMU and the guest image from a specific GitHub Actions run, pass
`--run RUN_ID` to both commands.

To run the tests on emulated boards:

1. Start the emulator; add `--num-instances N` for N boards, to run tests in parallel:

   ```{code} shell
   $ torq-lab emulator start
   ```

2. Point pytest to the emulated boards. Disconnect any physical board first: `acquire` takes
   every board that `adb devices` lists.

   ```{code} shell
   $ torq-lab boards acquire
   ```

3. Install the kernel driver and the runtime on the boards. Do this after each emulator start:

   ```{code} shell
   $ torq-lab boards setup
   ```

`pytest` then sends the tests to the emulated boards, with no extra option. To work on a board
itself, use `adb shell` or its serial console, `torq-lab emulator serial`.

To build QEMU from sources instead, use the following steps:

```{code} shell

$ sudo ./scripts/install_dependencies.sh

$ git submodule update --init --depth=1 third_party/qemu

$ ./scripts/build_fpga_lib.sh  # Only on Linux

$ ./scripts/setup_mpact.sh

$ ./scripts/configure_qemu.sh

$ ./scripts/build_qemu.sh

```

See [Run a model on the emulator](../user-manual/torq_lab_howto.md#run-a-model-on-the-emulator)
and the [emulator reference](../user-manual/torq_lab_reference.md#emulator) for local archives,
custom ports, and other options.

## Build compiler and runtime for host

1. Setup a python virtual environment with the packages required for development:

   ```{code} shell
   $ scripts/configure_python.sh ../venv ../iree-build
   ```
   The first parameter is the location of the venv and the second is the location
   where the build will be performed so that the build outputs can be pre-enabled
   in the environment. 

2. Activate the environment:

   ```{code} shell
   $ source ../venv/bin/activate   
   ```

3. (optional but strongly suggested) Setup `ccache` as follows::

    If running inside a docker be sure the CCACHE_DIR is configured correctly, eg:
    ```{code} shell
    export CCACHE_DIR=../iree-build/ccache
    ```
    This can be configured when the docker image is started using the `-e` option.

    Initialize the ccache:
    ```{code} shell
    $ ccache --max-size=20G
    ```

4. Setup the build system with the following command line:

    ```{code} shell
    $ scripts/configure_build.sh ../iree-build
    ```

4. Build the Torq compiler and the runtime:

    ```{code} shell
    $ cmake --build ../iree-build/ --target torq
    ```

   Building IREE from source may take several hours, especially on a typical laptop, due to the project's size and complexity.

## Build runtime for target

To cross-compile the runtime for an embedded target, first install the Astra toolchain:

```{code} shell
$ scripts/install_toolchain.sh /opt/synaptics/astra/toolchain
```

You can install the toolchain at any path. If you use a custom path, pass that same location as the optional 5th argument to `scripts/configure_soc_build.sh`.

After the prerequisite is complete, choose one of the following flows.

### Flow A: reuse an existing host build

Use this flow if you already built host artifacts in `../iree-build` from the previous section.

1. Configure the cross-compile build:

   ```{code} shell
   $ scripts/configure_soc_build.sh ../iree-build-soc ../iree-build astra_machina poky
   ```

   If using a custom toolchain install path:

   ```{code} shell
   $ scripts/configure_soc_build.sh ../iree-build-soc ../iree-build astra_machina poky /path/to/toolchain
   ```

2. Build the target runtime:

   ```{code} shell
   $ cmake --build ../iree-build-soc/ --target torq-run-module
   ```

### Flow B: runtime-only (without a full host compiler build)

Use this flow when you only need target runtime artifacts.

1. Setup Astra python environment:

   ```{code} shell
   $ scripts/configure_astra_python.sh ../venv ../iree_build
   $ source ../venv/bin/activate
   ```

2. (optional but strongly suggested) Setup `ccache`:

   ```{code} shell
   $ export CCACHE_DIR=../iree_build/ccache
   $ ccache --max-size=20G
   ```

3. Build the host-only tool `iree-flatcc-cli` required by the cross-build:

   ```{code} shell
   $ mkdir -p ../iree_build
   $ cmake -S . -B ../iree_build -G Ninja -DIREE_BUILD_HOST_TOOLS=ON -DIREE_BUILD_COMPILER=ON
   $ cmake --build ../iree_build --target iree-flatcc-cli -j"$(nproc)"
   ```

4. Configure and build the target runtime:

   ```{code} shell
   $ scripts/configure_soc_build.sh ../iree-build-soc ../iree_build astra_machina poky
   $ cmake --build ../iree-build-soc/ --target torq-run-module
   ```

   If using a custom toolchain install path:

   ```{code} shell
   $ scripts/configure_soc_build.sh ../iree-build-soc ../iree_build astra_machina poky /path/to/toolchain
   $ cmake --build ../iree-build-soc/ --target torq-run-module
   ```

The statically linked ``torq-run-module`` is available in ``../iree-build-soc/third_party/iree/tools/torq-run-module``.

### Flow C: clang and the Astra sysroot (macOS)

The Astra toolchain only runs on x86-64 Linux. On another host, macOS included, clang and lld
build the runtime against the toolchain's target sysroot (the headers and libraries of the board
image), packaged as `astra-sysroot.tgz`. This flow builds `torq-run-module` without the Python
bindings.

1. Get the package, in either way:

   - Download the sysroot from the latest `snapshot` release (requires the GitHub CLI and access
     to the repository):

     ```shell
     $ scripts/setup_astra_sysroot.sh --from-ci
     ```

     To save it elsewhere, add `--package-path <tgz>`.
   - Make it from the Astra toolchain installer, without installing the toolchain. The script
     downloads the installer (about 2.3 GB, or pass it with `--installer`), checks its MD5,
     unpacks the parts of the target sysroot that the build uses (about 170 MB) and packs them
     into `third_party/runtimes-prebuilt/astra-sysroot/astra-sysroot.tgz`:

     ```shell
     $ scripts/setup_astra_sysroot.sh
     ```

     CI builds the package with the `astra-sysroot` component and attaches it to snapshot and
     version releases. The toolchain release is set in `scripts/astra_toolchain.env`, for this
     script and for `scripts/install_toolchain.sh`.

2. Build the target runtime (needs `brew install llvm lld` and the host tools of a host build,
   see Flow B step 3):

   ```shell
   $ scripts/build_astra_runtime_macos.sh --host-build-dir ../iree-build
   ```

   The script configures a build with `scripts/toolchain.aarch64-astra.cmake` in
   `tmp/astra-runtime-macos/build`, and builds `runtime/tools/torq-run-module` there.

To test a runtime change on a board or on the emulator, deploy that runner with
`torq-lab boards setup --local-runner-path` (see [](testing_howto.md)).

## Build the kernel module

 You can build the kernel module required for the NPU as follows:

1. Prepare the kernel build dependencies (from GitHub by default):

   ```shell
   $ scripts/setup_soc_ko_build_deps.sh
   ```

   To use the internal Gerrit repositories instead of GitHub, add the `--use-gerrit` flag:

   ```shell
   $ scripts/setup_soc_ko_build_deps.sh --use-gerrit
   ```

2. Build the kernel module:

   ```shell
   $ cmake --build ../iree-build-soc/ --target torq_kernel_module
   ```

The resulting kernel module (`.ko`) file will be available in ```../iree-build-soc/third_party/iree/runtime/plugins/TORQ/torq_hw/hal/SL2610```

> **Note:** To force a rebuild of the kernel artifacts, run:
> `rm ../third_party/runtimes-prebuilt/soc-kernel/syna-kernel-artifacts.tgz`
