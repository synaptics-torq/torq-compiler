FROM public.ecr.aws/ubuntu/ubuntu:24.04

# adb and the qemu runtime libraries are used to run the tests on an emulated Astra SL board
# whose device model server drives the FPGA

RUN apt-get update && \
    apt-get install -y cmake lld clang llvm wget curl git git-lfs sudo openssh-server vim unzip \
        python3-pip python3-dev python3-venv python3-setuptools zip build-essential python3-venv python3-wheel docker.io && \
    apt-get install -y adb libgl1 libglib2.0-0t64 libpixman-1-0 libcap2 libcap-ng0 libslirp0 libfdt1 libattr1 libusb-1.0-0 && \
    rm -rf /var/lib/apt/lists/*

RUN git clone --depth=1 https://github.com/aws/aws-fpga.git && \
    cd aws-fpga && \
    bash -c "source ./sdk_setup.sh" && \
    rm -rf aws-fpga

RUN curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip" && \
    unzip awscliv2.zip && ./aws/install && rm -rf awscliv2.zip && rm -rf /root/.cache

# this is taken from the "Create new action runner screen in GitHub organization settings" page
ARG GH_RUNNER_VERSION=2.338.2
ARG GH_RUNNER_HASH=baebf204307bac6193480852732f0aba2ae97b6c5597c244f4d5558390147c40

RUN mkdir /actions-runner && cd /actions-runner && \
    curl -o actions-runner-linux-x64-${GH_RUNNER_VERSION}.tar.gz -L https://github.com/actions/runner/releases/download/v${GH_RUNNER_VERSION}/actions-runner-linux-x64-${GH_RUNNER_VERSION}.tar.gz && \
    echo "${GH_RUNNER_HASH}  actions-runner-linux-x64-${GH_RUNNER_VERSION}.tar.gz" | shasum -a 256 -c && \
    tar xzf ./actions-runner-linux-x64-${GH_RUNNER_VERSION}.tar.gz && \
    rm actions-runner-linux-x64-${GH_RUNNER_VERSION}.tar.gz

COPY requirements.txt /code/requirements.txt

RUN python3 -m venv /workspace/venv

ENV PATH="/workspace/venv/bin:$PATH"

RUN /workspace/venv/bin/pip install -r /code/requirements.txt && \
    /workspace/venv/bin/pip install boto3 && \
    /workspace/venv/bin/python -c "import cv2" && \
    rm -rf /root/.cache

# archive.sha256: the hash of the archive each directory was extracted from (the one Forge records),
# which stands for its files in the emulator version (torq.lab.emulator.ARCHIVE_HASH_FILE), so that
# emulator start doesn't hash the 5 GB disk image
RUN --mount=type=bind,source=docker-artifacts,target=/tmp/emulator-artifacts \
    mkdir -p /opt/emulator/qemu /opt/emulator/tests/astra_sl_linux && \
    tar -xzf /tmp/emulator-artifacts/qemu.tar.gz --strip-components=1 -C /opt/emulator/qemu && \
    ln -s qemu/bin /opt/emulator/build && \
    tar -xzf /tmp/emulator-artifacts/astra-image.tar.gz -C /opt/emulator/tests/astra_sl_linux && \
    sha256sum /tmp/emulator-artifacts/qemu.tar.gz | cut -d' ' -f1 > /opt/emulator/qemu/archive.sha256 && \
    sha256sum /tmp/emulator-artifacts/astra-image.tar.gz | cut -d' ' -f1 > /opt/emulator/tests/astra_sl_linux/archive.sha256 && \
    /opt/emulator/qemu/bin/qemu-system-aarch64 --version && \
    test -x /opt/emulator/tests/astra_sl_linux/run.sh && \
    test -s /opt/emulator/tests/astra_sl_linux/linux && \
    test -s /opt/emulator/tests/astra_sl_linux/initramfs.cpio.gz && \
    test -s /opt/emulator/tests/astra_sl_linux/astra_sl_image/eMMCimg/rootfs.subimg

COPY scripts/start-fpga-runner.sh /usr/local/bin/start-fpga-runner
RUN chmod +x /usr/local/bin/start-fpga-runner

ENTRYPOINT ["/usr/local/bin/start-fpga-runner"]
