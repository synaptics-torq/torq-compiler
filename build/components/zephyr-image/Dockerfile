FROM public.ecr.aws/ubuntu/ubuntu:24.04

ARG ZEPHYR_SDK_VERSION=1.0.0

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        binutils-arm-none-eabi \
        ca-certificates \
        cmake \
        curl \
        device-tree-compiler \
        file \
        g++ \
        gawk \
        gcc \
        git \
        git-lfs \
        gperf \
        make \
        ninja-build \
        openssh-client \
        python3 \
        python3-dev \
        python3-venv \
        tar \
        unzip \
        wget \
        xz-utils && \
    rm -rf /var/lib/apt/lists/*

RUN python3 -c "import sys; assert sys.version_info >= (3, 12), sys.version"

COPY build/components/zephyr-image/requirements.txt /setup/requirements.txt

ENV VIRTUAL_ENV=/opt/zephyr-venv
ENV PATH="/opt/zephyr-venv/bin:${PATH}"
RUN python3 -m venv /opt/zephyr-venv && \
    pip install --no-cache-dir -r /setup/requirements.txt

ENV ZEPHYR_TOOLCHAIN_VARIANT=zephyr
RUN --mount=type=secret,id=srsdk_ssh_key \
    --mount=type=secret,id=srsdk_repository_url \
    --mount=type=bind,source=scripts/zephyr.gitlink,target=/setup/zephyr.gitlink \
    set -eu; \
    mkdir -p /root/.ssh; \
    curl -fsSL -o /tmp/github-meta.json https://api.github.com/meta; \
    python3 -c 'import json; keys = json.load(open("/tmp/github-meta.json"))["ssh_keys"]; print("github.com " + next(k for k in keys if k.startswith("ssh-ed25519 ")))' > /root/.ssh/known_hosts; \
    rm -f /tmp/github-meta.json; \
    export GIT_SSH_COMMAND="ssh -i /run/secrets/srsdk_ssh_key -o IdentitiesOnly=yes -o UserKnownHostsFile=/root/.ssh/known_hosts -o StrictHostKeyChecking=yes"; \
    srsdk_revision="$(tr -d '[:space:]' < /setup/zephyr.gitlink)"; \
    west init -m "$(cat /run/secrets/srsdk_repository_url)" /opt/zephyr-srsdk; \
    cd /opt/zephyr-srsdk; \
    manifest_dir="$(west config manifest.path)"; \
    git -C "$manifest_dir" fetch origin "$srsdk_revision"; \
    git -C "$manifest_dir" checkout --detach "$srsdk_revision"; \
    git lfs install; \
    west update; \
    python3 -m pip install --no-cache-dir -r zephyr/scripts/requirements.txt; \
    rm -rf /root/.cache

RUN cd /opt/zephyr-srsdk && \
    west sdk install --version ${ZEPHYR_SDK_VERSION} --toolchains arm-zephyr-eabi --install-dir /opt/zephyr-sdk && \
    rm -rf /root/.cache && \
    chmod -R a+rwX /opt/zephyr-srsdk && \
    git config --system --add safe.directory '*'
ENV ZEPHYR_SDK_INSTALL_DIR=/opt/zephyr-sdk

ENV ZEPHYR_SRSDK_WORKSPACE=/opt/zephyr-srsdk
