FROM public.ecr.aws/ubuntu/ubuntu:24.04

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        android-sdk-libsparse-utils \
        bc \
        binutils-arm-linux-gnueabihf \
        bison \
        build-essential \
        ca-certificates \
        cpio \
        curl \
        e2fsprogs \
        flex \
        gcc-aarch64-linux-gnu \
        git \
        gzip \
        libelf-dev \
        libssl-dev \
        lz4 \
        openssh-client \
        perl \
        python3 \
        tar \
        unzip \
        zstd && \
    rm -rf /var/lib/apt/lists/*
