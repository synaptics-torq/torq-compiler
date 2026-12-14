FROM public.ecr.aws/ubuntu/ubuntu:24.04

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        bc \
        binutils-arm-linux-gnueabihf \
        bison \
        build-essential \
        ca-certificates \
        flex \
        gcc-aarch64-linux-gnu \
        git \
        gzip \
        libelf-dev \
        libssl-dev \
        openssh-client \
        perl \
        python3 \
        tar && \
    rm -rf /var/lib/apt/lists/*
