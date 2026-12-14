FROM public.ecr.aws/ubuntu/ubuntu:24.04

RUN apt-get update && \
    DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        clang \
        curl \
        git \
        openjdk-21-jdk \
        patch \
        pkg-config \
        python3 \
        unzip \
        zip \
        zlib1g-dev && \
    rm -rf /var/lib/apt/lists/*

RUN arch="$(dpkg --print-architecture)" && \
    case "$arch" in \
        amd64) sha256=37c6c243a5a0d2cb6a16a74012c108c47ae9eb5c0455251881e66e7f393a4ce1 ;; \
        arm64) sha256=202bd85dfd6b427187ffa0cf4892dbae7796ddd37a66f69c75519260492c4aaf ;; \
        *) echo "Unsupported Bazelisk architecture: $arch" >&2; exit 1 ;; \
    esac && \
    curl --fail --location --silent --show-error \
        "https://github.com/bazelbuild/bazelisk/releases/download/v1.31.0/bazelisk-linux-${arch}" \
        --output /usr/local/bin/bazel && \
    echo "$sha256  /usr/local/bin/bazel" | sha256sum --check - && \
    chmod 0755 /usr/local/bin/bazel
