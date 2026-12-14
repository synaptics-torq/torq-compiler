FROM public.ecr.aws/ubuntu/ubuntu:24.04

COPY scripts/install_dependencies.sh /setup/scripts/install_dependencies.sh

RUN /setup/scripts/install_dependencies.sh && rm -rf /var/lib/apt/lists/*

ENV PATH="/workspace/venv/bin:$PATH"

ARG SCCACHE_VERSION=0.20.1
RUN wget https://github.com/mozilla/sccache/releases/download/v${SCCACHE_VERSION}/sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz && \
    tar -xf sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz && \
    mv sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl/sccache /usr/local/bin/sccache && \
    rm -rf sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl.tar.gz sccache-v${SCCACHE_VERSION}-x86_64-unknown-linux-musl

RUN curl "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "awscliv2.zip" && \
    unzip -q awscliv2.zip && ./aws/install && rm -rf awscliv2.zip /root/.cache

COPY scripts/configure_python.sh /setup/scripts/configure_python.sh
COPY requirements.txt /setup/requirements.txt

COPY third_party/iree/integrations/tensorflow/python_projects/iree_tf \
    /setup/third_party/iree/integrations/tensorflow/python_projects/iree_tf
COPY third_party/iree/integrations/tensorflow/python_projects/iree_tflite \
    /setup/third_party/iree/integrations/tensorflow/python_projects/iree_tflite

RUN /setup/scripts/configure_python.sh /workspace/venv /workspace/build && rm -rf /root/.cache
