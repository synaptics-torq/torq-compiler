FROM public.ecr.aws/ubuntu/ubuntu:24.04

COPY scripts/install_astra_dependencies.sh /setup/scripts/install_astra_dependencies.sh
COPY scripts/astra_toolchain.env /setup/scripts/astra_toolchain.env
COPY scripts/install_toolchain.sh /setup/scripts/install_toolchain.sh

RUN /setup/scripts/install_astra_dependencies.sh && \
    /setup/scripts/install_toolchain.sh /opt/synaptics/astra/toolchain && \
    rm -rf /var/lib/apt/lists/*

COPY requirements_astra.txt /setup/requirements_astra.txt
COPY scripts/configure_astra_python.sh /setup/scripts/configure_astra_python.sh
RUN bash /setup/scripts/configure_astra_python.sh /workspace/venv /workspace/build && rm -rf /root/.cache

ENV PATH="/workspace/venv/bin:$PATH"
