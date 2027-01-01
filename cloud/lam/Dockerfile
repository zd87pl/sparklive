# SPDX-License-Identifier: Apache-2.0
# One-shot 3D Gaussian Head avatar generator using Alibaba aigc3d/LAM + Blender 4.0.2
# Exports OpenAvatarChat-compatible avatar.zip (offset.ply, animation.glb, skin.glb, vertex_order.json).
#
# Build example:
#   # Place fbx-2020.3.4-cp310-cp310-manylinux1_x86_64.whl in cloud/lam/ OR pass --build-arg FBX_WHEEL_URL=<url>
#   docker build -t sparklive-lam:latest cloud/lam

FROM nvidia/cuda:12.1.1-cudnn8-devel-ubuntu22.04

ARG DEBIAN_FRONTEND=noninteractive
ARG BLENDER_VERSION=4.0.2
ARG LAM_REF=main
ARG FBX_WHEEL_NAME=fbx-2020.3.4-cp310-cp310-manylinux1_x86_64.whl
ARG FBX_WHEEL_URL=""
ARG SAMPLE_OAC_URL=https://virutalbuy-public.oss-cn-hangzhou.aliyuncs.com/share/aigc3d/data/LAM/sample_oac.tar

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    CUDA_HOME=/usr/local/cuda \
    PATH="/usr/local/cuda/bin:${PATH}" \
    LD_LIBRARY_PATH="/usr/local/cuda/lib64:${LD_LIBRARY_PATH}" \
    LAM_DIR=/opt/LAM \
    BLENDER_PATH=/usr/local/bin/blender

# System packages, Python 3.10, and runtime libraries required by Blender, OpenCV, and OpenGL headless rendering.
RUN apt-get update && apt-get install -y --no-install-recommends \
      python3.10 \
      python3.10-dev \
      python3.10-venv \
      python3-pip \
      git \
      wget \
      curl \
      ca-certificates \
      build-essential \
      cmake \
      ninja-build \
      ffmpeg \
      libgl1 \
      libglib2.0-0 \
      libegl1 \
      libxi6 \
      libxrender1 \
      libxkbcommon0 \
      libsm6 \
      libxext6 \
      libxfixes3 \
      libxxf86vm1 \
      libxcursor1 \
      libxinerama1 \
      xz-utils \
      unzip \
    && ln -sf /usr/bin/python3.10 /usr/bin/python \
    && ln -sf /usr/bin/python3.10 /usr/bin/python3 \
    && python3 -m pip install --upgrade pip setuptools wheel \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CUDA 12.1 stack first so LAM CUDA extensions compile cleanly.
RUN pip install \
      torch==2.3.1+cu121 \
      torchvision==0.18.1+cu121 \
      torchaudio==2.3.1+cu121 \
      --index-url https://download.pytorch.org/whl/cu121

# Install Blender 4.0.2 headless binary.
RUN wget -qO /tmp/blender.tar.xz \
      "https://download.blender.org/release/Blender4.0/blender-${BLENDER_VERSION}-linux-x64.tar.xz" \
    && mkdir -p /opt/blender \
    && tar -xf /tmp/blender.tar.xz -C /opt/blender --strip-components=1 \
    && ln -sf /opt/blender/blender /usr/local/bin/blender \
    && rm -f /tmp/blender.tar.xz \
    && blender --version

# Clone Alibaba aigc3d/LAM and install Python requirements + export helpers.
RUN git clone --depth 1 --branch "${LAM_REF}" https://github.com/aigc3d/LAM.git "${LAM_DIR}" \
    && pip install -r "${LAM_DIR}/requirements.txt" \
    && pip install patool pathlib omegaconf huggingface_hub

# Install Autodesk FBX Python SDK wheel (fbx-2020.3.4-cp310-cp310-manylinux1_x86_64.whl).
# Supply the wheel either via build context (./fbx-2020.3.4-cp310-cp310-manylinux1_x86_64.whl)
# or via --build-arg FBX_WHEEL_URL=<direct-download-url>.
WORKDIR /tmp/fbx
COPY . /tmp/buildctx/
RUN if [ -f "/tmp/buildctx/${FBX_WHEEL_NAME}" ]; then \
      pip install "/tmp/buildctx/${FBX_WHEEL_NAME}"; \
    elif [ -n "${FBX_WHEEL_URL}" ]; then \
      curl -fsSL -o "/tmp/fbx/${FBX_WHEEL_NAME}" "${FBX_WHEEL_URL}" \
      && pip install "/tmp/fbx/${FBX_WHEEL_NAME}"; \
    else \
      echo "ERROR: ${FBX_WHEEL_NAME} not provided. Copy it into cloud/lam/ or pass --build-arg FBX_WHEEL_URL=..." >&2; \
      exit 1; \
    fi \
    && rm -rf /tmp/fbx /tmp/buildctx

# Fetch and unpack OpenAvatarChat sample template (sample_oac.tar) into /opt/LAM/assets/.
RUN mkdir -p "${LAM_DIR}/assets" \
    && wget -qO /tmp/sample_oac.tar "${SAMPLE_OAC_URL}" \
    && tar -xf /tmp/sample_oac.tar -C "${LAM_DIR}/assets/" \
    && rm -f /tmp/sample_oac.tar

COPY export_lam_avatar.py "${LAM_DIR}/export_lam_avatar.py"
RUN chmod +x "${LAM_DIR}/export_lam_avatar.py"

WORKDIR "${LAM_DIR}"

ENTRYPOINT ["python3", "/opt/LAM/export_lam_avatar.py", "--blender-path", "/usr/local/bin/blender"]
