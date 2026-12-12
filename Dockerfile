ARG CUDA_VERSION=12.8.1
ARG UBUNTU_VERSION=24.04
ARG PYTHON_VERSION=3.12

# Build stage
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS builder

ARG PYTHON_VERSION

RUN apt-get update && apt-get install -y --no-install-recommends \
    python${PYTHON_VERSION} \
    python${PYTHON_VERSION}-dev \
    python${PYTHON_VERSION}-venv \
    python3-pip \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install uv package manager
RUN curl -LsSf https://astral.sh/uv/install.sh | sh
ENV PATH="/root/.local/bin:${PATH}"

WORKDIR /app

# Copy all source files (editable install requires source to exist)
COPY pyproject.toml README.md LICENSE constraints.txt ./
COPY python/ ./python/

# Create venv and install dependencies. torch-c-dlpack-ext is the prebuilt DLPack
# bridge that tvm-ffi (FlashInfer) would otherwise compile in every new container.
RUN uv venv --python=python${PYTHON_VERSION} /app/.venv \
    && . /app/.venv/bin/activate \
    && uv pip install -e . -c constraints.txt --torch-backend cu128 \
    && uv pip install torch-c-dlpack-ext==0.1.5 \
    && uv pip check

# Runtime stage
FROM nvidia/cuda:${CUDA_VERSION}-devel-ubuntu${UBUNTU_VERSION} AS runtime

ARG PYTHON_VERSION

# Triton compiles its kernel launchers on first use, which needs Python's headers.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python${PYTHON_VERSION} \
    python${PYTHON_VERSION}-dev \
    python${PYTHON_VERSION}-venv \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd --create-home --shell /bin/bash --uid 1001 nanosgl

# Copy application from builder
COPY --from=builder --chown=nanosgl:nanosgl /app /app

# Create cache directories
RUN mkdir -p /app/.cache/huggingface /app/.cache/flashinfer \
    && chown -R nanosgl:nanosgl /app/.cache

WORKDIR /app

# Environment configuration
ENV CUDA_HOME=/usr/local/cuda
ENV PATH="${CUDA_HOME}/bin:/app/.venv/bin:${PATH}"
ENV LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH}"
ENV PYTHONUNBUFFERED=1

# Set up cache directories
ENV HF_HOME=/app/.cache/huggingface
ENV FLASHINFER_WORKSPACE_BASE=/app/.cache/flashinfer

USER nanosgl

EXPOSE 1919

ENTRYPOINT ["python", "-m", "nanosgl"]
CMD ["--help"]
