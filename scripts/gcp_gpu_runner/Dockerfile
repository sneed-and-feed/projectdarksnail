# Lean CUDA Python image for Project DarkSnail headless GPU notebook execution
# (Cloud Run Jobs 1x RTX Pro 6000 96 GiB + GCS FUSE /mnt/models, or Spot GCE A100/G4 VMs).
#
# IMPORTANT: ZERO model weights are baked into this image. Mount weights read-only via
# GCS FUSE at /mnt/models/gemma-4-31B-it (or pass HF_TOKEN at runtime on a >=200 GB VM disk).

FROM nvidia/cuda:12.4.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HUB_ENABLE_HF_TRANSFER=1 \
    CARGO_HOME=/usr/local/cargo \
    RUSTUP_HOME=/usr/local/rustup \
    PATH="/usr/local/cargo/bin:${PATH}"

# System packages: Python 3.11+, git, C/C++ toolchain for Triton & Rust SIMD builds
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 \
        python3-pip \
        python3-dev \
        python3-venv \
        git \
        curl \
        ca-certificates \
        build-essential \
        pkg-config \
    && rm -rf /var/lib/apt/lists/*

# Install minimal stable Rust toolchain for DarkSnail's #![no_std] Rust SIMD crate
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs \
    | sh -s -- -y --profile minimal --default-toolchain stable \
    && rustc --version && cargo --version

# Install PyTorch (CUDA 12.4) + Triton + Transformers + Papermill/nbconvert + GCS SDK
RUN python3 -m pip install --upgrade pip setuptools wheel && \
    python3 -m pip install --index-url https://download.pytorch.org/whl/cu124 \
        torch torchvision && \
    python3 -m pip install \
        "transformers>=4.49.0" \
        "accelerate>=0.34.0" \
        "safetensors>=0.4.5" \
        "datasets>=2.21.0" \
        "huggingface_hub>=0.26.0" \
        hf_transfer \
        einops \
        scipy \
        matplotlib \
        pillow \
        tqdm \
        pytest \
        papermill \
        nbconvert \
        nbclient \
        ipykernel \
        jupyter_client \
        google-cloud-storage

# Register default python3 Jupyter kernel for headless papermill execution
RUN python3 -m ipykernel install --sys-prefix --name python3 --display-name "Python 3"

WORKDIR /workspace/darksnail

# Copy repository source (ensure .dockerignore excludes local caches/weights/results)
COPY . /workspace/darksnail

# Editable install of DarkSnail (no redundant dependency resolution)
RUN python3 -m pip install --no-deps -e .

# Optional pre-build of Rust SIMD shared library if crate is present
RUN if [ -f /workspace/darksnail/rust/darksnail_sparse_rs/Cargo.toml ]; then \
        cargo build --release --manifest-path /workspace/darksnail/rust/darksnail_sparse_rs/Cargo.toml; \
    fi

ENTRYPOINT ["python3", "scripts/gcp_gpu_runner/run_headless_notebook.py"]
CMD ["--notebook", "notebooks/darksnail_longctx_hyperopt_colab.ipynb", "--output-dir", "/tmp/darksnail_run"]
