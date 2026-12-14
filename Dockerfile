# Stage 1: Build React + TypeScript + Vite + Three.js Frontend
FROM node:22-bookworm-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Unified Studio Backend + Colab CLI + Local CPU BiRefNet + Pinned ComfyUI Source
FROM python:3.12-slim-bookworm AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    STUDIO_DATA_DIR=/data \
    STUDIO_PORT=3000 \
    COMFYUI_SRC_DIR=/opt/comfyui_src \
    HOME=/data/home \
    XDG_CONFIG_HOME=/data/auth/xdg_config \
    XDG_DATA_HOME=/data/auth/xdg_data \
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    HF_HOME=/data/cache/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    git \
    zstd \
    tar \
    ca-certificates \
    build-essential \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Build zeux/meshoptimizer v1.3 shared library for local attribute-aware GLB simplification
ARG MESHOPTIMIZER_VERSION=v1.3
RUN mkdir -p /tmp/meshopt && \
    curl -fsSL "https://github.com/zeux/meshoptimizer/archive/refs/tags/${MESHOPTIMIZER_VERSION}.tar.gz" \
    | tar -xz -C /tmp/meshopt --strip-components=1 && \
    g++ -O3 -fPIC -shared -I/tmp/meshopt/src /tmp/meshopt/src/*.cpp -o /usr/local/lib/libmeshoptimizer.so && \
    ldconfig && \
    rm -rf /tmp/meshopt

COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Fetch exact verified ComfyUI v0.48.0 commit (96489a738aa2b10cf8505d63348543d5d9e0595a)
ARG COMFYUI_COMMIT=96489a738aa2b10cf8505d63348543d5d9e0595a
RUN mkdir -p /opt/comfyui_src && \
    curl -fsSL "https://github.com/comfyanonymous/ComfyUI/archive/${COMFYUI_COMMIT}.tar.gz" \
    | tar -xz -C /opt/comfyui_src --strip-components=1

WORKDIR /app

# Install CPU PyTorch first (keeps local container slim while powering local CPU BiRefNet & local Comfy schema validation)
RUN uv pip install --system --index-url https://download.pytorch.org/whl/cpu \
    torch torchvision

# Install ComfyUI v0.48.0 dependencies + OpenMesh Studio backend dependencies
COPY backend/pyproject.toml /app/backend/pyproject.toml
RUN uv pip install --system \
    -r /opt/comfyui_src/requirements.txt \
    "/app/backend[dev]" \
    hf_transfer

COPY backend/ /app/backend/
COPY --from=frontend-builder /build/frontend/dist /app/frontend_dist

ENV PYTHONPATH=/app/backend

EXPOSE 3000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "3000"]
