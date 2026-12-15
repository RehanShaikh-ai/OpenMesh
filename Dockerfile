# Stage 1: Build React + TypeScript + Vite + Three.js Frontend
FROM node:22-bookworm-slim AS frontend-builder
WORKDIR /build/frontend
COPY frontend/package.json frontend/package-lock.json* ./
RUN npm install --no-audit --no-fund
COPY frontend/ ./
RUN npm run build

# Stage 2: Build zeux/meshoptimizer v1.3 shared library for local attribute-aware GLB simplification
FROM debian:bookworm-slim AS meshopt-builder
ARG MESHOPTIMIZER_VERSION=v1.3
RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    g++ \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /tmp/meshopt \
    && curl -fsSL "https://github.com/zeux/meshoptimizer/archive/refs/tags/${MESHOPTIMIZER_VERSION}.tar.gz" \
    | tar -xz -C /tmp/meshopt --strip-components=1 \
    && g++ -O3 -fPIC -shared -I/tmp/meshopt/src /tmp/meshopt/src/*.cpp -o /usr/local/lib/libmeshoptimizer.so \
    && rm -rf /tmp/meshopt

# Stage 3: Build isolated Python virtualenv (CPU PyTorch + OpenMesh Studio runtime deps + pinned ComfyUI source)
FROM python:3.12-slim-bookworm AS python-builder
ARG COMFYUI_COMMIT=96489a738aa2b10cf8505d63348543d5d9e0595a

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    ca-certificates \
    curl \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv

# Fetch exact verified ComfyUI v0.48.0 commit and strip non-runtime tests/docs to slim image
RUN mkdir -p /opt/comfyui_src && \
    curl -fsSL "https://github.com/comfyanonymous/ComfyUI/archive/${COMFYUI_COMMIT}.tar.gz" \
    | tar -xz -C /opt/comfyui_src --strip-components=1 && \
    rm -rf /opt/comfyui_src/.git /opt/comfyui_src/.github /opt/comfyui_src/tests /opt/comfyui_src/tests-unit /opt/comfyui_src/.ci

WORKDIR /app
COPY backend/pyproject.toml /app/backend/pyproject.toml

RUN uv venv /opt/venv && \
    uv pip install --python /opt/venv/bin/python --no-cache \
      --index-url https://download.pytorch.org/whl/cpu \
      torch torchvision && \
    uv pip install --python /opt/venv/bin/python --no-cache \
      /app/backend && \
    find /opt/venv -type d -name "__pycache__" -prune -exec rm -rf {} + && \
    find /opt/venv -type d \( -name "tests" -o -name "test" \) -path "*/site-packages/torch/*" -prune -exec rm -rf {} + && \
    rm -rf /opt/venv/lib/python3.12/site-packages/torch/include

# Stage 4: Slim Production Runtime Image
FROM python:3.12-slim-bookworm AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PATH="/opt/venv/bin:$PATH" \
    STUDIO_DATA_DIR=/data \
    STUDIO_PORT=3000 \
    COMFYUI_SRC_DIR=/opt/comfyui_src \
    FRONTEND_DIST_DIR=/app/frontend_dist \
    HOME=/data/home \
    XDG_CONFIG_HOME=/data/auth/xdg_config \
    XDG_DATA_HOME=/data/auth/xdg_data \
    PYTHON_KEYRING_BACKEND=keyrings.alt.file.PlaintextKeyring \
    HF_HOME=/data/cache/hf

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    tar \
    zstd \
    && rm -rf /var/lib/apt/lists/*

COPY --from=meshopt-builder /usr/local/lib/libmeshoptimizer.so /usr/local/lib/libmeshoptimizer.so
RUN ldconfig

COPY --from=python-builder /opt/venv /opt/venv
COPY --from=python-builder /opt/comfyui_src /opt/comfyui_src

WORKDIR /app
COPY backend/ /app/backend/
COPY --from=frontend-builder /build/frontend/dist /app/frontend_dist

ENV PYTHONPATH=/app/backend

EXPOSE 3000

CMD ["uvicorn", "src.main:app", "--host", "0.0.0.0", "--port", "3000"]

# Optional test stage (built with `docker build --target test` without bloating runtime)
FROM runtime AS test
COPY --from=ghcr.io/astral-sh/uv:latest /uv /bin/uv
RUN uv pip install --python /opt/venv/bin/python --no-cache "/app/backend[dev,comfy-remote]" \
    && rm -f /bin/uv
CMD ["pytest", "/app/backend/tests", "-v"]
