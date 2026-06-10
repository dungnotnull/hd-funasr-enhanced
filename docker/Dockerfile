# funasr-enhanced — Multi-stage Docker Build
# Base: CUDA 12.1 + Python 3.11 for GPU-accelerated ASR

# ─── Stage 1: Builder ───────────────────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3.11-dev python3-pip \
    build-essential git curl ffmpeg libsndfile1 \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3.11 /usr/bin/python && \
    python -m pip install --upgrade pip setuptools wheel

WORKDIR /build

# Copy and install Python dependencies
COPY requirements.txt .
RUN pip install --prefix=/install -r requirements.txt

# ─── Stage 2: Runtime ────────────────────────────────────────
FROM nvidia/cuda:12.1.1-cudnn8-runtime-ubuntu22.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_CACHE_DIR=/app/models \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.11 python3-pip \
    ffmpeg libsndfile1 curl supercronic \
    && rm -rf /var/lib/apt/lists/*

RUN ln -s /usr/bin/python3.11 /usr/bin/python

# Copy installed packages from builder
COPY --from=builder /install /usr/local

WORKDIR /app

# Copy application code
COPY agent/ ./agent/
COPY tools/ ./tools/
COPY config/ ./config/
COPY requirements.txt .

# Create required directories
RUN mkdir -p /app/output /app/models /app/data /app/config/glossaries

# Non-root user for security
RUN useradd -m -u 1000 funasr && chown -R funasr:funasr /app
USER funasr

EXPOSE 8766 8767

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD curl -f http://localhost:8766/health || exit 1

CMD ["python", "agent/main.py", "serve", "--host", "0.0.0.0", "--port", "8766"]
