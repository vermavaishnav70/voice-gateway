FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    UV_LINK_MODE=copy

# Minimal runtime libs for aiortc (av/opus/vpx), opencv-python-headless, and onnxruntime
RUN apt-get update && apt-get install -y --no-install-recommends \
    libglib2.0-0 \
    libgl1 \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY --from=ghcr.io/astral-sh/uv:0.9.26 /uv /uvx /bin/

WORKDIR /app

# Install pinned dependencies first for layer caching
COPY pyproject.toml uv.lock README.md ./
COPY src/ src/
RUN uv sync --frozen --no-dev --no-editable

# Copy config, static React client, and scripts
COPY config/ config/
COPY web/ web/
COPY scripts/ scripts/

EXPOSE 7860

CMD ["uv", "run", "--no-sync", "python", "scripts/run_gateway.py"]
