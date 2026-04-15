# ─────────────────────────────────────────────────────────────────────────────
# FakeWatch — Real-Time Fake News Detection System
# Dockerfile
# ─────────────────────────────────────────────────────────────────────────────

# ── Stage 1: builder ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS builder

WORKDIR /build

# Install system build deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    gcc \
    libffi-dev \
    libssl-dev \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy only requirements first (layer caching)
COPY requirements.txt .
RUN pip install --upgrade pip && \
    pip install --no-cache-dir --prefix=/install -r requirements.txt


# ── Stage 2: runtime ──────────────────────────────────────────────────────────
FROM python:3.11-slim AS runtime

LABEL maintainer="BDA-IA Group" \
      description="Real-Time Fake News Detection — Kafka + Streamlit" \
      version="1.0.0"

WORKDIR /app

# Install runtime system deps (curl for health check)
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /install /usr/local

# Copy application source
COPY src/       ./src/
COPY Dataset/   ./Dataset/

# Create output directory
RUN mkdir -p /app/Output

# Non-root user for security
RUN useradd -m -u 1001 fakewatch && \
    chown -R fakewatch:fakewatch /app
USER fakewatch

# Streamlit port
EXPOSE 8501

# Default command — override in docker-compose.yml
CMD ["python", "src/consumer.py"]
