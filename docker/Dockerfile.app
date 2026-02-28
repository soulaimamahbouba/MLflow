# ============================================================
# Dockerfile.app — Main Pipeline Runner
# ============================================================
FROM python:3.10-slim

# System deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    git curl wget build-essential libhdf5-dev pkg-config \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Python deps
COPY requirements.txt .
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Copy project
COPY src/ /app/src/
COPY configs/ /app/configs/
COPY scripts/ /app/scripts/
COPY tests/ /app/tests/
COPY .dvc/ /app/.dvc/
COPY Makefile /app/Makefile

# Make scripts executable
RUN chmod +x /app/scripts/*.sh

# Create working dirs
RUN mkdir -p /app/data/raw /app/data/inference_logs \
    /app/evidently_reports /app/exports /app/logs

# Git config (needed for DVC)
RUN git config --global user.email "mlops@cifar10.dev" && \
    git config --global user.name "MLOps Pipeline" && \
    git config --global init.defaultBranch main

# Init a git repo so DVC works
RUN cd /app && git init && git add -A 2>/dev/null; git commit -m "init" 2>/dev/null || true

# Default entrypoint keeps the container alive
COPY scripts/entrypoint.sh /app/entrypoint.sh
RUN chmod +x /app/entrypoint.sh

ENTRYPOINT ["/app/entrypoint.sh"]
CMD ["sleep", "infinity"]
