# Base image with Python runtime.
FROM python:3.11-slim

# Container-level defaults and app config.
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # DVC-tracked model to pull at startup.
    MODEL_FILE=models/model.keras \
    # Path the FastAPI app will load.
    MODEL_PATH=models/model.keras \
    # Tell app to load full .keras model.
    MODEL_LOAD_MODE=full \
    # Region used by DagsHub S3-compatible endpoint.
    DVC_REGION=eu-west-3

# Application working directory inside the container.
WORKDIR /app

# Runtime dependencies for TensorFlow and DVC model pull.
RUN apt-get update && apt-get install -y --no-install-recommends \
    # TensorFlow CPU runtime dependency.
    libgomp1 \
    # Required by DVC/scm tooling in this flow.
    git \
    # Remove apt index cache to keep image smaller.
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies first for better layer caching.
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt && pip install "dvc[s3]"

# Copy API code.
COPY src ./src
# Copy non-secret DVC remote settings (endpoint, remote name).
COPY .dvc/config ./.dvc/config
# Copy DVC pipeline metadata so `dvc pull` can resolve model hash.
COPY dvc.yaml dvc.lock ./
# Copy startup script that configures DVC and launches API.
COPY docker-entrypoint.sh ./docker-entrypoint.sh
# Make entrypoint executable.
RUN chmod +x ./docker-entrypoint.sh

# Ensure model directory exists before pulling.
RUN mkdir -p /app/models

# Document container listen port.
EXPOSE 8000

# Start through entrypoint script.
CMD ["./docker-entrypoint.sh"]
