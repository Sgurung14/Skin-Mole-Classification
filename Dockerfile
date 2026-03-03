FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_FILE=models/model.keras \
    MODEL_PATH=models/model.keras \
    MODEL_LOAD_MODE=full \
    DVC_REGION=eu-west-3

WORKDIR /app

# Runtime dependencies for TensorFlow and DVC model pull.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    git \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt && pip install "dvc[s3]"

COPY src ./src
COPY .dvc/config ./.dvc/config
COPY dvc.yaml dvc.lock ./
COPY models ./models
COPY docker-entrypoint.sh ./docker-entrypoint.sh
RUN chmod +x ./docker-entrypoint.sh

# Ensure model directory exists before pulling.
RUN mkdir -p /app/models

EXPOSE 8000

CMD ["./docker-entrypoint.sh"]
