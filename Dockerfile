FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_FILE=models/model.keras \
    MODEL_PATH=models/model.keras \
    MODEL_LOAD_MODE=full

WORKDIR /app

# TensorFlow runtime and image processing dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    git \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt && pip install "dvc[s3]"

COPY .dvc ./.dvc
COPY dvc.yaml dvc.lock ./
COPY src ./src
COPY models ./models

EXPOSE 8000

CMD ["sh", "-c", ": \"${DAGSHUB_USER:?DAGSHUB_USER is required}\" && : \"${DAGSHUB_TOKEN:?DAGSHUB_TOKEN is required}\" && [ -d .git ] || dvc config core.no_scm true && dvc remote modify --local origin access_key_id \"$DAGSHUB_USER\" && dvc remote modify --local origin secret_access_key \"$DAGSHUB_TOKEN\" && dvc pull \"$MODEL_FILE\" && exec uvicorn src.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

#docker build -t skin-mole-api .
#docker run --rm -p 8000:8000 skin-mole-api
