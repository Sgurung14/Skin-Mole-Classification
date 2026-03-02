FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    MODEL_FILE=models/model.keras \
    MODEL_PATH=models/model.keras \
    MODEL_LOAD_MODE=full \
    DVC_REPO_URL=https://dagshub.com/Saphine/Skin-Mole-Classification.git \
    DVC_REPO_URL_AUTH= \
    DVC_GET_REV=main

WORKDIR /app

# TensorFlow runtime and image processing dependencies.
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt && pip install "dvc[s3]"

COPY src ./src
COPY models ./models

EXPOSE 8000

CMD ["sh", "-c", ": \"${DAGSHUB_USER:?DAGSHUB_USER is required}\" && : \"${DAGSHUB_TOKEN:?DAGSHUB_TOKEN is required}\" && AUTH_REPO_URL=\"${DVC_REPO_URL_AUTH:-https://${DAGSHUB_USER}:${DAGSHUB_TOKEN}@dagshub.com/Saphine/Skin-Mole-Classification.git}\" && mkdir -p \"$(dirname \"$MODEL_FILE\")\" && dvc get \"$AUTH_REPO_URL\" \"$MODEL_FILE\" --rev \"$DVC_GET_REV\" -o \"$MODEL_FILE\" --remote-config access_key_id=\"$DAGSHUB_USER\" --remote-config secret_access_key=\"$DAGSHUB_TOKEN\" && exec uvicorn src.app:app --host 0.0.0.0 --port ${PORT:-8000}"]

#docker build -t skin-mole-api .
#docker run --rm -p 8000:8000 skin-mole-api
