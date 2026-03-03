# Skin-Disease-Classification
classifying skin mole cancer based on image data

## Run with Docker

Build:

```bash
docker build --no-cache -t skin-mole-api .
```

Run:

```bash
docker run --rm -p 8000:8000 \
  -e DAGSHUB_TOKEN='YOUR_DAGSHUB_TOKEN' \
  -e DVC_REGION='eu-west-3' \
  -e MODEL_FILE='models/model.keras' \
  -e MODEL_PATH='models/model.keras' \
  skin-mole-api
```

Health check:

```bash
curl http://localhost:8000/health
```

## Render (Docker) Environment Variables

Set these in Render:

- `DAGSHUB_TOKEN` (required)
- `DVC_REGION=eu-west-3`
- `MODEL_FILE=models/model.keras`
- `MODEL_PATH=models/model.keras`
- `MODEL_LOAD_MODE=full`

Notes:

- The container runs `dvc pull` on startup via `docker-entrypoint.sh`.
- Keep model artifacts out of git and in DVC.
