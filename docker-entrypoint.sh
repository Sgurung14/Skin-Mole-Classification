#!/bin/sh
set -eu

: "${DAGSHUB_TOKEN:?DAGSHUB_TOKEN is required}"

: "${MODEL_FILE:=models/model.keras}"
: "${MODEL_PATH:=models/model.keras}"

# Docker/Render build context may not include .git, allow DVC commands without SCM metadata.
[ -d .git ] || dvc config core.no_scm true

# DagsHub S3-compatible auth; token-based defaults with optional explicit overrides.
dvc remote modify --local origin access_key_id "${DVC_ACCESS_KEY_ID:-$DAGSHUB_TOKEN}"
dvc remote modify --local origin secret_access_key "${DVC_SECRET_ACCESS_KEY:-$DAGSHUB_TOKEN}"

if [ -n "${DVC_REGION:-}" ]; then
  dvc remote modify --local origin region "$DVC_REGION"
fi

dvc pull "$MODEL_FILE"
test -f "$MODEL_PATH" || (echo "Missing model at $MODEL_PATH after dvc pull" >&2; exit 1)

exec uvicorn src.app:app --host 0.0.0.0 --port "${PORT:-8000}"
