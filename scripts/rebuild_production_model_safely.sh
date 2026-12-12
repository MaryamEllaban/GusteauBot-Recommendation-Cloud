#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export GOMAXPROCS=1

STAMP="$(date +%Y%m%d_%H%M%S)"
MODEL_DIR="$ROOT/backend/app/models"
MODEL="$MODEL_DIR/production_model.pkl"
BACKUP="$MODEL_DIR/production_model.pkl.backup_$STAMP"
FAILED="$MODEL_DIR/production_model.pkl.failed_$STAMP"
REPORT_DIR="$ROOT/reports/model_rebuild_$STAMP"

mkdir -p "$REPORT_DIR"
LOG="$REPORT_DIR/rebuild.log"
exec > >(tee -a "$LOG") 2>&1

BACKUP_CREATED=0
BUILD_SUCCEEDED=0

restore_backup() {
    echo
    echo "========== ROLLBACK =========="

    if [[ -f "$MODEL" ]]; then
        mv "$MODEL" "$FAILED"
        echo "Failed artifact preserved: $FAILED"
    fi

    if [[ "$BACKUP_CREATED" -eq 1 && -f "$BACKUP" ]]; then
        mv "$BACKUP" "$MODEL"
        echo "Original model restored."
    fi
}

echo "=================================================="
echo " GUSTEAUBOT - SAFE PRODUCTION MODEL REBUILD"
echo "=================================================="
echo "Started: $(date -u)"
echo "Project: $ROOT"
echo "Report: $REPORT_DIR"

if [[ ! -f "$MODEL" ]]; then
    echo "[FAIL] Existing production model not found."
    exit 1
fi

if [[ ! -f "$ROOT/.env" ]]; then
    echo "[FAIL] .env file not found."
    exit 1
fi

if [[ ! -f "$ROOT/scripts/build_production_model.py" ]]; then
    echo "[FAIL] Model builder script not found."
    exit 1
fi

BACKEND_ID="$(docker compose -f docker-compose.prod.yml ps -q backend)"

if [[ -z "$BACKEND_ID" ]]; then
    echo "[FAIL] Backend container is not running."
    exit 1
fi

IMAGE_ID="$(docker inspect -f '{{.Image}}' "$BACKEND_ID")"

NETWORK="$(
    docker inspect -f \
    '{{range $name, $config := .NetworkSettings.Networks}}{{$name}}{{end}}' \
    "$BACKEND_ID"
)"

if [[ -z "$NETWORK" ]]; then
    echo "[FAIL] Could not identify backend Docker network."
    exit 1
fi

echo
echo "========== PRECHECK =========="
echo "Backend image: $IMAGE_ID"
echo "Docker network: $NETWORK"
echo "Original model size: $(stat -c %s "$MODEL") bytes"

echo
echo "========== 1. BACKUP =========="

if [[ -e "$BACKUP" || -e "$FAILED" ]]; then
    echo "[FAIL] Backup or failed-artifact path already exists."
    exit 1
fi

mv "$MODEL" "$BACKUP"
BACKUP_CREATED=1

echo "[PASS] Original model preserved:"
echo "$BACKUP"

echo
echo "========== 2. BUILD =========="

if docker run --rm \
    --network "$NETWORK" \
    --env-file "$ROOT/.env" \
    -e POSTGRES_HOST=db \
    -e POSTGRES_PORT=5432 \
    -e POSTGRES_DB=gusteau_db \
    -e POSTGRES_USER=gusteau_user \
    -v "$MODEL_DIR:/app/backend/app/models:rw" \
    -v "$ROOT/scripts/build_production_model.py:/app/scripts/build_production_model.py:ro" \
    --user "$(id -u):$(id -g)" \
    "$IMAGE_ID" \
    python -u /app/scripts/build_production_model.py
then
    BUILD_SUCCEEDED=1
    echo "[PASS] Model build command completed."
else
    echo "[FAIL] Model build command failed."
    restore_backup
    exit 1
fi

if [[ ! -s "$MODEL" ]]; then
    echo "[FAIL] New model artifact is missing or empty."
    restore_backup
    exit 1
fi

echo
echo "========== 3. SIGNATURE VALIDATION =========="

if docker run --rm \
    --network "$NETWORK" \
    --env-file "$ROOT/.env" \
    -e POSTGRES_HOST=db \
    -e POSTGRES_PORT=5432 \
    -e POSTGRES_DB=gusteau_db \
    -e POSTGRES_USER=gusteau_user \
    -v "$MODEL_DIR:/app/backend/app/models:ro" \
    --user 10001:10001 \
    "$IMAGE_ID" \
    python -u -c '
import pickle
from pathlib import Path
from app.services import recommendation_service as service

path = Path("/app/backend/app/models/production_model.pkl")

with path.open("rb") as f:
    artifact = pickle.load(f)

ratings, menu, preferences = service.load_recommendation_data()
current = (len(ratings), ratings["updated_at"].max())

assert artifact.get("signature") == current, (
    f"Signature mismatch: saved={artifact.get(chr(115)+chr(105)+chr(103)+chr(110)+chr(97)+chr(116)+chr(117)+chr(114)+chr(101))!r}, current={current!r}"
)

print("Signature validation: PASS")
print("Ratings:", len(ratings))
print("Users:", ratings["user_id"].nunique())
print("Menu items:", len(menu))
print("Preferences:", len(preferences))
print("Artifact dataset:", artifact.get("dataset"))
print("H2 weights:", artifact["training_config"]["item_cf_weight"],
      artifact["training_config"]["mf_weight"],
      artifact["training_config"]["kb_weight"])
'
then
    echo "[PASS] New artifact matches the current database."
else
    echo "[FAIL] Signature validation failed."
    restore_backup
    exit 1
fi

echo
echo "========== 4. LIVE H2 TEST =========="

if docker run --rm \
    --network "$NETWORK" \
    --env-file "$ROOT/.env" \
    -e POSTGRES_HOST=db \
    -e POSTGRES_PORT=5432 \
    -e POSTGRES_DB=gusteau_db \
    -e POSTGRES_USER=gusteau_user \
    -v "$MODEL_DIR:/app/backend/app/models:ro" \
    --user 10001:10001 \
    "$IMAGE_ID" \
    python -u -c '
import time
from app.services.recommendation_service import get_recommendations

start = time.time()
result = get_recommendations(user_id=6, limit=3)

assert result, "No recommendations returned."

print("H2 live test: PASS")
print("Elapsed:", round(time.time() - start, 2), "seconds")
print("Result type:", type(result).__name__)
print("Returned recommendations:", len(result.get("recommendations", []))
      if isinstance(result, dict) else "See result structure")
print("H2 weights:", result.get("weights") if isinstance(result, dict) else "See result")
'
then
    echo "[PASS] Live H2 test completed."
else
    echo "[FAIL] Live H2 test failed."
    restore_backup
    exit 1
fi

echo
echo "========== 5. FINAL VERIFICATION =========="

chmod 644 "$MODEL"

echo "New model:"
ls -lh "$MODEL"

echo
echo "Backup retained:"
ls -lh "$BACKUP"

echo
echo "Original model backup: $BACKUP" > "$REPORT_DIR/RESULT.txt"
echo "New production model: $MODEL" >> "$REPORT_DIR/RESULT.txt"
echo "Build and validation: PASS" >> "$REPORT_DIR/RESULT.txt"
echo "H2 smoke test: PASS" >> "$REPORT_DIR/RESULT.txt"

echo
echo "[FINAL] PRODUCTION MODEL REBUILD: PASS"
echo "Report: ${REPORT_DIR#$ROOT/}"
echo "Backup: ${BACKUP#$ROOT/}"
echo "Log: ${LOG#$ROOT/}"
