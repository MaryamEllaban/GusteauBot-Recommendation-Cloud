#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/reports/cloud_readiness_$STAMP"
mkdir -p "$OUT"

LOG="$OUT/cloud_readiness.log"
exec > >(tee -a "$LOG") 2>&1

PASS=0
WARN=0
FAIL=0

check_file() {
    local file="$1"
    local label="$2"

    if [[ -s "$file" ]]; then
        echo "[PASS] $label: $file"
        ((PASS+=1))
    else
        echo "[WARN] $label: missing or empty ($file)"
        ((WARN+=1))
    fi
}

echo "=============================================="
echo " GUSTEAUBOT CLOUD READINESS AUDIT"
echo "=============================================="
echo "Date: $(date)"
echo "Root: $ROOT"
echo "Read-only audit: no application or database changes"
echo

echo "1. CONTAINERIZATION FILES"
check_file docker-compose.yml "Production/base Compose"
check_file Dockerfile "Root Dockerfile (optional)"
check_file backend/Dockerfile "Backend Dockerfile"
check_file frontend/Dockerfile "Frontend Dockerfile"

echo
echo "2. COMPOSE CONFIGURATION"

if docker compose config --quiet; then
    echo "[PASS] Docker Compose configuration is valid"
    ((PASS+=1))
else
    echo "[FAIL] Docker Compose configuration is invalid"
    ((FAIL+=1))
fi

docker compose config --services 2>&1 | tee "$OUT/compose_services.txt" || true
docker compose ps 2>&1 | tee "$OUT/compose_status.txt" || true

echo
echo "3. PROJECT CONFIGURATION"
check_file config.yaml "Project config.yaml"
check_file README.md "README"
check_file .dockerignore "Root .dockerignore"

if [[ -f .env ]]; then
    echo "[PASS] .env exists (contents intentionally not displayed)"
    ((PASS+=1))
else
    echo "[WARN] .env not found; check whether environment variables are configured elsewhere"
    ((WARN+=1))
fi

echo
echo "4. SOURCE AND DEPLOYMENT FILES"
find . -maxdepth 3 -type f \( \
    -iname 'Dockerfile*' -o \
    -iname '*compose*.yml' -o \
    -iname '*compose*.yaml' -o \
    -iname '*nginx*' -o \
    -iname '*deploy*' -o \
    -iname '*health*' \
\) ! -path './.git/*' ! -path './node_modules/*' \
  ! -path './.venv/*' | sort | tee "$OUT/deployment_files.txt"

echo
echo "5. DOCKER STATUS"
if docker info >/dev/null 2>&1; then
    echo "[PASS] Docker daemon is reachable"
    ((PASS+=1))
    docker version --format 'Client: {{.Client.Version}} | Server: {{.Server.Version}}' || true
else
    echo "[WARN] Docker daemon is not reachable"
    ((WARN+=1))
fi

echo
echo "6. RESOURCE SNAPSHOT"
if command -v free >/dev/null 2>&1; then
    free -h | tee "$OUT/memory.txt"
fi

if command -v df >/dev/null 2>&1; then
    df -h "$ROOT" | tee "$OUT/disk.txt"
fi

echo
echo "7. SUMMARY"
echo "PASS: $PASS"
echo "WARN: $WARN"
echo "FAIL: $FAIL"

{
    echo "# Cloud Readiness Audit"
    echo
    echo "- Date: $(date)"
    echo "- PASS: $PASS"
    echo "- WARN: $WARN"
    echo "- FAIL: $FAIL"
    echo
    echo "This is a read-only local readiness audit."
    echo "No database, Docker volume, application source, or deployment configuration was modified."
    echo
    echo "See cloud_readiness.log and accompanying evidence files."
} > "$OUT/SUMMARY.md"

echo
echo "Audit report: $OUT/SUMMARY.md"
echo "Full log: $LOG"
