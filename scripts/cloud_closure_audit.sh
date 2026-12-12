#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export GOMAXPROCS=1

STAMP="$(date +%Y%m%d_%H%M%S)"
REPORT_DIR="$ROOT/reports/cloud_closure_$STAMP"
mkdir -p "$REPORT_DIR"

LOG="$REPORT_DIR/cloud_closure.log"
SUMMARY="$REPORT_DIR/CLOUD_CLOSURE.md"

exec > >(tee -a "$LOG") 2>&1

PASS=0
WARN=0
FAIL=0

pass() {
    echo "[PASS] $1"
    PASS=$((PASS + 1))
}

warn() {
    echo "[WARN] $1"
    WARN=$((WARN + 1))
}

fail() {
    echo "[FAIL] $1"
    FAIL=$((FAIL + 1))
}

section() {
    echo
    echo "========== $1 =========="
}

http_code() {
    curl -sS -o /dev/null -w '%{http_code}' \
        --connect-timeout 5 --max-time 10 "$1" 2>/dev/null || true
}

echo "=================================================="
echo " GUSTEAUBOT - CLOUD CLOSURE AUDIT"
echo "=================================================="
echo "Project: $ROOT"
echo "Started: $(date -u)"
echo "Report: $REPORT_DIR"
echo
echo "SAFE MODE:"
echo "- No database writes"
echo "- No service restarts"
echo "- No volume deletion"
echo "- No configuration changes"
echo "- No secrets printed"

section "1. SERVER ENVIRONMENT"

if grep -q 'Ubuntu 24.04' /etc/os-release; then
    pass "Ubuntu Server 24.04 detected"
else
    warn "Server OS is not identified as Ubuntu 24.04"
    grep PRETTY_NAME /etc/os-release || true
fi

if command -v docker >/dev/null 2>&1; then
    pass "Docker installed: $(docker --version)"
else
    fail "Docker is not installed"
fi

if docker compose version >/dev/null 2>&1; then
    pass "Docker Compose available: $(docker compose version)"
else
    fail "Docker Compose unavailable"
fi

section "2. DEPLOYMENT FILES"

for file in \
    docker-compose.prod.yml \
    backend/Dockerfile \
    frontend/Dockerfile \
    frontend/nginx.prod.conf
do
    if [[ -s "$ROOT/$file" ]]; then
        pass "Deployment file exists: $file"
    else
        fail "Missing or empty deployment file: $file"
    fi
done

if docker compose -f docker-compose.prod.yml config --quiet; then
    pass "Production Compose configuration is valid"
else
    fail "Production Compose configuration is invalid"
fi

section "3. PRODUCTION CONTAINERS"

declare -A CONTAINER_IDS

for service in db backend frontend; do
    id="$(docker compose -f docker-compose.prod.yml ps -q "$service" 2>/dev/null || true)"

    if [[ -z "$id" ]]; then
        fail "$service container is missing"
        continue
    fi

    CONTAINER_IDS["$service"]="$id"

    state="$(docker inspect -f '{{.State.Status}}' "$id" 2>/dev/null || echo unknown)"
    health="$(docker inspect -f '{{if .State.Health}}{{.State.Health.Status}}{{else}}no-healthcheck{{end}}' "$id" 2>/dev/null || echo unknown)"
    restart="$(docker inspect -f '{{.HostConfig.RestartPolicy.Name}}' "$id" 2>/dev/null || echo unknown)"

    if [[ "$state" == "running" ]]; then
        pass "$service container is running"
    else
        fail "$service container state: $state"
    fi

    if [[ "$health" == "healthy" ]]; then
        pass "$service healthcheck is healthy"
    elif [[ "$health" == "no-healthcheck" ]]; then
        warn "$service has no Docker healthcheck"
    else
        fail "$service health status: $health"
    fi

    if [[ "$restart" == "unless-stopped" || "$restart" == "always" ]]; then
        pass "$service restart policy: $restart"
    else
        warn "$service restart policy: $restart"
    fi
done

section "4. WEBSITE AND BACKEND HTTP"

if command -v curl >/dev/null 2>&1; then
    SITE_CODE="$(http_code http://127.0.0.1/)"
    HEALTH_CODE="$(http_code http://127.0.0.1/health)"

    if [[ "$SITE_CODE" == "200" ]]; then
        pass "Website responds HTTP $SITE_CODE"
    else
        fail "Website HTTP response: ${SITE_CODE:-no response}"
    fi

    if [[ "$HEALTH_CODE" == "200" ]]; then
        pass "Backend health endpoint through frontend responds HTTP 200"
    else
        fail "Backend health endpoint response: ${HEALTH_CODE:-no response}"
    fi

    DOCS_CODE="$(http_code http://127.0.0.1/docs)"

    if [[ "$DOCS_CODE" == "404" ]]; then
        pass "Production API documentation endpoint is hidden"
    elif [[ "$DOCS_CODE" == "000" ]]; then
        warn "Could not verify production docs endpoint"
    else
        warn "Production /docs returned HTTP $DOCS_CODE; verify exposure policy"
    fi
else
    fail "curl is unavailable; HTTP checks cannot run"
fi

section "5. DATABASE NETWORK SECURITY"

DB_ID="${CONTAINER_IDS[db]:-}"

if [[ -n "$DB_ID" ]]; then
    DB_PORTS="$(docker port "$DB_ID" 5432/tcp 2>/dev/null || true)"

    if [[ -z "$DB_PORTS" ]]; then
        pass "PostgreSQL port 5432 is not published on the host"
    else
        fail "PostgreSQL host port is published: $DB_PORTS"
    fi

    DB_VOLUME="$(docker inspect -f \
        '{{range .Mounts}}{{if eq .Destination "/var/lib/postgresql/data"}}{{.Name}}{{end}}{{end}}' \
        "$DB_ID" 2>/dev/null || true)"

    if [[ "$DB_VOLUME" == "gusteau_prod_postgres_data" ]]; then
        pass "PostgreSQL uses persistent production volume"
    elif [[ -n "$DB_VOLUME" ]]; then
        warn "PostgreSQL uses a different volume: $DB_VOLUME"
    else
        fail "Persistent PostgreSQL data volume was not detected"
    fi

    if [[ -n "$DB_VOLUME" ]] && docker volume inspect "$DB_VOLUME" >/dev/null 2>&1; then
        pass "Database volume exists"
    else
        fail "Database volume is missing"
    fi
else
    warn "Database network checks skipped because container is unavailable"
fi

section "6. BACKEND MODEL MOUNT"

BACKEND_ID="${CONTAINER_IDS[backend]:-}"

if [[ -n "$BACKEND_ID" ]]; then
    MODEL_MOUNT="$(docker inspect -f \
        '{{range .Mounts}}{{if eq .Destination "/app/backend/app/models"}}{{.RW}}{{end}}{{end}}' \
        "$BACKEND_ID" 2>/dev/null || true)"

    if [[ "$MODEL_MOUNT" == "false" ]]; then
        pass "Production model directory is mounted read-only"
    elif [[ "$MODEL_MOUNT" == "true" ]]; then
        warn "Production model directory is mounted read-write"
    else
        warn "Production model mount could not be verified"
    fi

    if docker exec "$BACKEND_ID" test -s /app/backend/app/models/production_model.pkl; then
        pass "Production model artifact is available inside backend"
    else
        fail "Production model artifact is missing inside backend"
    fi
fi

section "7. ENVIRONMENT AND SECRET PROTECTION"

if [[ -f "$ROOT/.env" ]]; then
    ENV_MODE="$(stat -c '%a' "$ROOT/.env")"

    if [[ "$ENV_MODE" == "600" || "$ENV_MODE" == "640" ]]; then
        pass ".env permissions are restricted: $ENV_MODE"
    else
        warn ".env permissions are $ENV_MODE; expected 600 or 640"
    fi
else
    fail ".env file is missing"
fi

if [[ -f "$ROOT/.gitignore" ]] && grep -Eq '(^|/)\.env([[:space:]]|$|/|\*)' "$ROOT/.gitignore"; then
    pass ".env exclusion rule found in .gitignore"
else
    warn ".env exclusion rule not verified in .gitignore"
fi

if [[ -f "$ROOT/.dockerignore" ]] && grep -Eq '(^|/)\.env([[:space:]]|$|/|\*)' "$ROOT/.dockerignore"; then
    pass ".env exclusion rule found in .dockerignore"
else
    warn ".env exclusion rule not verified in .dockerignore"
fi

section "8. SERVER NETWORK ADDRESS"

IPS="$(hostname -I 2>/dev/null || true)"
echo "Server addresses: ${IPS:-not detected}"

PRIVATE_FOUND=0
for ip in $IPS; do
    if [[ "$ip" =~ ^10\. ]] ||
       [[ "$ip" =~ ^192\.168\. ]] ||
       [[ "$ip" =~ ^172\.(1[6-9]|2[0-9]|3[0-1])\. ]]; then
        PRIVATE_FOUND=1
    fi
done

if [[ "$PRIVATE_FOUND" -eq 1 ]]; then
    warn "Server has a private LAN address; external public access is not established by this audit"
else
    warn "Public reachability has not been independently verified"
fi

section "9. FINAL RESULT"

TOTAL=$((PASS + WARN + FAIL))

echo "PASS: $PASS"
echo "WARN: $WARN"
echo "FAIL: $FAIL"
echo "TOTAL: $TOTAL"

{
    echo "# GusteauBot Cloud Closure Audit"
    echo
    echo "- Date: $(date -u)"
    echo "- PASS: $PASS"
    echo "- WARN: $WARN"
    echo "- FAIL: $FAIL"
    echo "- TOTAL: $TOTAL"
    echo
    if [[ "$FAIL" -eq 0 ]]; then
        echo "Result: No blocking failures detected."
    else
        echo "Result: Cloud closure has blocking failures."
    fi
    echo
    echo "See cloud_closure.log for full check details."
} > "$SUMMARY"

if [[ "$FAIL" -eq 0 ]]; then
    echo
    echo "[FINAL] CLOUD CLOSURE AUDIT: NO FAILURES"
else
    echo
    echo "[FINAL] CLOUD CLOSURE AUDIT: FAIL"
fi

echo "Report: ${REPORT_DIR#$ROOT/}"
echo "Log: ${LOG#$ROOT/}"
echo "Summary: ${SUMMARY#$ROOT/}"
