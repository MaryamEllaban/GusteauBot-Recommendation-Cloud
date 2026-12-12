#!/usr/bin/env bash

set +e

ROOT="$HOME/GusteauBot-Deploy/project"
cd "$ROOT" || exit 1

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT_DIR="reports/diagnosis_${STAMP}"
mkdir -p "$OUT_DIR"
REPORT="$OUT_DIR/diagnosis.log"

exec > >(tee "$REPORT") 2>&1

section() {
    echo
    echo "============================================================"
    echo " $1"
    echo "============================================================"
}

check() {
    echo
    echo ">>> $*"
    "$@"
    RC=$?
    if [ "$RC" -eq 0 ]; then
        echo "[PASS] exit_code=$RC"
    else
        echo "[WARN] exit_code=$RC"
    fi
    return 0
}

echo "GUSTEAUBOT PRODUCTION DIAGNOSIS"
echo "Date: $(date -Is)"
echo "Host: $(hostname)"
echo "Project: $ROOT"
echo "Report: $REPORT"
echo "Mode: READ ONLY (report files are the only files created)"

section "1. OPERATING SYSTEM AND RESOURCES"
uname -a
if command -v lsb_release >/dev/null 2>&1; then
    lsb_release -a 2>/dev/null
fi
free -h
df -h "$ROOT"
nproc

section "2. DOCKER VERSIONS AND SERVICE STATUS"
docker --version
docker compose version
check systemctl is-active docker
check docker compose -f docker-compose.prod.yml config -q
docker compose -f docker-compose.prod.yml ps

section "3. CONTAINER HEALTH DETAILS"
docker ps --format 'table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}'
for container in $(docker compose -f docker-compose.prod.yml ps -q); do
    docker inspect --format \
      'name={{.Name}} status={{.State.Status}} health={{if .State.Health}}{{.State.Health.Status}}{{else}}not-configured{{end}}' \
      "$container" 2>/dev/null
done

section "4. HTTP AND API HEALTH"
for URL in \
    "http://127.0.0.1/" \
    "http://127.0.0.1/health" \
    "http://127.0.0.1/docs" \
    "http://127.0.0.1/openapi.json"
do
    echo "--- $URL"
    curl -sS -L --max-time 10 \
      -o /dev/null \
      -w 'HTTP=%{http_code} content_type=%{content_type} time=%{time_total}s\n' \
      "$URL"
    echo "curl_exit=$?"
done

section "5. DATABASE SCHEMA AND DATA"
docker compose -f docker-compose.prod.yml exec -T db \
  sh -lc 'psql -v ON_ERROR_STOP=1 -U "$POSTGRES_USER" -d "$POSTGRES_DB"' <<'SQL'
\pset pager off
\echo '--- TABLES'
SELECT table_name
FROM information_schema.tables
WHERE table_schema='public'
ORDER BY table_name;

\echo '--- COLUMN DEFINITIONS'
SELECT table_name, column_name, data_type, is_nullable
FROM information_schema.columns
WHERE table_schema='public'
ORDER BY table_name, ordinal_position;

\echo '--- USERS'
SELECT
 COUNT(*) AS total_users,
 COUNT(*) FILTER (WHERE is_active) AS active_users,
 COUNT(*) FILTER (WHERE is_synthetic) AS synthetic_users,
 COUNT(*) FILTER (WHERE NOT is_synthetic) AS regular_users
FROM users;

\echo '--- ACCOUNT IDENTITIES (NO PRIVATE FIELDS)'
SELECT user_id, username, is_active, is_synthetic
FROM users ORDER BY user_id;

\echo '--- TABLE COUNTS'
SELECT 'menu_items' AS table_name, COUNT(*) AS rows FROM menu_items
UNION ALL SELECT 'user_preferences', COUNT(*) FROM user_preferences
UNION ALL SELECT 'ratings', COUNT(*) FROM ratings
UNION ALL SELECT 'interactions', COUNT(*) FROM interactions;

\echo '--- RATINGS VALIDATION'
SELECT
 COUNT(*) AS total_ratings,
 COUNT(DISTINCT user_id) AS users_with_ratings,
 COUNT(DISTINCT item_id) AS rated_items,
 MIN(rating) AS min_rating,
 MAX(rating) AS max_rating,
 ROUND(AVG(rating)::numeric,3) AS average_rating
FROM ratings;

\echo '--- ORPHAN RATINGS'
SELECT COUNT(*) AS orphan_ratings
FROM ratings r
LEFT JOIN users u ON u.user_id=r.user_id
LEFT JOIN menu_items m ON m.item_id=r.item_id
WHERE u.user_id IS NULL OR m.item_id IS NULL;

\echo '--- USERS WITHOUT PREFERENCES'
SELECT COUNT(*) AS users_without_preferences
FROM users u
LEFT JOIN user_preferences p ON p.user_id=u.user_id
WHERE p.user_id IS NULL;

\echo '--- USER ID SEQUENCE'
SELECT pg_get_serial_sequence('users','user_id') AS sequence_name;
SELECT last_value, is_called FROM users_user_id_seq;

\echo '--- FOREIGN KEY CONSTRAINTS'
SELECT conrelid::regclass AS table_name, conname, confrelid::regclass AS references_table
FROM pg_constraint
WHERE contype='f'
ORDER BY 1,2;
SQL
echo "database_command_exit=$?"

section "6. DATASET FILES AND CSV VALIDATION"
python3 - <<'PY'
import csv
from pathlib import Path

candidates = [
    "datasets/raw/menu_catalog.csv",
    "datasets/processed/ratings.csv",
    "datasets/processed/menu_metadata.csv",
    "datasets/processed/user_rating_counts.csv",
]

for filename in candidates:
    path = Path(filename)
    print(f"\n--- {filename}")
    if not path.exists():
        print("[WARN] file_missing")
        continue

    try:
        with path.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.DictReader(f)
            rows = list(reader)
            fields = reader.fieldnames or []

        print("[PASS] readable_csv")
        print("rows:", len(rows))
        print("columns:", fields)

        for key in ("item_id", "user_id", "rating"):
            if key in fields:
                values = [r.get(key, "").strip() for r in rows]
                print(
                    f"{key}: distinct={len(set(values))}, "
                    f"empty={sum(not x for x in values)}"
                )

        if "rating" in fields:
            nums = []
            invalid = 0
            for row in rows:
                try:
                    nums.append(float(row["rating"]))
                except (ValueError, TypeError):
                    invalid += 1
            print("rating_invalid:", invalid)
            if nums:
                print("rating_min:", min(nums), "rating_max:", max(nums))

    except Exception as exc:
        print("[FAIL] csv_read_error:", type(exc).__name__, str(exc))
PY

section "7. PROJECT FILES AND DEPLOYMENT CONFIGURATION"
for FILE in \
    README.md \
    docker-compose.prod.yml \
    docker-compose.yml \
    backend/Dockerfile \
    frontend/Dockerfile \
    frontend/dist/index.html \
    database/init/001_schema.sql \
    database/init/002_synthetic_users.sql \
    deliverables/GusteauBot_Final_Project_Report.pdf \
    deliverables/GusteauBot_Final_Project_Report.docx \
    deliverables/PROJECT_COMPLETION_STATUS.txt
do
    if [ -f "$FILE" ]; then
        printf '[PASS] %-65s size=%s bytes\n' "$FILE" "$(stat -c %s "$FILE")"
    else
        printf '[WARN] missing: %s\n' "$FILE"
    fi
done

section "8. RECOMMENDATION IMPLEMENTATION MARKERS"
for FILE in \
    backend/app/services/recommendation_service.py \
    backend/app/api/recommendations.py \
    backend/app/main.py
do
    if [ -f "$FILE" ]; then
        echo "--- $FILE"
        grep -nEi \
          'hybrid|knowledge|content|demographic|collaborative|matrix.factor|cold.start|item.based|weight|recommend' \
          "$FILE" | head -100
    else
        echo "[WARN] missing: $FILE"
    fi
done

section "9. API ROUTES AND FRONTEND ENTRY POINTS"
if [ -d backend/app/api ]; then
    find backend/app/api -maxdepth 1 -type f -name '*.py' -printf '%f\n' | sort
fi
if [ -d frontend/src ]; then
    find frontend/src -maxdepth 3 -type f \
      \( -name '*.jsx' -o -name '*.tsx' -o -name '*.js' -o -name '*.ts' \) \
      -printf '%p\n' | sort
fi

section "10. EXISTING REPORTS AND EVALUATION ARTIFACTS"
find reports -maxdepth 3 -type f \
  \( -name '*.csv' -o -name '*.json' -o -name '*.txt' -o -name '*.md' \) \
  -printf '%p (%s bytes)\n' 2>/dev/null | sort | head -250

section "11. TESTS AND AUDIT SCRIPTS (DISCOVERY ONLY)"
find tests scripts -maxdepth 2 -type f \
  \( -iname '*test*' -o -iname '*audit*' -o -iname '*check*' -o -iname '*diagnos*' \) \
  -printf '%p\n' 2>/dev/null | sort

section "12. DOCUMENTATION PLACEHOLDERS AND DEPLOYMENT REFERENCES"
grep -nEi \
  'TODO|TBD|PLACEHOLDER|YOUR NAME|STUDENT NAME|SUPERVISOR|localhost:8081|Ubuntu 22|WSL2|192\.168\.' \
  README.md deliverables/PROJECT_COMPLETION_STATUS.txt docs \
  2>/dev/null | head -150

section "13. ENVIRONMENT FILE SAFETY"
if [ -f .env ]; then
    stat -c '.env exists; permissions=%a; owner=%U; group=%G; size=%s bytes' .env
    if [ "$(stat -c %a .env)" = "600" ]; then
        echo "[PASS] .env permissions are 600"
    else
        echo "[WARN] .env permissions are not 600"
    fi
else
    echo "[WARN] .env file not found"
fi
echo "Secret values were not read or printed."

section "14. DIAGNOSIS SUMMARY"
echo "Diagnosis completed: $(date -Is)"
echo "Report file: $REPORT"
echo "No database rows, Docker volumes, application source files, or environment values were intentionally modified."
echo "Review all WARN/FAIL findings before preparing any repair."

echo
echo "REPORT_COMPLETE"
