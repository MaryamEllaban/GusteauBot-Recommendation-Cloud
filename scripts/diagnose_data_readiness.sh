#!/usr/bin/env bash
set +e

cd "$HOME/GusteauBot-Deploy/project" || exit 1

OUT="reports/data_readiness_$(date +%Y%m%d_%H%M%S).log"
mkdir -p reports

exec > >(tee "$OUT") 2>&1

section() {
    echo
    echo "=================================================="
    echo "$1"
    echo "=================================================="
}

section "1. SYNTHETIC USER GENERATOR"
if [ -f scripts/generate_synthetic_users.py ]; then
    sed -n '1,280p' scripts/generate_synthetic_users.py
else
    echo "[FAIL] generator not found"
fi

section "2. SYNTHETIC USER EXTENSION SCRIPT"
if [ -f scripts/extend_synthetic_users.py ]; then
    sed -n '1,300p' scripts/extend_synthetic_users.py
else
    echo "[WARN] extension script not found"
fi

section "3. USER ID AND DATASET MAPPING"
python3 - <<'PY'
import csv
from pathlib import Path

files = {
    "ratings": Path("datasets/processed/ratings.csv"),
    "user_counts": Path("datasets/processed/user_rating_counts.csv"),
    "menu": Path("datasets/raw/menu_catalog.csv"),
}

for label, path in files.items():
    print(f"\n--- {label}: {path}")
    if not path.exists():
        print("MISSING")
        continue

    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))

    print("rows:", len(rows))

    if label == "ratings":
        users = sorted({int(r["user_id"]) for r in rows})
        items = sorted({r["item_id"] for r in rows})
        pairs = [(r["user_id"], r["item_id"]) for r in rows]
        print("user_count:", len(users))
        print("user_id_min:", min(users) if users else None)
        print("user_id_max:", max(users) if users else None)
        print("first_30_user_ids:", users[:30])
        print("last_30_user_ids:", users[-30:])
        print("unique_user_item_pairs:", len(set(pairs)))
        print("duplicate_user_item_pairs:", len(pairs) - len(set(pairs)))
        print("item_count:", len(items))
        print("item_ids_sample:", items[:15])

    elif label == "user_counts":
        ids = sorted(int(r["user_id"]) for r in rows)
        print("unique_user_ids:", len(set(ids)))
        print("user_id_min:", min(ids) if ids else None)
        print("user_id_max:", max(ids) if ids else None)
        print("first_20:", ids[:20])
        print("last_20:", ids[-20:])

    elif label == "menu":
        ids = [r["item_id"] for r in rows]
        print("unique_item_ids:", len(set(ids)))
        print("duplicate_item_ids:", len(ids) - len(set(ids)))
        print("first_10:", ids[:10])
        print("last_10:", ids[-10:])
PY

section "4. DATABASE INITIALIZATION SCHEMA"
sed -n '1,260p' database/init/001_schema.sql
echo
sed -n '1,220p' database/init/002_synthetic_users.sql

section "5. BACKEND ROUTES AND APP CONFIGURATION"
sed -n '1,220p' backend/app/main.py
echo
sed -n '1,180p' backend/app/api/recommendations.py

section "6. INTERNAL BACKEND HTTP CHECKS"
docker compose -f docker-compose.prod.yml exec -T backend python - <<'PY'
import urllib.request
import urllib.error

paths = [
    "/",
    "/health",
    "/openapi.json",
    "/docs",
]

for path in paths:
    url = "http://127.0.0.1:8000" + path
    print("\n---", path)
    try:
        with urllib.request.urlopen(url, timeout=8) as response:
            body = response.read(500).decode("utf-8", "replace")
            print("HTTP:", response.status)
            print("CONTENT:", body[:350].replace("\n", " "))
    except urllib.error.HTTPError as e:
        print("HTTP:", e.code)
        print("BODY:", e.read(300).decode("utf-8", "replace"))
    except Exception as e:
        print("ERROR:", type(e).__name__, str(e))
PY

section "7. FRONTEND PROXY AND SERVER CONFIGURATION"
find frontend -maxdepth 5 -type f \
  \( -iname '*nginx*' -o -name 'vite.config.*' -o -name 'default.conf' \) \
  -print

while IFS= read -r file; do
    [ -f "$file" ] || continue
    echo
    echo "--- $file"
    sed -n '1,240p' "$file"
done < <(
    find frontend -maxdepth 5 -type f \
      \( -iname '*nginx*' -o -name 'vite.config.*' -o -name 'default.conf' \)
)

section "8. API PREFIX AND FRONTEND API CALLS"
grep -RniE \
  'api/v1|baseURL|localhost:8000|/recommendations|/ratings|/preferences' \
  backend/app frontend/src \
  --include='*.py' --include='*.js' --include='*.jsx' \
  --exclude-dir=node_modules 2>/dev/null | head -180

section "9. REPORT"
echo "READINESS INSPECTION COMPLETE"
echo "Report: $OUT"
echo "No application or database data was intentionally modified."
