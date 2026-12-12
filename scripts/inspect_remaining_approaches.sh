#!/usr/bin/env bash
set -u

echo "========== DATABASE TABLES AND COLUMNS =========="
docker compose exec -T db sh -lc \
'psql -U "$POSTGRES_USER" -d "$POSTGRES_DB" -P pager=off -c "
SELECT table_name, column_name, data_type
FROM information_schema.columns
WHERE table_schema = '\''public'\''
ORDER BY table_name, ordinal_position;
"' 2>&1

echo
echo "========== CONTENT-BASED IMPLEMENTATION =========="
sed -n '1,280p' scripts/evaluate_content_based.py

echo
echo "========== DEMOGRAPHIC IMPLEMENTATION =========="
sed -n '1,260p' scripts/evaluate_demographic.py

echo
echo "========== USER AND PREFERENCE SCHEMAS =========="
find backend/app -type f -name '*.py' \
  ! -path '*/__pycache__/*' -print0 |
xargs -0 grep -nEi \
  'age|birth|gender|demograph|user_id|preferred_categories|budget_min'

echo
echo "========== FRONTEND APP STRUCTURE =========="
sed -n '1,260p' frontend/src/App.jsx
sed -n '390,510p' frontend/src/App.jsx

echo
echo "========== COLD START TEST FILE =========="
ls -lh scripts/test_cold_start_live_logic.py
