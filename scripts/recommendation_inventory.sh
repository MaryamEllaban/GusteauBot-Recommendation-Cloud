#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p reports
STAMP="$(date +%Y%m%d_%H%M%S)"
LOG="reports/recommendation_inventory_${STAMP}.txt"

exec > >(tee "$LOG") 2>&1

section() {
    echo
    echo "=================================================="
    echo "$1"
    echo "=================================================="
}

section "1. PROJECT AND DATASET COUNTS"

for f in datasets/raw/*.csv datasets/splits/fold_*/train.csv datasets/splits/fold_*/test.csv; do
    [ -f "$f" ] || continue
    printf "%-65s rows=" "$f"
    awk 'END {print NR-1}' "$f"
done

section "2. ALL RECOMMENDATION SCRIPTS"

find scripts -maxdepth 2 -type f \
    \( -iname '*recommend*' -o -iname '*evaluat*' \
       -o -iname '*cold*' -o -iname '*hybrid*' \
       -o -iname '*demographic*' -o -iname '*significance*' \
       -o -iname '*metric*' -o -iname '*test*' \) \
    -printf '%p\n' | sort

section "3. ALL EXISTING EVALUATION REPORTS"

find reports -type f \
    \( -iname '*.csv' -o -iname '*.json' -o -iname '*.txt' \
       -o -iname '*.md' \) \
    ! -path 'reports/recommendation_inventory_*' \
    -printf '%TY-%Tm-%Td %TH:%TM  %s bytes  %p\n' | sort

section "4. CSV REPORT STRUCTURE"

python3 - <<'PY'
import csv
from pathlib import Path

for p in sorted(Path("reports").rglob("*.csv")):
    try:
        with p.open("r", encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f)
            header = next(reader, [])
            rows = sum(1 for _ in reader)
        print(f"\nFILE: {p}")
        print(f"ROWS: {rows}")
        print(f"COLUMNS: {', '.join(header)}")
    except Exception as e:
        print(f"\nUNREADABLE: {p} :: {e}")
PY

section "5. EVALUATION SCRIPT OUTPUT TARGETS"

grep -nE \
'OUTPUT_DIR|to_csv|to_json|write_text|precision_at|recall_at|ndcg_at|rmse|mae|FOLD_COUNT|EPOCHS|def main' \
scripts/evaluate_*.py scripts/*hybrid*.py scripts/*demographic*.py \
scripts/*cold*.py scripts/*significance*.py 2>/dev/null || true

section "6. TEST FILES"

find . -maxdepth 4 -type f \
    \( -name 'test_*.py' -o -name '*_test.py' \
       -o -name '*.spec.js' -o -name '*.test.js' \
       -o -name '*.test.jsx' \) \
    ! -path './.venv/*' \
    ! -path './node_modules/*' \
    -printf '%p\n' | sort

section "7. RECOMMENDATION SOURCE FILES"

find backend -type f -name '*.py' -print0 |
    xargs -0 grep -nE \
    'demographic|knowledge|content|collaborative|matrix.factor|hybrid|cold.start|precision|recall|ndcg|rmse|mae' \
    2>/dev/null | head -250 || true

section "8. DOCKER STATUS (READ ONLY)"

docker compose ps

section "9. INVENTORY COMPLETE"

echo "No application code, database, user data, or historical evaluation was modified."
echo "Inventory log: $LOG"
