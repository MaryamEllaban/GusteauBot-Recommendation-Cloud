#!/usr/bin/env bash
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
export GOMAXPROCS=1

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/reports/data_documentation_review_$STAMP"
mkdir -p "$OUT"

LOG="$OUT/review.log"
REPORT="$OUT/DATA_DOCUMENTATION_REVIEW.md"

exec > >(tee -a "$LOG") 2>&1

PASS=0
WARN=0
FAIL=0

pass() { echo "[PASS] $1"; PASS=$((PASS+1)); }
warn() { echo "[WARN] $1"; WARN=$((WARN+1)); }
fail() { echo "[FAIL] $1"; FAIL=$((FAIL+1)); }
section() { echo; echo "========== $1 =========="; }

echo "=================================================="
echo " GUSTEAUBOT - DATA & DOCUMENTATION REVIEW"
echo "=================================================="
echo "Project: $ROOT"
echo "Started: $(date -u)"
echo "Mode: READ ONLY"
echo "No database writes, model training, or service changes."

section "1. PROJECT DOCUMENTATION"

for f in README.md docs; do
    if [[ -s "$ROOT/$f" ]]; then
        pass "Documentation exists: $f"
    else
        fail "Documentation missing or empty: $f"
    fi
done

if [[ -d docs ]]; then
    echo
    echo "Documentation files:"
    find docs -maxdepth 3 -type f -printf '%p (%s bytes)\n' | sort
fi

if [[ -s README.md ]]; then
    echo
    echo "README headings:"
    grep -nE '^#{1,4} ' README.md | head -n 80 || true
fi

section "2. DATASET INVENTORY"

if [[ -d datasets ]]; then
    pass "datasets directory exists"
    find datasets -maxdepth 4 -type f \
        -printf '%p (%s bytes)\n' | sort | tee "$OUT/dataset_inventory.txt"
else
    fail "datasets directory is missing"
fi

for f in datasets/raw/menu_catalog.csv datasets/raw/menu_catalog.json; do
    if [[ -s "$f" ]]; then
        pass "Menu dataset exists: $f"
        if [[ "$f" == *.csv ]]; then
            echo "CSV rows including header: $(wc -l < "$f")"
            echo "CSV header:"
            head -n 1 "$f"
        else
            echo "JSON first 500 characters:"
            head -c 500 "$f"
            echo
        fi
    else
        warn "Expected menu dataset missing or empty: $f"
    fi
done

section "3. DATA PROVENANCE AND SYNTHETIC DATA"

if [[ -s docs/synthetic_data_plan.md ]]; then
    pass "Synthetic data plan exists"
    cat docs/synthetic_data_plan.md
else
    warn "Synthetic data plan is missing"
fi

echo
echo "Provenance references found in project documentation/data:"
grep -RniE \
    'source|provenance|dataset|synthetic|generated|menu_catalog|source_page|MovieLens|Goodbooks|restaurant|Golden Jewel' \
    README.md docs datasets/raw \
    --include='*.md' --include='*.csv' --include='*.json' \
    2>/dev/null | head -n 160 || true

section "4. MENU SOURCE DOCUMENT"

echo "Known source from the PDF supplied in this conversation:"
echo "- Restaurant/brand: Golden Jewel Ismailia Hotel & Resort"
echo "- Document: Jewel Menu.pdf"
echo "- Pages: 21"
echo "- Menu content: pages 3-21"
echo "- Public URL: not established from the supplied PDF"

PDF_FOUND=0
while IFS= read -r -d '' f; do
    PDF_FOUND=1
    echo "Project PDF: $f ($(stat -c '%s bytes' "$f"))"
    file "$f" || true
done < <(find . -type f -iname '*.pdf' -not -path './.git/*' -print0)

if [[ "$PDF_FOUND" -eq 1 ]]; then
    pass "At least one PDF exists inside the project"
else
    warn "No PDF source/report found inside the project"
fi

section "5. FINAL REPORT"

REPORT_PDF="deliverables/GusteauBot_Final_Project_Report.pdf"

if [[ -s "$REPORT_PDF" ]]; then
    pass "Final project PDF exists"
    file "$REPORT_PDF"
    echo "Size: $(stat -c '%s bytes' "$REPORT_PDF")"
    if command -v pdfinfo >/dev/null 2>&1; then
        pdfinfo "$REPORT_PDF" | head -n 18
    else
        warn "pdfinfo unavailable; page count not independently checked"
    fi
else
    fail "Final project PDF is missing"
fi

section "6. EVALUATION EVIDENCE"

for f in \
    reports/hybrid_final/hybrid_final_summary.csv \
    reports/rating_prediction_models_comparison.csv \
    reports/final_evaluation/final_ranking_summary.csv
do
    if [[ -s "$f" ]]; then
        pass "Evaluation evidence exists: $f"
        echo "--- $f"
        head -n 12 "$f"
    else
        warn "Evaluation evidence missing: $f"
    fi
done

section "7. DOCUMENTATION CONSISTENCY MARKERS"

for term in \
    "Docker" \
    "Ubuntu" \
    "cold-start" \
    "Precision" \
    "Recall" \
    "NDCG" \
    "RMSE" \
    "MAE"
do
    if grep -Rqi "$term" README.md docs deliverables 2>/dev/null; then
        pass "Documentation mentions: $term"
    else
        warn "Documentation reference not found: $term"
    fi
done

section "8. FINAL SUMMARY"

TOTAL=$((PASS+WARN+FAIL))
echo "PASS: $PASS"
echo "WARN: $WARN"
echo "FAIL: $FAIL"
echo "TOTAL: $TOTAL"

{
    echo "# GusteauBot Data & Documentation Review"
    echo
    echo "- Date: $(date -u)"
    echo "- PASS: $PASS"
    echo "- WARN: $WARN"
    echo "- FAIL: $FAIL"
    echo "- TOTAL: $TOTAL"
    echo
    echo "## Menu source identified"
    echo "- Golden Jewel Ismailia Hotel & Resort"
    echo "- Source file supplied: Jewel Menu.pdf (21 pages)"
    echo "- A public URL was not established."
    echo
    echo "## Result"
    if [[ "$FAIL" -eq 0 ]]; then
        echo "No blocking file-presence failures detected. Review warnings and content manually."
    else
        echo "Blocking failures detected. Resolve them before closing this milestone."
    fi
    echo
    echo "See review.log and dataset_inventory.txt for details."
} > "$REPORT"

if [[ "$FAIL" -eq 0 ]]; then
    echo "[FINAL] DATA & DOCUMENTATION REVIEW: NO BLOCKING FAILURES"
else
    echo "[FINAL] DATA & DOCUMENTATION REVIEW: FAIL"
fi

echo "Report: ${REPORT#$ROOT/}"
echo "Log: ${LOG#$ROOT/}"
