#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/reports/recommendation_closure_$STAMP"
mkdir -p "$OUT"

STATUS="$OUT/checks.tsv"
LOG="$OUT/audit.log"
SUMMARY="$OUT/RECOMMENDATION_CLOSURE.md"

touch "$STATUS" "$LOG"
exec > >(tee -a "$LOG") 2>&1

PASS=0
WARN=0
FAIL=0

record() {
    local state="$1"
    local name="$2"
    local detail="$3"

    printf '%s\t%s\t%s\n' "$state" "$name" "$detail" >> "$STATUS"
    printf '[%s] %s - %s\n' "$state" "$name" "$detail"

    case "$state" in
        PASS) PASS=$((PASS + 1)) ;;
        WARN) WARN=$((WARN + 1)) ;;
        FAIL) FAIL=$((FAIL + 1)) ;;
    esac
}

check_file() {
    local file="$1"
    local label="$2"

    if [[ -s "$file" ]]; then
        record PASS "$label" "File exists and is not empty: $file"
    else
        record FAIL "$label" "Missing or empty: $file"
    fi
}

check_pattern() {
    local pattern="$1"
    local file="$2"
    local label="$3"

    if [[ -s "$file" ]] && grep -Eiq "$pattern" "$file"; then
        record PASS "$label" "Implementation marker verified"
    else
        record FAIL "$label" "Expected implementation marker not found"
    fi
}

echo "=================================================="
echo " GUSTEAUBOT - RECOMMENDATION CLOSURE AUDIT"
echo "=================================================="
echo "Project: $ROOT"
echo "Started: $(date)"
echo "Output: ${OUT#$ROOT/}"
echo
echo "SAFE MODE:"
echo "- No model training"
echo "- No database writes"
echo "- No database or volume deletion"
echo "- No H2 weight changes"
echo "- No historical report modifications"
echo

SERVICE="backend/app/services/recommendation_service.py"
API="backend/app/api/recommendations.py"
FRONTEND="frontend/src/App.jsx"

echo "========== 1. PROJECT FILES =========="

check_file "$SERVICE" "Recommendation service"
check_file "$API" "Recommendation API"
check_file "$FRONTEND" "Frontend application"
check_file "scripts/test_cold_start_live_logic.py" "Cold-start test script"
check_file "backend/app/models/production_model.pkl" "Production model artifact"

if [[ -s datasets/raw/menu_catalog.csv ]]; then
    ROWS="$(python3 - <<'PY'
import csv
with open("datasets/raw/menu_catalog.csv", newline="", encoding="utf-8-sig") as f:
    print(sum(1 for _ in csv.reader(f)) - 1)
PY
)"
    if [[ "$ROWS" -eq 134 ]]; then
        record PASS "Menu catalog" "$ROWS items found"
    else
        record WARN "Menu catalog" "$ROWS items found; expected previous count was 134"
    fi
else
    record FAIL "Menu catalog" "Catalog missing or empty"
fi

echo
echo "========== 2. FIVE REQUIRED APPROACHES =========="

check_pattern 'get_demographic_recommendations|_demographic_smoothed_score' \
    "$SERVICE" "Demographic"

check_pattern 'calculate_knowledge_score|get_knowledge' \
    "$SERVICE" "Knowledge-Based"

check_pattern 'get_content_recommendations|TfidfVectorizer|cosine_similarity' \
    "$SERVICE" "Content-Based"

check_pattern 'predict_item_cf|calculate_item_similarities|item_cf' \
    "$SERVICE" "Item-Based Collaborative Filtering"

check_pattern 'train_matrix_factorization|predict_mf|FunkSVD|matrix_factorization' \
    "$SERVICE" "Matrix Factorization"

echo
echo "========== 3. HYBRID H2 =========="

if grep -Eq 'ITEM_CF_WEIGHT[[:space:]]*=[[:space:]]*0\.20' "$SERVICE" &&
   grep -Eq 'MF_WEIGHT[[:space:]]*=[[:space:]]*0\.20' "$SERVICE" &&
   grep -Eq 'KB_WEIGHT[[:space:]]*=[[:space:]]*0\.60' "$SERVICE"; then
    record PASS "H2 weights" "Item-CF 20%, MF 20%, KB 60%"
else
    record FAIL "H2 weights" "Expected 20/20/60 weights not verified"
fi

check_pattern 'hybrid_score|hybrid' "$SERVICE" "Hybrid scoring implementation"

echo
echo "========== 4. API AND FRONTEND =========="

check_pattern 'model.*h2|selected_model.*h2' "$API" "H2 API selection"
check_pattern 'model.*content|selected_model.*content' "$API" "Content API selection"
check_pattern 'model.*demographic|selected_model.*demographic' "$API" "Demographic API selection"

check_pattern 'recommendation|recommendations' "$FRONTEND" "Recommendation UI"

if grep -Eiq 'h2' "$FRONTEND" &&
   grep -Eiq 'content' "$FRONTEND" &&
   grep -Eiq 'demographic' "$FRONTEND"; then
    record PASS "Frontend model options" "H2, Content and Demographic markers found"
else
    record WARN "Frontend model options" "Could not verify all model names in App.jsx"
fi

if grep -RiqE 'rating|rate_item|create_rating' backend/app; then
    record PASS "Rating implementation" "Backend rating markers found"
else
    record FAIL "Rating implementation" "Rating markers not found"
fi

if [[ -s backend/app/api/auth.py &&
      -s backend/app/schemas/auth.py ]]; then
    record PASS "Authentication files" "API and schemas exist"
else
    record FAIL "Authentication files" "Authentication files missing"
fi

echo
echo "========== 5. EXISTING EVALUATION EVIDENCE =========="

for f in \
    reports/hybrid_final/hybrid_final_summary.csv \
    reports/hybrid_final/hybrid_final_per_user.csv \
    reports/final_evaluation/final_component_comparison_summary.csv \
    reports/final_evaluation/final_model_comparison.csv \
    reports/rating_prediction_models_comparison.csv \
    reports/recommendation_final_20261212_053839/metric_validation.txt
do
    check_file "$f" "Evaluation evidence"
done

if [[ -s reports/recommendation_final_20261212_053839/metric_validation.txt ]] &&
   grep -q '\[PASS\]' reports/recommendation_final_20261212_053839/metric_validation.txt &&
   ! grep -q '\[FAIL\]' reports/recommendation_final_20261212_053839/metric_validation.txt; then
    record PASS "Historical metric validation" "Existing metric validation has no FAIL markers"
else
    record WARN "Historical metric validation" "Review previous metric validation evidence"
fi

echo
echo "========== 6. COLD START EVIDENCE =========="

if [[ -s reports/recommendation_final_20261212_053839/FINAL_RECOMMENDATION_AUDIT.md ]] &&
   grep -qi 'Live cold-start tests.*PASS' \
       reports/recommendation_final_20261212_053839/FINAL_RECOMMENDATION_AUDIT.md; then
    record PASS "Cold-start evidence" "Previous live cold-start tests passed; not rerun"
else
    record WARN "Cold-start evidence" "Previous live cold-start result not verified"
fi

echo
echo "========== 7. PRODUCTION MODEL ARTIFACT =========="

ARTIFACT="backend/app/models/production_model.pkl"

if [[ -s "$ARTIFACT" ]]; then
    SIZE="$(stat -c '%s' "$ARTIFACT")"
    record PASS "Artifact size" "$SIZE bytes"

    if [[ "$SIZE" -gt 10000 ]]; then
        record PASS "Artifact integrity basic check" "Artifact is non-empty and above minimum size"
    else
        record FAIL "Artifact integrity basic check" "Artifact unexpectedly small"
    fi
else
    record FAIL "Production artifact" "Model artifact is missing"
fi

echo
echo "========== 8. PYTHON SYNTAX =========="

if python3 -m compileall -q backend/app; then
    record PASS "Backend Python syntax" "compileall completed successfully"
else
    record FAIL "Backend Python syntax" "Python compilation errors found"
fi

echo
echo "========== 9. DOCKER PRODUCTION SERVICES =========="

if docker compose -f docker-compose.prod.yml config -q; then
    record PASS "Production Compose config" "Configuration is valid"
else
    record FAIL "Production Compose config" "Compose configuration invalid"
fi

if docker compose -f docker-compose.prod.yml ps --status running -q backend | grep -q .; then
    record PASS "Backend container" "Backend container is running"
else
    record FAIL "Backend container" "Backend container is not running"
fi

if docker compose -f docker-compose.prod.yml ps --status running -q db | grep -q .; then
    record PASS "Database container" "Database container is running"
else
    record FAIL "Database container" "Database container is not running"
fi

if docker compose -f docker-compose.prod.yml ps --status running -q frontend | grep -q .; then
    record PASS "Frontend container" "Frontend container is running"
else
    record FAIL "Frontend container" "Frontend container is not running"
fi

echo
echo "========== 10. LIVE H2 SMOKE TEST =========="

if docker compose -f docker-compose.prod.yml exec -T backend \
    python -u -c '
import time
from app.services.recommendation_service import get_recommendations

start = time.time()
result = get_recommendations(user_id=6, limit=3)
elapsed = time.time() - start

if not result:
    raise RuntimeError("H2 returned an empty result")

print("H2 live smoke test: PASS")
print("Result type:", type(result).__name__)
print("Elapsed seconds:", round(elapsed, 3))
print("Result keys:", list(result.keys()) if isinstance(result, dict) else "N/A")
' ; then
    record PASS "Live H2 recommendation" "Production backend returned a non-empty result"
else
    record FAIL "Live H2 recommendation" "Production backend smoke test failed"
fi

echo
echo "========== FINAL RESULT =========="

TOTAL=$((PASS + WARN + FAIL))

echo "PASS: $PASS"
echo "WARN: $WARN"
echo "FAIL: $FAIL"
echo "TOTAL: $TOTAL"

cat > "$SUMMARY" <<EOF
# GusteauBot Recommendation Closure Audit

- Date: $(date)
- Project: GusteauBot Recommendation Cloud
- Mode: Read-only closure audit
- Model retraining: Not performed
- Database changes: None
- Docker volume changes: None

## Results

| Status | Count |
|---|---:|
| PASS | $PASS |
| WARN | $WARN |
| FAIL | $FAIL |
| TOTAL | $TOTAL |

## Detailed checks

See checks.tsv and audit.log in this report directory.

## Closure decision

EOF

if [[ "$FAIL" -eq 0 && "$WARN" -eq 0 ]]; then
    echo "PASS - Recommendation closure checks completed without warnings." >> "$SUMMARY"
    echo
    echo "[FINAL] RECOMMENDATION CLOSURE: PASS"
elif [[ "$FAIL" -eq 0 ]]; then
    echo "REVIEW - No failures, but warnings require review before closure." >> "$SUMMARY"
    echo
    echo "[FINAL] RECOMMENDATION CLOSURE: REVIEW WARNINGS"
else
    echo "FAIL - One or more required checks failed. Resolve them before closure." >> "$SUMMARY"
    echo
    echo "[FINAL] RECOMMENDATION CLOSURE: FAIL"
fi

echo
echo "Report: ${SUMMARY#$ROOT/}"
echo "Log: ${LOG#$ROOT/}"
echo "Checks: ${STATUS#$ROOT/}"
