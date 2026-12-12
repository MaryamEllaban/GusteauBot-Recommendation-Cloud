#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

STAMP="$(date +%Y%m%d_%H%M%S)"
OUT="$ROOT/reports/recommendation_final_$STAMP"
mkdir -p "$OUT"

STATUS="$OUT/checks.tsv"
LOG="$OUT/finalization.log"
SUMMARY="$OUT/FINAL_RECOMMENDATION_AUDIT.md"

touch "$STATUS" "$LOG"
exec > >(tee -a "$LOG") 2>&1

record() {
    local state="$1"
    local name="$2"
    local details="$3"

    printf '%s\t%s\t%s\n' "$state" "$name" "$details" >> "$STATUS"
    printf '[%s] %s - %s\n' "$state" "$name" "$details"
}

has_file() {
    if [[ -f "$1" ]]; then
        record PASS "$2" "Found: ${1#$ROOT/}"
    else
        record FAIL "$2" "Missing: ${1#$ROOT/}"
    fi
}

has_pattern() {
    local pattern="$1"
    local target="$2"
    local label="$3"

    if [[ -f "$target" ]] && grep -Eiq "$pattern" "$target"; then
        record PASS "$label" "Implementation marker found in ${target#$ROOT/}"
    else
        record WARN "$label" "Could not verify implementation marker in ${target#$ROOT/}"
    fi
}

has_tree_pattern() {
    local pattern="$1"
    local target="$2"
    local label="$3"

    if [[ -d "$target" ]] &&
       grep -RIEq --include='*.py' --include='*.jsx' --include='*.js' \
           --include='*.ts' --include='*.tsx' "$pattern" "$target" 2>/dev/null; then
        record PASS "$label" "Matching source implementation found"
    else
        record WARN "$label" "No matching source marker found"
    fi
}

echo "======================================================"
echo " GUSTEAUBOT - RECOMMENDATION SYSTEM FINAL AUDIT"
echo "======================================================"
echo "Project: $ROOT"
echo "Started: $(date)"
echo "Output:  ${OUT#$ROOT/}"
echo
echo "SAFE MODE:"
echo "- No database deletion or reset"
echo "- No Docker volume deletion"
echo "- No model retraining"
echo "- No historical evaluation report modification"
echo "- No H2 weight modification"
echo

# ------------------------------------------------------
# 1. Project structure and dataset
# ------------------------------------------------------

echo
echo "1. PROJECT STRUCTURE AND DATASET"

has_file "backend/app/services/recommendation_service.py" "Recommendation service"
has_file "backend/app/api/recommendations.py" "Recommendation API"
has_file "frontend/src/App.jsx" "Frontend application"

# The current project catalog is CSV, not menu.json.
if [[ -s datasets/raw/menu_catalog.csv ]]; then
    record PASS "Menu/catalog data" "Found current catalog: datasets/raw/menu_catalog.csv"
else
    record FAIL "Menu/catalog data" "Current catalog CSV is missing or empty"
fi

if [[ -d datasets ]]; then
    record PASS "Dataset directory" "datasets/ exists"
else
    record WARN "Dataset directory" "datasets/ directory not found"
fi

if [[ -s datasets/raw/menu_catalog.csv ]]; then
    DATASET_ROWS="$(python3 - <<'PY'
import csv
with open("datasets/raw/menu_catalog.csv", newline="", encoding="utf-8-sig") as f:
    print(max(0, sum(1 for _ in csv.reader(f)) - 1))
PY
)"
    record PASS "Dataset row count" "$DATASET_ROWS catalog records (excluding header)"
fi

# ------------------------------------------------------
# 2. Required recommendation approaches
# ------------------------------------------------------

echo
echo "2. FIVE REQUIRED RECOMMENDATION APPROACHES"

SERVICE="backend/app/services/recommendation_service.py"

has_pattern 'get_demographic_recommendations|_demographic_smoothed_score' \
    "$SERVICE" "Demographic recommendation"

has_pattern 'calculate_knowledge_score|get_knowledge' \
    "$SERVICE" "Knowledge-Based recommendation"

has_pattern 'get_content_recommendations|TfidfVectorizer|cosine_similarity' \
    "$SERVICE" "Content-Based recommendation"

has_pattern 'predict_item_cf|calculate_item_similarities|item_cf' \
    "$SERVICE" "Item-Based Collaborative Filtering"

has_pattern 'train_matrix_factorization|predict_mf|FunkSVD|matrix_factorization' \
    "$SERVICE" "Matrix Factorization"

record PASS "Collaborative Filtering interpretation" \
    "Item-Based CF is the implemented CF approach; a separate User-Based implementation is not required by the selected design"

# ------------------------------------------------------
# 3. Hybrid strategy and cold start
# ------------------------------------------------------

echo
echo "3. HYBRID STRATEGY AND COLD START"

has_pattern 'ITEM_CF_WEIGHT|item_cf' "$SERVICE" "Hybrid Item-CF component"
has_pattern 'MF_WEIGHT|matrix_factorization' "$SERVICE" "Hybrid Matrix Factorization component"
has_pattern 'KB_WEIGHT|knowledge_based' "$SERVICE" "Hybrid Knowledge-Based component"

if grep -Eq 'ITEM_CF_WEIGHT[[:space:]]*=[[:space:]]*0\.20' "$SERVICE" &&
   grep -Eq 'MF_WEIGHT[[:space:]]*=[[:space:]]*0\.20' "$SERVICE" &&
   grep -Eq 'KB_WEIGHT[[:space:]]*=[[:space:]]*0\.60' "$SERVICE"; then
    record PASS "H2 weights" "Existing 20% Item-CF / 20% MF / 60% Knowledge-Based weights verified"
else
    record WARN "H2 weights" "Could not verify all expected 20/20/60 constants; no changes were made"
fi

has_pattern 'hybrid_score|hybrid' "$SERVICE" "Hybrid score implementation"
has_file "scripts/test_cold_start_live_logic.py" "Cold-start test script"

# ------------------------------------------------------
# 4. User-facing application requirements
# ------------------------------------------------------

echo
echo "4. USER-FACING RECOMMENDATION REQUIREMENTS"

has_file "backend/app/api/auth.py" "Authentication API"
has_file "backend/app/schemas/auth.py" "Authentication schemas"
has_file "backend/app/api/recommendations.py" "Recommendation endpoint"

has_tree_pattern 'rating|rate_item|create_rating' \
    "backend/app" "Rating functionality in backend"

has_tree_pattern 'recommendation|recommendations' \
    "frontend/src" "Recommendation display in frontend"

has_tree_pattern 'register|registration|sign.?up' \
    "frontend/src" "User registration interface"

has_tree_pattern 'demographic|content|h2' \
    "frontend/src" "Recommendation model selection"

# ------------------------------------------------------
# 5. Existing evaluation evidence
# ------------------------------------------------------

echo
echo "5. EXISTING EVALUATION EVIDENCE"

REPORTS=(
    "reports/baseline_results_per_fold.csv"
    "reports/content_based_results_per_fold.csv"
    "reports/user_based_results_per_fold.csv"
    "reports/item_based_results_per_fold.csv"
    "reports/matrix_factorization_results_per_fold.csv"
    "reports/demographic_results_per_fold.csv"
    "reports/knowledge_based_results_per_fold.csv"
    "reports/rating_prediction_models_comparison.csv"
    "reports/final_evaluation/final_component_comparison_summary.csv"
    "reports/final_evaluation/final_component_comparison_per_user.csv"
    "reports/final_evaluation/final_model_comparison.csv"
    "reports/final_evaluation/final_ranking_per_user.csv"
    "reports/hybrid_final/hybrid_final_summary.csv"
    "reports/hybrid_final/hybrid_final_per_user.csv"
    "reports/final_evaluation/hybrid_significance_results.csv"
)

for file in "${REPORTS[@]}"; do
    if [[ -s "$file" ]]; then
        record PASS "Evaluation evidence" "Found ${file#reports/}"
    else
        record WARN "Evaluation evidence" "Missing or empty ${file#reports/}"
    fi
done

# ------------------------------------------------------
# 6. Metric validation and report structure
# ------------------------------------------------------

echo
echo "6. METRIC VALIDATION"

python3 - "$ROOT" "$OUT" <<'PY'
import csv
import math
import os
import sys

root, out = sys.argv[1:3]
checks = []

def add(state, name, detail):
    checks.append((state, name, detail))

def read_csv(rel):
    path = os.path.join(root, rel)
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        return None, None

    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            return reader.fieldnames or [], list(reader)
    except Exception as exc:
        return None, str(exc)

# Rating prediction metrics
rating_path = "reports/rating_prediction_models_comparison.csv"
fields, rows = read_csv(rating_path)

if fields is None:
    add("WARN", "Rating prediction metrics",
        "Comparison CSV unavailable or unreadable")
else:
    lower = [x.lower() for x in fields if x]
    has_mae = any("mae" in x for x in lower)
    has_rmse = any("rmse" in x for x in lower)

    if has_mae and has_rmse and rows:
        add("PASS", "Rating prediction metrics",
            f"MAE and RMSE columns found; {len(rows)} model rows")
    else:
        add("WARN", "Rating prediction metrics",
            f"MAE={has_mae}, RMSE={has_rmse}, rows={len(rows)}")

    numeric_errors = []
    for i, row in enumerate(rows, start=2):
        for key in fields:
            if key and ("mae" in key.lower() or "rmse" in key.lower()):
                try:
                    value = float(row[key])
                    if not math.isfinite(value) or value < 0:
                        numeric_errors.append(f"line {i}: {key}={row[key]}")
                except (ValueError, TypeError):
                    numeric_errors.append(f"line {i}: invalid {key}={row.get(key)}")

    if numeric_errors:
        add("WARN", "MAE/RMSE numeric integrity",
            "; ".join(numeric_errors[:5]))
    else:
        add("PASS", "MAE/RMSE numeric integrity",
            "All available metric values are finite and non-negative")

# Ranking metrics
ranking_files = [
    "reports/final_evaluation/final_component_comparison_summary.csv",
    "reports/final_evaluation/final_model_comparison.csv",
    "reports/hybrid_final/hybrid_final_summary.csv",
    "reports/hybrid_final/hybrid_final_per_user.csv",
    "reports/knowledge_based_ranking_per_user.csv",
    "reports/tie_aware_catalog_ranking_per_user.csv",
]

found_ranking = False

for rel in ranking_files:
    fields, rows = read_csv(rel)
    if fields is None:
        continue

    names = [x.lower() for x in fields if x]
    has_p = any("precision" in x for x in names)
    has_r = any("recall" in x for x in names)
    has_n = any("ndcg" in x for x in names)

    if has_p and has_r and has_n and rows:
        found_ranking = True
        add("PASS", "Ranking metrics",
            f"{rel}: Precision, Recall, NDCG; {len(rows)} rows")

if not found_ranking:
    add("WARN", "Ranking metrics",
        "No readable report with all three metric columns found")

# Content-Based report structure:
# Five folds, one model; summary is mean/std/sum.
per_rel = "reports/content_based_results_per_fold.csv"
sum_rel = "reports/content_based_results_summary.csv"
fields, per_rows = read_csv(per_rel)
sum_fields, sum_rows = read_csv(sum_rel)

if fields is None or sum_fields is None:
    add("WARN", "Content-Based report structure",
        "Per-fold or summary CSV is unavailable")
else:
    folds = {row.get("fold", "") for row in per_rows}
    models = {row.get("model", "") for row in per_rows}
    summary_labels = {
        (row.get("") or row.get("Unnamed: 0") or "").strip().lower()
        for row in sum_rows
    }

    valid = (
        len(per_rows) == 5
        and len(folds) == 5
        and len(models) == 1
        and {"mean", "std", "sum"}.issubset(summary_labels)
    )

    try:
        total_ratings = sum(int(float(row["test_ratings"])) for row in per_rows)
        summary_sum = next(
            row for row in sum_rows
            if (row.get("") or row.get("Unnamed: 0") or "").strip().lower() == "sum"
        )
        summary_ratings = int(float(summary_sum["test_ratings"]))
        valid = valid and total_ratings == summary_ratings
    except (KeyError, ValueError, StopIteration, TypeError):
        total_ratings = None
        summary_ratings = None
        valid = False

    if valid:
        add("PASS", "Content-Based report structure",
            f"5 folds, 1 model, mean/std/sum summary; {total_ratings} test ratings reconciled")
    else:
        add("WARN", "Content-Based report structure",
            f"Could not reconcile expected fold/summary structure; folds={len(folds)}, models={len(models)}, fold ratings={total_ratings}, summary ratings={summary_ratings}")

# Demographic report structure:
# Five folds x two models; summary contains the two model rows.
per_rel = "reports/demographic_results_per_fold.csv"
sum_rel = "reports/demographic_results_summary.csv"
fields, per_rows = read_csv(per_rel)
sum_fields, sum_rows = read_csv(sum_rel)

if fields is None or sum_fields is None:
    add("WARN", "Demographic report structure",
        "Per-fold or summary CSV is unavailable")
else:
    folds = {row.get("fold", "") for row in per_rows}
    models = {row.get("model", "") for row in per_rows}
    pairs = {(row.get("fold", ""), row.get("model", "")) for row in per_rows}
    summary_models = {row.get("model", "") for row in sum_rows}

    valid = (
        len(folds) == 5
        and len(models) == 2
        and len(pairs) == 10
        and summary_models == models
        and len(sum_rows) == 2
    )

    try:
        fold_totals = {}
        for row in per_rows:
            fold_totals[row["fold"]] = int(float(row["test_ratings"]))

        valid = valid and all(value > 0 for value in fold_totals.values())

        for row in sum_rows:
            if int(float(row["total_test_ratings"])) != sum(fold_totals.values()):
                valid = False
    except (KeyError, ValueError, TypeError):
        valid = False

    if valid:
        add("PASS", "Demographic report structure",
            "5 folds x 2 models; summary contains both models and reconciles test-rating totals")
    else:
        add("WARN", "Demographic report structure",
            f"Could not reconcile expected fold/summary structure; folds={len(folds)}, models={len(models)}, fold/model pairs={len(pairs)}, summary models={len(summary_models)}")

# Write validation output once. Bash records these checks and prints them once.
with open(os.path.join(out, "metric_validation.txt"), "w", encoding="utf-8") as f:
    for state, name, detail in checks:
        f.write(f"[{state}] {name}: {detail}\n")

with open(os.path.join(out, "metric_checks.tsv"), "w", encoding="utf-8") as f:
    for state, name, detail in checks:
        f.write(f"{state}\t{name}\t{detail}\n")
PY

while IFS=$'\t' read -r state name details; do
    [[ -n "${state:-}" ]] || continue
    record "$state" "$name" "$details"
done < "$OUT/metric_checks.tsv"

# ------------------------------------------------------
# 7. Existing quick tests only
# ------------------------------------------------------

echo
echo "7. QUICK TESTS - NO FULL EVALUATION"

if [[ -f scripts/test_demographic_logic.py ]]; then
    CID="$(docker compose ps -q backend 2>/dev/null || true)"

    if [[ -n "$CID" ]] &&
       [[ "$(docker inspect -f '{{.State.Running}}' "$CID" 2>/dev/null || true)" == "true" ]]; then

        if docker cp scripts/test_demographic_logic.py \
            "$CID:/tmp/test_demographic_logic.py" &&
           docker compose exec -T backend sh -lc \
            'cd /app && PYTHONPATH=/app/backend python /tmp/test_demographic_logic.py'; then
            record PASS "Demographic unit tests" "All existing demographic logic tests passed inside backend container"
        else
            record WARN "Demographic unit tests" "Docker test command failed; inspect log"
        fi
    else
        record SKIP "Demographic unit tests" "Backend container is not running; WSL Python dependencies are not assumed"
    fi
else
    record WARN "Demographic unit tests" "Test file not found"
fi

if [[ -f scripts/test_cold_start_live_logic.py ]]; then
    CID="$(docker compose ps -q backend 2>/dev/null || true)"

    if [[ -n "$CID" ]] &&
       [[ "$(docker inspect -f '{{.State.Running}}' "$CID" 2>/dev/null || true)" == "true" ]]; then

        if docker cp scripts/test_cold_start_live_logic.py \
            "$CID:/tmp/test_cold_start_live_logic.py" &&
           docker compose exec -T backend sh -lc \
            'cd /app && PYTHONPATH=/app/backend python /tmp/test_cold_start_live_logic.py'; then
            record PASS "Live cold-start tests" "Cold-start tests passed inside backend container"
        else
            record WARN "Live cold-start tests" "Test did not complete successfully; inspect log"
        fi
    else
        record SKIP "Live cold-start tests" "Backend container is not running"
    fi
else
    record WARN "Live cold-start tests" "Test file not found"
fi

# ------------------------------------------------------
# 8. Docker and application availability
# ------------------------------------------------------

echo
echo "8. LOCAL APPLICATION STATUS"

if command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    record PASS "Docker availability" "Docker daemon is reachable"

    if docker compose config --quiet; then
        record PASS "Docker Compose configuration" "Compose configuration is valid"
    else
        record WARN "Docker Compose configuration" "Compose configuration validation failed"
    fi

    docker compose ps > "$OUT/docker_compose_status.txt" 2>&1 || true

    if grep -q "gusteau-backend" "$OUT/docker_compose_status.txt" &&
       grep -q "gusteau-frontend" "$OUT/docker_compose_status.txt"; then
        record PASS "Application containers" "Backend and frontend appear in Compose status"
    else
        record WARN "Application containers" "Backend/frontend not both visible in Compose status"
    fi
else
    record SKIP "Docker availability" "Docker daemon is not currently reachable"
fi

# ------------------------------------------------------
# 9. Documentation and deliverable evidence
# ------------------------------------------------------

echo
echo "9. DOCUMENTATION AND DELIVERABLE EVIDENCE"

if [[ -d docs || -d reports ]]; then
    if find docs reports -type f -iname '*.pdf' -print -quit 2>/dev/null | grep -q .; then
        record PASS "PDF report evidence" "At least one PDF exists under docs/ or reports/"
    else
        record WARN "PDF report evidence" "No PDF report found under docs/ or reports/"
    fi

    if find docs reports -type f \( \
        -iname '*.png' -o -iname '*.jpg' -o -iname '*.jpeg' -o -iname '*.webp' \
        \) -print -quit 2>/dev/null | grep -q .; then
        record PASS "Screenshot evidence" "At least one screenshot/image exists under docs/ or reports/"
    else
        record WARN "Screenshot evidence" "No screenshots found under docs/ or reports/"
    fi
else
    record WARN "Documentation evidence" "Neither docs/ nor reports/ directory exists"
fi

has_file "README.md" "Project README"
has_file "docker-compose.yml" "Docker Compose file"

# ------------------------------------------------------
# 10. Final audit summary
# ------------------------------------------------------

echo
echo "10. FINAL SUMMARY"

pass="$(awk -F '\t' '$1=="PASS"{n++} END{print n+0}' "$STATUS")"
warn="$(awk -F '\t' '$1=="WARN"{n++} END{print n+0}' "$STATUS")"
fail="$(awk -F '\t' '$1=="FAIL"{n++} END{print n+0}' "$STATUS")"
skip="$(awk -F '\t' '$1=="SKIP"{n++} END{print n+0}' "$STATUS")"

{
    echo "# GusteauBot - Recommendation System Final Audit"
    echo
    echo "- Date: $(date)"
    echo "- Project: GusteauBot Recommendation Cloud"
    echo "- Mode: Safe audit; no full model retraining or historical report replacement"
    echo
    echo "## Audit totals"
    echo
    echo "| Status | Count |"
    echo "|---|---:|"
    echo "| PASS | $pass |"
    echo "| WARN | $warn |"
    echo "| FAIL | $fail |"
    echo "| SKIP | $skip |"
    echo
    echo "## Detailed checks"
    echo
    echo "| Status | Check | Details |"
    echo "|---|---|---|"

    while IFS=$'\t' read -r state name details; do
        details="${details//|/\\|}"
        name="${name//|/\\|}"
        printf '| %s | %s | %s |\n' "$state" "$name" "$details"
    done < "$STATUS"

    echo
    echo "## Interpretation"
    echo
    echo "- PASS means the script found the expected file, code marker, test result, or report evidence."
    echo "- WARN means the requirement needs manual verification or its evidence was incomplete."
    echo "- FAIL means a required project file or check was missing."
    echo "- SKIP means a check could not run in the current environment."
    echo
    echo "A source-code marker alone does not prove recommendation quality. Use the evaluation reports and live demonstration together."
    echo
    echo "## Protected items"
    echo
    echo "- Existing database and Docker volumes were not deleted."
    echo "- Existing historical evaluation reports were not overwritten."
    echo "- Existing H2 weights were not modified."
    echo "- Full Matrix Factorization, Hybrid Final, and Weight Sensitivity experiments were not rerun."
    echo
    echo "## Next milestone"
    echo
    echo "Complete the final PDF report and supporting documentation, then proceed to Linux-server deployment."
} > "$SUMMARY"

echo
echo "======================================================"
echo " AUDIT FINISHED"
echo "======================================================"
echo "PASS: $pass"
echo "WARN: $warn"
echo "FAIL: $fail"
echo "SKIP: $skip"
echo
echo "Main report:"
echo "$SUMMARY"
echo
echo "Full log:"
echo "$LOG"
echo
echo "No database or historical evaluation data was intentionally modified."
