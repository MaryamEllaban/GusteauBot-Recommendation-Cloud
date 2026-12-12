#!/usr/bin/env bash
set -u

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

OUT="reports/full_completion_audit.txt"
mkdir -p reports

{
    echo "======================================================"
    echo "GUSTEAUBOT FULL PROJECT COMPLETION AUDIT"
    echo "======================================================"
    date
    echo "ROOT: $ROOT"

    echo
    echo "========== 1. PROJECT STRUCTURE =========="
    find backend frontend deploy scripts -maxdepth 4 -type f \
      \( -name '*.py' -o -name '*.jsx' -o -name '*.js' \
      -o -name '*.tsx' -o -name '*.ts' -o -name '*.yml' \
      -o -name '*.yaml' -o -name 'Dockerfile' \) \
      2>/dev/null | sort

    echo
    echo "========== 2. RECOMMENDATION IMPLEMENTATIONS =========="
    grep -RniE \
      'demographic|knowledge.?based|content.?based|collaborative|matrix.factor|funk.?svd|item.?based|user.?based|cold.?start|hybrid' \
      backend/app backend 2>/dev/null \
      --include='*.py' | head -n 350

    echo
    echo "========== 3. API ROUTES =========="
    grep -RniE \
      '@router\.(get|post|put|delete|patch)|@app\.(get|post|put|delete|patch)' \
      backend --include='*.py' 2>/dev/null

    echo
    echo "========== 4. FRONTEND ALGORITHM INTEGRATION =========="
    grep -RniE \
      'selectedAlgorithm|recommendations|content|demographic|hybrid|rating|algorithm|model=' \
      frontend/src --include='*.jsx' --include='*.js' \
      --include='*.tsx' --include='*.ts' 2>/dev/null | head -n 250

    echo
    echo "========== 5. DOCKER AND CLOUD FILES =========="
    for f in \
      docker-compose.yml docker-compose.yaml \
      docker-compose.dev.yml Dockerfile \
      backend/Dockerfile frontend/Dockerfile \
      .dockerignore backend/.dockerignore frontend/.dockerignore \
      config.yaml Makefile README.md
    do
      if [ -f "$f" ]; then
        echo
        echo "----- $f -----"
        sed -n '1,240p' "$f"
      fi
    done

    echo
    echo "========== 6. DEPLOYMENT DIRECTORY =========="
    if [ -d deploy ]; then
      find deploy -maxdepth 4 -type f -print
    else
      echo "deploy directory does not exist"
    fi

    echo
    echo "========== 7. TEST INVENTORY =========="
    find . -type f \
      \( -name 'test_*.py' -o -name '*_test.py' \
      -o -name '*.test.js' -o -name '*.spec.js' \
      -o -name '*.test.jsx' -o -name '*.spec.jsx' \) \
      ! -path './.venv/*' ! -path './node_modules/*' \
      ! -path './backups/*' | sort

    echo
    echo "========== 8. EXISTING AUDIT SCRIPTS =========="
    for f in scripts/one_hour_audit.sh \
             scripts/inspect_remaining_approaches.sh
    do
      if [ -f "$f" ]; then
        echo
        echo "----- $f -----"
        sed -n '1,260p' "$f"
      fi
    done

    echo
    echo "========== 9. PYTHON DEPENDENCIES =========="
    if [ -f requirements.txt ]; then
      cat requirements.txt
    fi
    if [ -f backend/requirements.txt ]; then
      cat backend/requirements.txt
    fi

    echo
    echo "========== 10. FRONTEND DEPENDENCIES =========="
    if [ -f frontend/package.json ]; then
      cat frontend/package.json
    fi

    echo
    echo "========== 11. CURRENT DOCKER STATUS =========="
    docker compose ps 2>&1 || true

    echo
    echo "========== 12. CURRENT SERVICE HEALTH =========="
    curl -sS --max-time 5 http://localhost:8081/health 2>&1 || true
    echo
    curl -sS --max-time 5 http://localhost:8000/health 2>&1 || true

    echo
    echo "========== 13. WSL / UBUNTU ENVIRONMENT =========="
    cat /etc/os-release 2>/dev/null || true
    uname -a
    docker version --format '{{.Server.Version}}' 2>&1 || true
    docker compose version 2>&1 || true

    echo
    echo "========== 14. PROJECT CONFIGURATION KEYS =========="
    .venv/bin/python - <<'PY'
import json
from pathlib import Path

p = Path("reports/experiment_config.json")
if p.exists():
    c = json.loads(p.read_text(encoding="utf-8"))
    for key, value in c.items():
        if any(x in key.lower() for x in (
            "model", "algorithm", "weight", "evaluation",
            "dataset", "user", "rating", "cold"
        )):
            print(f"{key}: {value}")
else:
    print("experiment_config.json not found")
PY

    echo
    echo "========== END OF AUDIT =========="
} 2>&1 | tee "$OUT"

echo
echo "Audit saved to: $OUT"
echo "No source files, database records, or Docker volumes were modified."
