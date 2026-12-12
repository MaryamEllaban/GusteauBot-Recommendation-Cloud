#!/usr/bin/env bash
set -u

ROOT="$(pwd)"
OUT="reports/one_hour_audit.txt"
mkdir -p reports

{
echo "=================================================="
echo "GUSTEAUBOT - ONE HOUR COMPLETION AUDIT"
echo "Date: $(date)"
echo "Project: $ROOT"
echo "=================================================="

echo
echo "========== 1. DOCKER STATUS =========="
docker compose ps 2>&1 || true

echo
echo "========== 2. APP HEALTH =========="
curl -sS --max-time 5 http://localhost:8081/health 2>&1 || true
echo
echo "========== 3. API ROUTES =========="
curl -sS --max-time 8 http://localhost:8081/openapi.json \
  | python3 -c '
import json,sys
try:
    d=json.load(sys.stdin)
    for path, methods in sorted(d.get("paths",{}).items()):
        print(path, " ".join(sorted(methods.keys())))
except Exception as e:
    print("OpenAPI unavailable:",e)
' 2>&1 || true

echo
echo "========== 4. COLD START IMPLEMENTATION SEARCH =========="
grep -RniE \
  "cold.?start|new.?user|new.?item|unrated|no.?rating|global.?mean|fallback|popularity" \
  backend/app backend/tests tests scripts \
  --include='*.py' 2>/dev/null | head -100 || true

echo
echo "========== 5. RECOMMENDATION IMPLEMENTATION =========="
grep -nE \
  "H2_ItemCF_MF_KB|item.?cf|FunkSVD|knowledge|content|demographic|weight|percentile|recommend" \
  backend/app/services/recommendation_service.py 2>/dev/null \
  | head -100 || true

echo
echo "========== 6. EXISTING TESTS =========="
find . -maxdepth 4 -type f \
  \( -iname '*test*.py' -o -iname '*cold*start*' -o -iname '*smoke*' \) \
  ! -path './.venv/*' ! -path './node_modules/*' \
  | sort | head -100

echo
echo "========== 7. DEPLOYMENT FILES =========="
find . -maxdepth 3 -type f \
  \( -iname 'Dockerfile*' -o -iname '*compose*.yml' \
     -o -iname '*compose*.yaml' -o -iname '*nginx*' \
     -o -iname '*deploy*' -o -iname '*ubuntu*' \) \
  ! -path './.venv/*' ! -path './node_modules/*' \
  | sort

echo
echo "========== 8. DELIVERABLES =========="
find deliverables -maxdepth 2 -type f -printf '%p | %k KB\n' \
  2>/dev/null | sort || true

echo
echo "========== 9. EXISTING REPORTS =========="
find reports -maxdepth 2 -type f \
  \( -iname '*.csv' -o -iname '*.pdf' -o -iname '*.png' \
     -o -iname '*.json' \) \
  -printf '%p | %k KB\n' 2>/dev/null | sort | tail -100

echo
echo "========== 10. ZIP SECURITY CHECK =========="
.venv/bin/python - <<'PY'
from pathlib import PurePosixPath
from zipfile import ZipFile
from pathlib import Path

zpath = Path("deliverables/GusteauBot_Source_and_Report.zip")
if not zpath.exists():
    print("Source ZIP: NOT FOUND")
else:
    issues = []
    with ZipFile(zpath) as z:
        names = z.namelist()
        for name in names:
            p = PurePosixPath(name)
            parts = set(p.parts)
            if any(x == ".env" or (x.startswith(".env.") and x != ".env.example")
                   for x in parts):
                issues.append("Environment file: " + name)
            if any(x in parts for x in
                   [".git", ".venv", "node_modules", "__pycache__", "backups"]):
                issues.append("Excluded content: " + name)
            if p.name.lower() in {
                "private.key", "id_rsa", "id_ed25519",
                "credentials.json", "secrets.json"
            }:
                issues.append("Possible secret: " + name)

        print("ZIP files:", len(names))
        print("ZIP size:", f"{zpath.stat().st_size / 1024 / 1024:.2f} MB")
        print("Security findings:", len(issues))
        for item in issues[:40]:
            print("WARNING:", item)
        if not issues:
            print("PASS: no obvious excluded files or secrets detected.")
PY

echo
echo "========== 11. GIT SCOPE =========="
git rev-parse --show-toplevel 2>&1 || true
git -C "$ROOT" rev-parse --show-toplevel 2>&1 || true
git status --short 2>&1 | head -60 || true

echo
echo "========== 12. DOCKER IMAGE INVENTORY =========="
docker compose images 2>&1 || true
docker image ls --format 'table {{.Repository}}\t{{.Tag}}\t{{.Size}}' \
  2>&1 | head -30 || true

echo
echo "========== 13. REQUIREMENTS AND README =========="
for f in README.md requirements.txt backend/requirements.txt \
         frontend/package.json .gitignore .dockerignore; do
    if [ -f "$f" ]; then
        echo "--- $f ---"
        case "$f" in
          frontend/package.json) sed -n '1,100p' "$f" ;;
          *) sed -n '1,100p' "$f" ;;
        esac
    else
        echo "MISSING: $f"
    fi
done

echo
echo "========== AUDIT COMPLETE =========="
} 2>&1 | tee "$OUT"

echo
echo "Saved audit to: $OUT"
