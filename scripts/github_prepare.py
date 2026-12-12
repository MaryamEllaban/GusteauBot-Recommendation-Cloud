from pathlib import Path

ROOT = Path.cwd()

ROOT_FILES = [
    "README.md",
    ".gitignore",
    ".dockerignore",
    ".env.example",
    "requirements.txt",
    "docker-compose.yml",
    "docker-compose.prod.yml",
]

SOURCE_DIRS = [
    "backend",
    "cloud",
    "database",
    "datasets",
    "frontend",
    "tests",
    "deliverables",
    "docs",
    "scripts",
]

EXCLUDED_PARTS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache",
    "dist", "build", "reports", "experiments",
}

EXCLUDED_NAMES = {
    ".env",
    "implementation_context.txt",
    "GusteauBot_Source_and_Report.zip",
    "Jewel Menu.pdf",
}

EXCLUDED_SUFFIXES = (
    ".bak", ".backup", ".old", ".log", ".out", ".tmp",
    ".swp", ".pyc", ".dump", ".zip",
)

candidates = set()

for name in ROOT_FILES:
    p = ROOT / name
    if p.is_file():
        candidates.add(p)

for dirname in SOURCE_DIRS:
    folder = ROOT / dirname
    if not folder.is_dir():
        continue

    for p in folder.rglob("*"):
        if not p.is_file() or p.is_symlink():
            continue

        relative = p.relative_to(ROOT)
        parts = set(relative.parts)

        if parts & EXCLUDED_PARTS:
            continue
        if p.name in EXCLUDED_NAMES:
            continue
        if p.name.endswith(EXCLUDED_SUFFIXES):
            continue
        if ".bak_" in p.name or ".backup_" in p.name:
            continue
        if p.name.startswith(".env.") and p.name != ".env.example":
            continue

        candidates.add(p)

files = sorted(candidates, key=lambda p: str(p.relative_to(ROOT)))

print("===== GITHUB UPLOAD CANDIDATES =====")
total = 0

for p in files:
    size = p.stat().st_size
    total += size
    print(f"{p.relative_to(ROOT)} ({size:,} bytes)")

print("\n===== SUMMARY =====")
print(f"Files: {len(files)}")
print(f"Total size: {total:,} bytes ({total / 1024 / 1024:.2f} MB)")

required = [
    "README.md",
    ".gitignore",
    ".dockerignore",
    ".env.example",
    "docker-compose.yml",
    "docker-compose.prod.yml",
    "backend/app/models/production_model.pkl",
    "deliverables/GusteauBot_Final_Project_Report.pdf",
    "deliverables/GusteauBot_Final_Project_Report.docx",
]

print("\n===== REQUIRED FILE CHECK =====")
missing = []
for name in required:
    exists = (ROOT / name).is_file() and (ROOT / name) in candidates
    print(f"{'OK' if exists else 'MISSING'}: {name}")
    if not exists:
        missing.append(name)

print("\n===== SECURITY EXCLUSION CHECK =====")
forbidden = [
    ".env",
    "implementation_context.txt",
    "deliverables/GusteauBot_Source_and_Report.zip",
    "docker-compose.prod.yml.bak_before_model_volume",
    "backend/app/models/production_model.pkl.backup_20261212_215444",
]

for name in forbidden:
    included = (ROOT / name) in candidates
    print(f"{'ERROR: INCLUDED' if included else 'EXCLUDED'}: {name}")

if missing:
    raise SystemExit("\nSTOP: Required files are missing from the upload list.")

print("\nPREPARATION ONLY: No Git commit or upload was performed.")
