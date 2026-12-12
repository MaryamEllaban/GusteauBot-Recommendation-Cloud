from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import os

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "deliverables"
OUT.mkdir(exist_ok=True)
ARCHIVE = OUT / "GusteauBot_Source_and_Report.zip"

EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache", "dist",
    "build", ".idea", ".vscode"
}
EXCLUDED_NAMES = {
    ".env", ".env.local", ".env.production",
    "private.key", "public.key", "signature.bin"
}
EXCLUDED_SUFFIXES = {".pyc", ".pyo", ".log"}
EXCLUDED_TOP_LEVEL = {"backups"}

def should_include(path: Path) -> bool:
    rel = path.relative_to(ROOT)
    if any(part in EXCLUDED_DIRS for part in rel.parts):
        return False
    if rel.parts and rel.parts[0] in EXCLUDED_TOP_LEVEL:
        return False
    if path.name in EXCLUDED_NAMES:
        return False
    if path.suffix.lower() in EXCLUDED_SUFFIXES:
        return False
    if path == ARCHIVE:
        return False
    return path.is_file()

count = 0
total = 0

with ZipFile(ARCHIVE, "w", ZIP_DEFLATED, compresslevel=6) as zf:
    for current, dirs, files in os.walk(ROOT):
        current_path = Path(current)
        dirs[:] = [
            d for d in dirs
            if d not in EXCLUDED_DIRS
            and not (current_path == ROOT and d in EXCLUDED_TOP_LEVEL)
        ]
        for filename in files:
            path = current_path / filename
            if should_include(path):
                arcname = path.relative_to(ROOT.parent)
                zf.write(path, arcname)
                count += 1
                total += path.stat().st_size

print("Release archive created:")
print(ARCHIVE)
print(f"Files included: {count}")
print(f"Uncompressed source size: {total / (1024*1024):.2f} MB")
print(f"ZIP size: {ARCHIVE.stat().st_size / (1024*1024):.2f} MB")
print("Excluded: .env files, virtual environments, node_modules, backups, Git metadata and caches.")
