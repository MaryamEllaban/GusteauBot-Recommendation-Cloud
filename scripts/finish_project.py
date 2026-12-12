from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
SCRIPTS = ROOT / "scripts"
DELIVERABLES = ROOT / "deliverables"
BACKUPS = ROOT / "backups"

EXPECTED_H2 = {
    "model_name": "H2_ItemCF_MF_KB_KB_0.60",
    "item_cf_weight": 0.2,
    "mf_weight": 0.2,
    "kb_weight": 0.6,
}

EXPECTED_KB = {
    "category_weight": 0.6,
    "budget_weight": 0.4,
}

REQUIRED_FILES = [
    "reports/experiment_config.json",
    "reports/weight_tuning/weight_sensitivity_summary.csv",
    "reports/hybrid/hybrid_validation_summary.csv",
    "reports/hybrid_final/hybrid_final_summary.csv",
    "reports/final_evaluation/final_model_comparison.csv",
    "reports/final_evaluation/hybrid_significance_results.csv",
    "reports/rating_prediction_models_comparison.csv",
    "reports/content_based_results_summary.csv",
    "reports/demographic/demographic_significance_summary.txt",
    "reports/figures/rating_distribution.png",
    "reports/figures/item_popularity_distribution.png",
    "reports/figures/user_activity_distribution.png",
    "reports/figures/user_item_matrix_heatmap.png",
    "scripts/select_knowledge_weights.py",
    "scripts/create_final_report.py",
]

EXCLUDED_DIRS = {
    ".git", ".venv", "venv", "node_modules", "__pycache__",
    ".pytest_cache", ".mypy_cache", ".ruff_cache",
    ".idea", ".vscode", "backups",
}

EXCLUDED_SUFFIXES = {
    ".pyc", ".pyo", ".log", ".sqlite", ".sqlite3",
    ".db", ".pem", ".p12", ".pfx", ".key",
}

def load_config():
    path = REPORTS / "experiment_config.json"
    return json.loads(path.read_text(encoding="utf-8"))

def check_h2(config):
    actual = config.get("hybrid_weights", {})
    if actual != EXPECTED_H2:
        raise RuntimeError(
            "H2 configuration differs from the approved settings.\n"
            f"Expected: {EXPECTED_H2}\nActual: {actual}"
        )

def preflight():
    print("=" * 70)
    print("GUSTEAUBOT PROJECT FINISHER - PREFLIGHT")
    print("=" * 70)
    print("Project:", ROOT)
    print("Python:", sys.executable)

    missing = []
    for name in REQUIRED_FILES:
        path = ROOT / name
        if path.is_file() and path.stat().st_size > 0:
            print("[OK]", name)
        else:
            print("[MISSING/EMPTY]", name)
            missing.append(name)

    if missing:
        raise RuntimeError(
            "Required project artifacts are missing:\n"
            + "\n".join(missing)
        )

    config = load_config()
    check_h2(config)

    print("\n[OK] H2 model and weights match approved configuration.")

    kb = config.get("knowledge_weights", {})
    print("[INFO] Existing KB weights:", kb)

    print("\n[INFO] Existing experiment outputs will be reused.")
    print("[INFO] Full experiment pipeline will NOT be rerun.")
    print("[INFO] Database and Docker volumes will NOT be touched.")

    return config

def build_environment():
    env = os.environ.copy()
    backend = str(ROOT / "backend")
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        backend + os.pathsep + existing if existing else backend
    )
    return env

def run_script(filename):
    path = SCRIPTS / filename
    print("\n" + "=" * 70)
    print("RUNNING:", filename)
    print("=" * 70)

    result = subprocess.run(
        [sys.executable, "-u", str(path)],
        cwd=ROOT,
        env=build_environment(),
        check=False,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{filename} failed with exit code {result.returncode}"
        )

def make_backup():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder = BACKUPS / f"finish_project_{stamp}"
    folder.mkdir(parents=True, exist_ok=False)

    source = REPORTS / "experiment_config.json"
    shutil.copy2(source, folder / "experiment_config.json")

    print("[BACKUP]", folder)
    return folder

def select_weights_and_verify(backup):
    before = load_config()
    check_h2(before)

    run_script("select_knowledge_weights.py")

    after = load_config()

    if after.get("hybrid_weights") != before.get("hybrid_weights"):
        shutil.copy2(
            backup / "experiment_config.json",
            REPORTS / "experiment_config.json",
        )
        raise RuntimeError(
            "H2 settings changed unexpectedly. "
            "The original configuration has been restored."
        )

    if after.get("hybrid_weight_selection") != before.get(
        "hybrid_weight_selection"
    ):
        shutil.copy2(
            backup / "experiment_config.json",
            REPORTS / "experiment_config.json",
        )
        raise RuntimeError(
            "Hybrid selection metadata changed unexpectedly. "
            "The original configuration has been restored."
        )

    kb = after.get("knowledge_weights", {})
    if kb != EXPECTED_KB:
        shutil.copy2(
            backup / "experiment_config.json",
            REPORTS / "experiment_config.json",
        )
        raise RuntimeError(
            "The selected KB weights differ from the validated "
            f"configuration {EXPECTED_KB}. Original config restored. "
            f"Observed: {kb}"
        )

    print("\n[OK] Knowledge-Based weights verified:", kb)
    print("[OK] H2 settings preserved exactly.")

def safe_package():
    DELIVERABLES.mkdir(parents=True, exist_ok=True)
    archive = DELIVERABLES / "GusteauBot_Source_and_Report.zip"

    if archive.exists():
        archive.unlink()

    count = 0
    total = 0

    with zipfile.ZipFile(
        archive, "w", zipfile.ZIP_DEFLATED, compresslevel=6
    ) as zf:
        for current, dirs, filenames in os.walk(ROOT):
            current_path = Path(current)

            dirs[:] = [
                d for d in dirs
                if d not in EXCLUDED_DIRS
            ]

            for filename in filenames:
                path = current_path / filename
                rel = path.relative_to(ROOT)

                if path == archive:
                    continue

                if any(part in EXCLUDED_DIRS for part in rel.parts):
                    continue

                lower_name = filename.lower()

                if lower_name.startswith(".env"):
                    continue

                if any(word in lower_name for word in (
                    "secret", "credential", "private_key"
                )):
                    continue

                if path.suffix.lower() in EXCLUDED_SUFFIXES:
                    continue

                if filename in {
                    "private.key", "public.key", "signature.bin"
                }:
                    continue

                if not path.is_file():
                    continue

                zf.write(path, rel.as_posix())
                count += 1
                total += path.stat().st_size

    print("\n[PACKAGE] Created:", archive)
    print("[PACKAGE] Files:", count)
    print("[PACKAGE] Uncompressed MB:", round(total / 1048576, 2))
    print("[PACKAGE] ZIP MB:", round(archive.stat().st_size / 1048576, 2))

def create_status_file():
    DELIVERABLES.mkdir(parents=True, exist_ok=True)
    path = DELIVERABLES / "PROJECT_COMPLETION_STATUS.txt"

    content = """GUSTEAUBOT PROJECT - COMPLETION STATUS
=======================================

IMPLEMENTED PROJECT STACK
- React + Vite frontend
- FastAPI backend
- PostgreSQL database
- Docker Compose local deployment

LIVE RECOMMENDATION MODEL
- H2: Item-Based Collaborative Filtering
- FunkSVD Matrix Factorization
- Knowledge-Based scoring
- Weights: Item-CF 0.20, MF 0.20, KB 0.60
- Knowledge-Based subweights: Category 0.60, Budget 0.40

OTHER APPROACHES
- Content-Based: live endpoint implemented; end-to-end UI verification
  and independent validation should be confirmed.
- Demographic: offline statistical experiment.
- Popularity and other baselines: offline comparisons.

EXPERIMENTS
- Existing experiment artifacts are reused.
- The full 13-stage experiment pipeline was not rerun.
- Rating-prediction results and the 1000-user ranking experiment
  are separate evaluation contexts and must not be merged.

KNOWN LIMITATIONS
- Dietary filtering is not guaranteed because verified ingredient
  and allergen metadata is not available.
- Demographic analysis did not establish corrected significant
  item-level effects.
- Content-Based live performance needs separate validation.

MANUAL SUBMISSION ITEMS
- Add university and faculty information.
- Add all eight team members' names.
- Add supervisor and teaching assistant names.
- Review the final PDF and editable DOCX.
- Test login, rating submission, H2 recommendations and Content-Based
  recommendations in the browser.
- Verify cold-start behavior in the running application.
- Deploy to the required Ubuntu 24 server or cloud environment,
  if required by the course.
- Record server IP, access instructions and deployment evidence.
- Verify clean-machine installation and restoration.

ENVIRONMENT NOTE
The current development environment is WSL2 Ubuntu 22.04.5.
This is not evidence of deployment on Ubuntu 24 or a public cloud server.

This status file intentionally distinguishes implemented features,
offline experiments, and remaining verification tasks.
"""

    path.write_text(content, encoding="utf-8")
    print("[STATUS]", path)

def create_reports():
    print("\n[REPORT] Generating PDF and DOCX...")
    run_script("create_final_report.py")

    expected = [
        DELIVERABLES / "GusteauBot_Final_Project_Report.pdf",
        DELIVERABLES / "GusteauBot_Final_Project_Report.docx",
    ]

    for path in expected:
        if not path.is_file() or path.stat().st_size == 0:
            raise RuntimeError(f"Report output missing or empty: {path}")
        print("[OK]", path.name, path.stat().st_size, "bytes")

def run_all():
    config = preflight()
    backup = make_backup()

    try:
        select_weights_and_verify(backup)
        create_reports()
        create_status_file()
        safe_package()

    except Exception:
        print("\n[ERROR] Finish process stopped.")
        print("[INFO] Configuration backup:", backup)
        raise

    print("\n" + "=" * 70)
    print("PROJECT PREPARATION COMPLETED")
    print("=" * 70)
    print("Deliverables folder:", DELIVERABLES)
    print("Review the PDF, DOCX, ZIP and PROJECT_COMPLETION_STATUS.txt.")
    print("Manual submission and deployment items remain clearly listed.")

def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--run", action="store_true")
    args = parser.parse_args()

    if args.dry_run:
        preflight()
        print("\nDRY RUN PASSED. No project files were changed.")
        return

    run_all()

if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\nFINISHER FAILED:", exc)
        raise SystemExit(1)
