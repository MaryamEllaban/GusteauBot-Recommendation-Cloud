
from datetime import datetime
from pathlib import Path
import argparse
import os
import subprocess
import sys


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SCRIPTS_DIR = ROOT / "scripts"

BACKEND_DIR = ROOT / "backend"

LOG_DIR = ROOT / "reports" / "experiment_runs"


# ============================================================
# EXPERIMENT PIPELINE
# ============================================================

STAGES = [
    (
        "Analyze ratings from the database",
        "analyze_ratings.py",
    ),
    (
        "Create five-fold cross-validation splits",
        "split_ratings_cv.py",
    ),
    (
        "Create weight-tuning train/validation splits",
        "split_weight_tuning.py",
    ),
    (
        "Evaluate knowledge-based weight sensitivity",
        "evaluate_weight_sensitivity.py",
    ),
    (
        "Select the best knowledge-based weights",
        "select_knowledge_weights.py",
    ),
    (
        "Generate hybrid component scores",
        "test_hybrid_scores.py",
    ),
    (
        "Add collaborative filtering and MF scores",
        "add_hybrid_cf_scores.py",
    ),
    (
        "Evaluate hybrid configurations",
        "evaluate_hybrid_configurations.py",
    ),
    (
        "Select the best H2 hybrid configuration",
        "select_hybrid_config.py",
    ),
    (
        "Evaluate the final knowledge-based model",
        "evaluate_final_knowledge_based.py",
    ),
    (
        "Evaluate the final Hybrid H2 model",
        "evaluate_hybrid_final.py",
    ),
    (
        "Prepare statistical comparison data",
        "prepare_significance_data.py",
    ),
    (
        "Run statistical significance tests",
        "test_hybrid_significance.py",
    ),
]


# ============================================================
# CHILD PROCESS ENVIRONMENT
# ============================================================

def build_child_environment():

    child_env = os.environ.copy()

    existing_pythonpath = child_env.get(
        "PYTHONPATH",
        "",
    )

    paths = [
        str(BACKEND_DIR),
    ]

    if existing_pythonpath:
        paths.append(existing_pythonpath)

    child_env["PYTHONPATH"] = os.pathsep.join(paths)

    return child_env


# ============================================================
# PREFLIGHT CHECKS
# ============================================================

def preflight_check():

    print("=" * 75)
    print("EXPERIMENT PREFLIGHT CHECK")
    print("=" * 75)

    print(f"Project directory: {ROOT}")
    print(f"Python interpreter: {sys.executable}")
    print(f"Python version: {sys.version.split()[0]}")
    print(f"Backend import path: {BACKEND_DIR}")

    if not ROOT.is_dir():
        raise FileNotFoundError(
            f"Project directory does not exist: {ROOT}"
        )

    if not BACKEND_DIR.is_dir():
        raise FileNotFoundError(
            f"Backend directory does not exist: {BACKEND_DIR}"
        )

    missing_scripts = []

    for description, filename in STAGES:

        script_path = SCRIPTS_DIR / filename

        if not script_path.is_file():
            missing_scripts.append(filename)
            print(f"[MISSING] {filename}")
        else:
            print(f"[OK] {filename}")

    if missing_scripts:
        raise FileNotFoundError(
            "Missing required scripts: "
            + ", ".join(missing_scripts)
        )

    print("\nTesting backend application imports...")

    import_test = subprocess.run(
        [
            sys.executable,
            "-c",
            "from app.database import get_db_connection; "
            "print('APP DATABASE IMPORT PASSED')",
        ],
        cwd=ROOT,
        env=build_child_environment(),
        capture_output=True,
        text=True,
        check=False,
    )

    if import_test.returncode != 0:

        raise RuntimeError(
            "Backend import test failed:\n"
            + import_test.stderr
        )

    print(import_test.stdout.strip())

    print("\nAll required pipeline scripts are present.")

    if sys.prefix == sys.base_prefix:

        print(
            "WARNING: A virtual environment does not appear "
            "to be active."
        )

    else:

        print("Virtual environment: ACTIVE")

    print("=" * 75)


# ============================================================
# DRY RUN
# ============================================================

def run_dry_run():

    print("\n")
    print("=" * 75)
    print("DRY RUN - NO EXPERIMENT WILL BE EXECUTED")
    print("=" * 75)

    preflight_check()

    print("\nPlanned execution order:\n")

    for index, (description, filename) in enumerate(
        STAGES,
        start=1,
    ):

        script_path = SCRIPTS_DIR / filename

        command = [
            sys.executable,
            "-u",
            str(script_path),
        ]

        print(f"{index}. {description}")
        print(f"   Script: {filename}")
        print(f"   Command: {' '.join(command)}")
        print("   Backend import path: ENABLED")
        print()

    print("=" * 75)
    print("DRY RUN COMPLETED SUCCESSFULLY")
    print("No experiment scripts were executed.")
    print("No database or experiment files were changed.")
    print("=" * 75)


# ============================================================
# ACTUAL EXPERIMENT EXECUTION
# ============================================================

def run_experiment():

    print("\n")
    print("=" * 75)
    print("STARTING FULL EXPERIMENT")
    print("=" * 75)

    preflight_check()

    LOG_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )

    log_file_path = (
        LOG_DIR
        / f"full_experiment_{timestamp}.log"
    )

    print(f"\nExperiment log: {log_file_path}")

    start_time = datetime.now()

    child_env = build_child_environment()

    with log_file_path.open(
        "w",
        encoding="utf-8",
    ) as log_file:

        log_file.write(
            "GUSTEAUBOT FULL EXPERIMENT\n"
        )

        log_file.write(
            f"Started: {start_time.isoformat()}\n"
        )

        log_file.write(
            f"Python: {sys.executable}\n"
        )

        log_file.write(
            f"Backend import path: {BACKEND_DIR}\n\n"
        )

        for index, (description, filename) in enumerate(
            STAGES,
            start=1,
        ):

            script_path = SCRIPTS_DIR / filename

            command = [
                sys.executable,
                "-u",
                str(script_path),
            ]

            stage_start = datetime.now()

            print("\n" + "=" * 75)
            print(f"STAGE {index}/{len(STAGES)}")
            print(description)
            print(f"Script: {filename}")
            print("=" * 75)

            log_file.write(
                f"\n{'=' * 75}\n"
            )

            log_file.write(
                f"STAGE {index}/{len(STAGES)}\n"
            )

            log_file.write(
                f"{description}\n"
            )

            log_file.write(
                f"Command: {' '.join(command)}\n"
            )

            log_file.flush()

            try:

                result = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=child_env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    text=True,
                    check=False,
                )

            except Exception as error:

                log_file.write(
                    f"\nEXECUTION ERROR: {error}\n"
                )

                log_file.flush()

                print("\nEXECUTION ERROR")
                print(error)
                print(f"Check log: {log_file_path}")

                return 1

            stage_end = datetime.now()

            stage_duration = (
                stage_end - stage_start
            )

            if result.returncode != 0:

                log_file.write(
                    "\nSTAGE FAILED\n"
                )

                log_file.write(
                    f"Exit code: {result.returncode}\n"
                )

                log_file.flush()

                print("\n")
                print("=" * 75)
                print("EXPERIMENT STOPPED")
                print("=" * 75)

                print(f"Failed stage: {filename}")
                print(f"Exit code: {result.returncode}")
                print(f"Log file: {log_file_path}")

                print(
                    "\nNo later stages were executed."
                )

                return result.returncode

            log_file.write(
                f"\nSTAGE COMPLETED: {stage_duration}\n"
            )

            log_file.flush()

            print(
                f"\nSTAGE {index} COMPLETED"
            )

            print(
                f"Duration: {stage_duration}"
            )

    end_time = datetime.now()

    total_duration = end_time - start_time

    print("\n")
    print("=" * 75)
    print("FULL EXPERIMENT COMPLETED SUCCESSFULLY")
    print("=" * 75)

    print(f"Completed stages: {len(STAGES)}")
    print(f"Total duration: {total_duration}")
    print(f"Log file: {log_file_path}")

    print("=" * 75)

    return 0


# ============================================================
# MAIN
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description=(
            "Run the GusteauBot 1000-user experiment "
            "in a controlled sequence."
        )
    )

    mode = parser.add_mutually_exclusive_group(
        required=True
    )

    mode.add_argument(
        "--dry-run",
        action="store_true",
        help="Check and display the pipeline without executing it.",
    )

    mode.add_argument(
        "--run",
        action="store_true",
        help="Execute all experiment stages in order.",
    )

    args = parser.parse_args()

    try:

        if args.dry_run:
            run_dry_run()
            return 0

        if args.run:
            return run_experiment()

    except Exception as error:

        print("\nPREFLIGHT ERROR")
        print(error)

        return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
