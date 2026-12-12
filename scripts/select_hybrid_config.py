
from pathlib import Path
import json
import math
import re
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "reports"
    / "hybrid"
    / "hybrid_validation_summary.csv"
)

CONFIG_FILE = ROOT / "reports" / "experiment_config.json"

EXPECTED_USER_FOLD_EVALUATIONS = 5000

REQUIRED_COLUMNS = [
    "model",
    "user_fold_evaluations",
    "mean_precision_at_3",
    "mean_recall_at_3",
    "mean_ndcg_at_3",
]

H2_MODEL_PATTERN = re.compile(
    r"^H2_ItemCF_MF_KB_KB_(\d+(?:\.\d+)?)$"
)


# ============================================================
# VALIDATION
# ============================================================

def validate_results(df):

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df.empty:
        raise ValueError(
            "Hybrid validation summary is empty."
        )

    numeric_columns = [
        "user_fold_evaluations",
        "mean_precision_at_3",
        "mean_recall_at_3",
        "mean_ndcg_at_3",
    ]

    for column in numeric_columns:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if df[column].isna().any():
            raise ValueError(
                f"Column '{column}' contains missing or invalid values."
            )

        if not df[column].map(math.isfinite).all():
            raise ValueError(
                f"Column '{column}' contains non-finite values."
            )

    if not (
        df["user_fold_evaluations"]
        == EXPECTED_USER_FOLD_EVALUATIONS
    ).all():

        observed = sorted(
            df["user_fold_evaluations"].unique().tolist()
        )

        raise ValueError(
            "These results do not represent the new 1000-user "
            "experiment.\n"
            f"Expected evaluations per configuration: "
            f"{EXPECTED_USER_FOLD_EVALUATIONS}\n"
            f"Observed values: {observed}\n"
            "Run the new hybrid validation experiment first."
        )

    metric_columns = [
        "mean_precision_at_3",
        "mean_recall_at_3",
        "mean_ndcg_at_3",
    ]

    for column in metric_columns:

        if not df[column].between(0, 1).all():
            raise ValueError(
                f"Metric '{column}' contains values outside [0, 1]."
            )

    h2 = df[
        df["model"]
        .astype(str)
        .str.startswith("H2_ItemCF_MF_KB_")
    ].copy()

    if len(h2) != 3:
        raise ValueError(
            "Expected exactly 3 H2 configurations, "
            f"but found {len(h2)}."
        )

    extracted_weights = []

    for model in h2["model"]:

        match = H2_MODEL_PATTERN.fullmatch(
            str(model)
        )

        if match is None:
            raise ValueError(
                f"Unexpected H2 model name: {model}"
            )

        kb_weight = float(match.group(1))

        if not math.isfinite(kb_weight):
            raise ValueError(
                f"Invalid KB weight in model name: {model}"
            )

        if not 0 <= kb_weight <= 1:
            raise ValueError(
                f"KB weight outside [0, 1]: {model}"
            )

        extracted_weights.append(kb_weight)

    h2["kb_weight"] = extracted_weights

    if h2["kb_weight"].duplicated().any():
        raise ValueError(
            "Duplicate H2 KB weight configurations found."
        )

    return h2


# ============================================================
# HYBRID WEIGHT SELECTION
# ============================================================

def select_best_hybrid(h2):

    ranked = h2.sort_values(
        by=[
            "mean_ndcg_at_3",
            "mean_recall_at_3",
            "mean_precision_at_3",
        ],
        ascending=[False, False, False],
        kind="mergesort",
    )

    return ranked.iloc[0]


# ============================================================
# CONFIGURATION UPDATE
# ============================================================

def update_experiment_config(selected):

    CONFIG_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if CONFIG_FILE.exists():

        with CONFIG_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:

            config = json.load(file)

        if not isinstance(config, dict):
            raise ValueError(
                "Existing experiment configuration "
                "must be a JSON object."
            )

    else:
        config = {}

    kb_weight = float(
        selected["kb_weight"]
    )

    remaining_weight = 1.0 - kb_weight

    item_cf_weight = remaining_weight / 2.0
    mf_weight = remaining_weight / 2.0

    total_weight = (
        item_cf_weight
        + mf_weight
        + kb_weight
    )

    if not math.isclose(
        total_weight,
        1.0,
        rel_tol=0,
        abs_tol=1e-9,
    ):
        raise ValueError(
            f"Hybrid weights do not sum to 1.0: {total_weight}"
        )

    # IMPORTANT:
    # evaluate_hybrid_final.py expects "model_name",
    # not "model".

    config["hybrid_weights"] = {
        "model_name": str(
            selected["model"]
        ),
        "item_cf_weight": item_cf_weight,
        "mf_weight": mf_weight,
        "kb_weight": kb_weight,
    }

    config["hybrid_weight_selection"] = {
        "source": str(
            INPUT_FILE.relative_to(ROOT)
        ),
        "selected_model": str(
            selected["model"]
        ),
        "user_fold_evaluations": int(
            selected["user_fold_evaluations"]
        ),
        "mean_ndcg_at_3": float(
            selected["mean_ndcg_at_3"]
        ),
        "mean_recall_at_3": float(
            selected["mean_recall_at_3"]
        ),
        "mean_precision_at_3": float(
            selected["mean_precision_at_3"]
        ),
        "selection_priority": [
            "mean_ndcg_at_3",
            "mean_recall_at_3",
            "mean_precision_at_3",
        ],
    }

    temporary_file = CONFIG_FILE.with_suffix(
        ".tmp"
    )

    with temporary_file.open(
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            config,
            file,
            indent=4,
            ensure_ascii=False,
        )

        file.write("\n")

    temporary_file.replace(CONFIG_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("HYBRID H2 WEIGHT SELECTION")
    print("=" * 65)

    if not INPUT_FILE.exists():
        raise FileNotFoundError(
            f"Required results file not found: {INPUT_FILE}"
        )

    print(
        f"\nReading: {INPUT_FILE.relative_to(ROOT)}"
    )

    df = pd.read_csv(INPUT_FILE)

    print(
        f"Total configurations found: {len(df)}"
    )

    h2 = validate_results(df)

    print(
        f"Valid H2 configurations: {len(h2)}"
    )

    selected = select_best_hybrid(h2)

    kb_weight = float(
        selected["kb_weight"]
    )

    item_cf_weight = (
        1.0 - kb_weight
    ) / 2.0

    mf_weight = (
        1.0 - kb_weight
    ) / 2.0

    print("\nSelected configuration:")

    print(
        f"Model: {selected['model']}"
    )

    print(
        f"Item-CF weight: {item_cf_weight:.2f}"
    )

    print(
        f"MF weight: {mf_weight:.2f}"
    )

    print(
        f"KB weight: {kb_weight:.2f}"
    )

    print(
        f"NDCG@3: {selected['mean_ndcg_at_3']:.6f}"
    )

    print(
        f"Recall@3: {selected['mean_recall_at_3']:.6f}"
    )

    print(
        f"Precision@3: "
        f"{selected['mean_precision_at_3']:.6f}"
    )

    update_experiment_config(selected)

    print(
        "\nConfiguration updated successfully:"
    )

    print(
        CONFIG_FILE.relative_to(ROOT)
    )

    print("\n" + "=" * 65)
    print("HYBRID WEIGHT SELECTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
