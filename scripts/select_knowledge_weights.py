
from pathlib import Path
import json
import math
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

INPUT_FILE = (
    ROOT
    / "reports"
    / "weight_tuning"
    / "weight_sensitivity_summary.csv"
)

CONFIG_FILE = ROOT / "reports" / "experiment_config.json"

EXPECTED_USER_FOLD_EVALUATIONS = 5000

REQUIRED_COLUMNS = [
    "model",
    "category_weight",
    "budget_weight",
    "total_user_fold_evaluations",
    "mean_expected_precision_at_3",
    "mean_expected_recall_at_3",
    "mean_expected_ndcg_at_3",
]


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
            "The weight sensitivity file is empty."
        )

    if df["model"].isna().any():
        raise ValueError(
            "Model column contains missing values."
        )

    df = df.copy()

    df["model"] = df["model"].astype(str).str.strip()

    # --------------------------------------------------------
    # Keep only Knowledge-Based configurations.
    # Popularity is a comparison baseline, not a weight setup.
    # --------------------------------------------------------

    knowledge_mask = df["model"].str.startswith(
        "Knowledge-Based "
    )

    popularity_mask = df["model"].eq("Popularity")

    unknown_mask = ~(knowledge_mask | popularity_mask)

    if unknown_mask.any():
        unknown_models = (
            df.loc[unknown_mask, "model"]
            .unique()
            .tolist()
        )

        raise ValueError(
            "Unexpected model names found in weight sensitivity "
            f"results: {unknown_models}"
        )

    ignored_popularity_rows = int(popularity_mask.sum())

    knowledge_df = df.loc[knowledge_mask].copy()

    if knowledge_df.empty:
        raise ValueError(
            "No Knowledge-Based configurations were found."
        )

    print(
        f"Knowledge-Based configurations: "
        f"{len(knowledge_df)}"
    )

    print(
        f"Popularity comparison rows excluded from "
        f"weight selection: {ignored_popularity_rows}"
    )

    # --------------------------------------------------------
    # Numeric validation applies only to actual weight setups.
    # --------------------------------------------------------

    numeric_columns = [
        "category_weight",
        "budget_weight",
        "total_user_fold_evaluations",
        "mean_expected_precision_at_3",
        "mean_expected_recall_at_3",
        "mean_expected_ndcg_at_3",
    ]

    for column in numeric_columns:
        knowledge_df[column] = pd.to_numeric(
            knowledge_df[column],
            errors="coerce",
        )

        if knowledge_df[column].isna().any():
            raise ValueError(
                f"Column '{column}' contains missing or "
                "invalid values in Knowledge-Based rows."
            )

        if not knowledge_df[column].map(math.isfinite).all():
            raise ValueError(
                f"Column '{column}' contains non-finite values."
            )

    # --------------------------------------------------------
    # Verify that results belong to the 1000-user experiment.
    # --------------------------------------------------------

    if not (
        knowledge_df["total_user_fold_evaluations"]
        == EXPECTED_USER_FOLD_EVALUATIONS
    ).all():

        observed = sorted(
            knowledge_df[
                "total_user_fold_evaluations"
            ].unique().tolist()
        )

        raise ValueError(
            "These results do not represent the new "
            "1000-user experiment.\n"
            f"Expected evaluations per configuration: "
            f"{EXPECTED_USER_FOLD_EVALUATIONS}\n"
            f"Observed values: {observed}\n"
            "Run the new weight sensitivity experiment first."
        )

    # --------------------------------------------------------
    # Validate weight values.
    # --------------------------------------------------------

    if not (knowledge_df["category_weight"] >= 0).all():
        raise ValueError(
            "Category weights cannot be negative."
        )

    if not (knowledge_df["budget_weight"] >= 0).all():
        raise ValueError(
            "Budget weights cannot be negative."
        )

    weight_sums = (
        knowledge_df["category_weight"]
        + knowledge_df["budget_weight"]
    )

    if not (
        weight_sums.sub(1.0).abs() <= 1e-9
    ).all():
        raise ValueError(
            "Every category/budget weight pair must sum to 1.0."
        )

    if knowledge_df.duplicated(
        subset=["category_weight", "budget_weight"]
    ).any():
        raise ValueError(
            "Duplicate category/budget weight combinations found."
        )

    # --------------------------------------------------------
    # Validate evaluation metrics.
    # --------------------------------------------------------

    metric_columns = [
        "mean_expected_precision_at_3",
        "mean_expected_recall_at_3",
        "mean_expected_ndcg_at_3",
    ]

    for column in metric_columns:
        if not knowledge_df[column].between(0, 1).all():
            raise ValueError(
                f"Metric '{column}' contains values outside [0, 1]."
            )

    return knowledge_df


# ============================================================
# WEIGHT SELECTION
# ============================================================

def select_best_weights(df):
    ranked = df.sort_values(
        by=[
            "mean_expected_ndcg_at_3",
            "mean_expected_recall_at_3",
            "mean_expected_precision_at_3",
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

    config["knowledge_weights"] = {
        "category_weight": float(
            selected["category_weight"]
        ),
        "budget_weight": float(
            selected["budget_weight"]
        ),
    }

    config["knowledge_weight_selection"] = {
        "source": str(
            INPUT_FILE.relative_to(ROOT)
        ),
        "model": str(selected["model"]),
        "total_user_fold_evaluations": int(
            selected["total_user_fold_evaluations"]
        ),
        "mean_expected_ndcg_at_3": float(
            selected["mean_expected_ndcg_at_3"]
        ),
        "mean_expected_recall_at_3": float(
            selected["mean_expected_recall_at_3"]
        ),
        "mean_expected_precision_at_3": float(
            selected["mean_expected_precision_at_3"]
        ),
        "selection_priority": [
            "mean_expected_ndcg_at_3",
            "mean_expected_recall_at_3",
            "mean_expected_precision_at_3",
        ],
    }

    temporary_file = CONFIG_FILE.with_suffix(".tmp")

    try:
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

    except Exception:
        if temporary_file.exists():
            temporary_file.unlink()

        raise


# ============================================================
# MAIN
# ============================================================

def main():
    print("=" * 65)
    print("KNOWLEDGE-BASED WEIGHT SELECTION")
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
        f"Total rows found: {len(df)}"
    )

    df = validate_results(df)

    print(
        f"\nValid Knowledge-Based configurations: {len(df)}"
    )

    selected = select_best_weights(df)

    print("\nSelected configuration:")
    print(f"Model: {selected['model']}")

    print(
        f"Category weight: "
        f"{selected['category_weight']:.2f}"
    )

    print(
        f"Budget weight: "
        f"{selected['budget_weight']:.2f}"
    )

    print(
        f"NDCG@3: "
        f"{selected['mean_expected_ndcg_at_3']:.6f}"
    )

    print(
        f"Recall@3: "
        f"{selected['mean_expected_recall_at_3']:.6f}"
    )

    print(
        f"Precision@3: "
        f"{selected['mean_expected_precision_at_3']:.6f}"
    )

    update_experiment_config(selected)

    print("\nConfiguration saved successfully:")
    print(CONFIG_FILE.relative_to(ROOT))

    print("\n" + "=" * 65)
    print("KNOWLEDGE WEIGHT SELECTION COMPLETED")
    print("=" * 65)


if __name__ == "__main__":
    main()
