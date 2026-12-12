
from pathlib import Path
import re

import numpy as np
import pandas as pd


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

HYBRID_INPUT = (
    ROOT
    / "reports"
    / "hybrid_final"
    / "hybrid_final_per_user.csv"
)

KNOWLEDGE_INPUT = (
    ROOT
    / "reports"
    / "final_evaluation"
    / "final_ranking_per_user.csv"
)

OUTPUT_FILE = (
    ROOT
    / "reports"
    / "final_evaluation"
    / "final_component_comparison_per_user.csv"
)

EXPECTED_USERS = 1000
EXPECTED_FOLDS = 5

EXPECTED_MODELS = [
    "Hybrid H2",
    "Popularity",
    "Knowledge-Based",
]

HYBRID_MODEL_PATTERN = re.compile(
    r"^H2_ItemCF_MF_KB_KB_\d+(?:\.\d+)?$"
)

SOURCE_METRICS = {
    "expected_precision_at_3": "precision_at_3",
    "expected_recall_at_3": "recall_at_3",
    "expected_ndcg_at_3": "ndcg_at_3",
}

OUTPUT_COLUMNS = [
    "fold",
    "user_id",
    "model",
    "precision_at_3",
    "recall_at_3",
    "ndcg_at_3",
]


# ============================================================
# GENERAL VALIDATION
# ============================================================

def validate_source_file(df, source_name):

    required_columns = {
        "fold",
        "user_id",
        "model",
        *SOURCE_METRICS.keys(),
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"{source_name}: missing columns: "
            f"{sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError(
            f"{source_name}: input file is empty."
        )

    if df[
        ["fold", "user_id", "model"]
    ].isna().any().any():
        raise ValueError(
            f"{source_name}: missing fold, user_id, or model."
        )

    df = df.copy()

    df["fold"] = pd.to_numeric(
        df["fold"],
        errors="coerce",
    )

    if df["fold"].isna().any():
        raise ValueError(
            f"{source_name}: invalid fold values."
        )

    if not np.isfinite(df["fold"]).all():
        raise ValueError(
            f"{source_name}: non-finite fold values."
        )

    if not (df["fold"] % 1 == 0).all():
        raise ValueError(
            f"{source_name}: fold values must be integers."
        )

    df["fold"] = df["fold"].astype(int)

    observed_folds = sorted(
        df["fold"].unique().tolist()
    )

    expected_fold_values = list(
        range(1, EXPECTED_FOLDS + 1)
    )

    if observed_folds != expected_fold_values:
        raise ValueError(
            f"{source_name}: expected folds "
            f"{expected_fold_values}, "
            f"found {observed_folds}."
        )

    for column in SOURCE_METRICS:

        original_values = df[column]

        converted_values = pd.to_numeric(
            original_values,
            errors="coerce",
        )

        invalid_conversion = (
            original_values.notna()
            & converted_values.isna()
        )

        if invalid_conversion.any():
            raise ValueError(
                f"{source_name}: invalid non-numeric values "
                f"found in {column}."
            )

        if (
            column == "expected_precision_at_3"
            and converted_values.isna().any()
        ):
            raise ValueError(
                f"{source_name}: missing Precision values "
                "are not allowed."
            )

        finite_values = converted_values.dropna()

        if not np.isfinite(finite_values).all():
            raise ValueError(
                f"{source_name}: non-finite values "
                f"found in {column}."
            )

        if not finite_values.between(0, 1).all():
            raise ValueError(
                f"{source_name}: values outside [0, 1] "
                f"found in {column}."
            )

        df[column] = converted_values

    return df


# ============================================================
# USER-FOLD VALIDATION
# ============================================================

def validate_user_fold_pairs(df, source_name):

    if df.duplicated(
        subset=["fold", "user_id"]
    ).any():
        raise ValueError(
            f"{source_name}: duplicate user-fold rows found."
        )

    users = set(df["user_id"].unique())

    if len(users) != EXPECTED_USERS:
        raise ValueError(
            f"{source_name}: expected {EXPECTED_USERS} users, "
            f"found {len(users)}."
        )

    expected_observations = (
        EXPECTED_USERS * EXPECTED_FOLDS
    )

    if len(df) != expected_observations:
        raise ValueError(
            f"{source_name}: expected "
            f"{expected_observations} rows, "
            f"found {len(df)}."
        )

    for fold_number in range(1, EXPECTED_FOLDS + 1):

        fold_users = set(
            df.loc[
                df["fold"] == fold_number,
                "user_id",
            ].unique()
        )

        if fold_users != users:
            raise ValueError(
                f"{source_name}: user set mismatch "
                f"in fold {fold_number}."
            )

    return users


# ============================================================
# HYBRID H2 DATA
# ============================================================

def load_hybrid_results():

    if not HYBRID_INPUT.exists():
        raise FileNotFoundError(
            f"Hybrid results not found: {HYBRID_INPUT}"
        )

    print("\nLoading Hybrid H2 results...")

    df = pd.read_csv(HYBRID_INPUT)

    df = validate_source_file(
        df,
        "Hybrid final results",
    )

    model_names = sorted(
        df["model"].astype(str).unique().tolist()
    )

    if len(model_names) != 1:
        raise ValueError(
            "Expected exactly one final Hybrid model, "
            f"found: {model_names}"
        )

    hybrid_model_name = model_names[0]

    if not HYBRID_MODEL_PATTERN.fullmatch(
        hybrid_model_name
    ):
        raise ValueError(
            "Final Hybrid model is not a valid H2 model: "
            f"{hybrid_model_name}"
        )

    result = df[
        [
            "fold",
            "user_id",
            *SOURCE_METRICS.keys(),
        ]
    ].copy()

    result["model"] = "Hybrid H2"

    result = result.rename(
        columns=SOURCE_METRICS
    )

    result = result[OUTPUT_COLUMNS]

    validate_user_fold_pairs(
        result,
        "Hybrid H2",
    )

    print(f"Source model: {hybrid_model_name}")
    print(f"Users: {result['user_id'].nunique()}")
    print(f"Rows: {len(result)}")

    return result


# ============================================================
# KNOWLEDGE-BASED AND POPULARITY DATA
# ============================================================

def load_knowledge_results():

    if not KNOWLEDGE_INPUT.exists():
        raise FileNotFoundError(
            "Final Knowledge-Based results not found: "
            f"{KNOWLEDGE_INPUT}"
        )

    print("\nLoading Knowledge-Based and Popularity results...")

    df = pd.read_csv(KNOWLEDGE_INPUT)

    df = validate_source_file(
        df,
        "Final Knowledge-Based results",
    )

    expected_source_models = {
        "Knowledge-Based",
        "Popularity",
    }

    observed_models = set(
        df["model"].astype(str).unique().tolist()
    )

    if observed_models != expected_source_models:
        raise ValueError(
            "Unexpected Knowledge-Based source models.\n"
            f"Expected: {sorted(expected_source_models)}\n"
            f"Found: {sorted(observed_models)}"
        )

    results = []

    for model_name in [
        "Knowledge-Based",
        "Popularity",
    ]:

        model_df = df[
            df["model"] == model_name
        ].copy()

        model_df = model_df[
            [
                "fold",
                "user_id",
                *SOURCE_METRICS.keys(),
            ]
        ]

        model_df = model_df.rename(
            columns=SOURCE_METRICS
        )

        model_df["model"] = model_name

        model_df = model_df[OUTPUT_COLUMNS]

        validate_user_fold_pairs(
            model_df,
            model_name,
        )

        print(
            f"{model_name}: "
            f"users={model_df['user_id'].nunique()}, "
            f"rows={len(model_df)}"
        )

        results.append(model_df)

    return results


# ============================================================
# FINAL ALIGNMENT VALIDATION
# ============================================================

def validate_combined_results(df):

    print("\nValidating combined comparison data...")

    missing_columns = set(OUTPUT_COLUMNS) - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing output columns: {sorted(missing_columns)}"
        )

    if df[
        ["fold", "user_id", "model"]
    ].isna().any().any():
        raise ValueError(
            "Missing fold, user_id, or model values."
        )

    df = df.copy()

    for column in [
        "precision_at_3",
        "recall_at_3",
        "ndcg_at_3",
    ]:

        df[column] = pd.to_numeric(
            df[column],
            errors="coerce",
        )

        if (
            column == "precision_at_3"
            and df[column].isna().any()
        ):
            raise ValueError(
                "Missing Precision values are not allowed."
            )

        finite_values = df[column].dropna()

        if not np.isfinite(finite_values).all():
            raise ValueError(
                f"Non-finite metric values found in {column}."
            )

        if not finite_values.between(0, 1).all():
            raise ValueError(
                f"Values outside [0, 1] found in {column}."
            )

    if df.duplicated(
        subset=["fold", "user_id", "model"]
    ).any():
        raise ValueError(
            "Duplicate fold-user-model observations found."
        )

    observed_models = set(
        df["model"].unique()
    )

    if observed_models != set(EXPECTED_MODELS):
        raise ValueError(
            f"Unexpected model set: {sorted(observed_models)}"
        )

    expected_rows_per_model = (
        EXPECTED_USERS * EXPECTED_FOLDS
    )

    model_counts = df.groupby("model").size()

    observation_sets = {}

    for model in EXPECTED_MODELS:

        model_df = df[
            df["model"] == model
        ].copy()

        actual = int(
            model_counts.get(model, 0)
        )

        if actual != expected_rows_per_model:
            raise ValueError(
                f"{model}: expected "
                f"{expected_rows_per_model} rows, "
                f"found {actual}."
            )

        if model_df["user_id"].nunique() != EXPECTED_USERS:
            raise ValueError(
                f"{model}: expected {EXPECTED_USERS} unique users."
            )

        observed_folds = sorted(
            model_df["fold"].unique().tolist()
        )

        expected_folds = list(
            range(1, EXPECTED_FOLDS + 1)
        )

        if observed_folds != expected_folds:
            raise ValueError(
                f"{model}: unexpected folds {observed_folds}."
            )

        for fold_number in expected_folds:

            fold_df = model_df[
                model_df["fold"] == fold_number
            ]

            if len(fold_df) != EXPECTED_USERS:
                raise ValueError(
                    f"{model}: fold {fold_number} "
                    f"must contain {EXPECTED_USERS} rows; "
                    f"found {len(fold_df)}."
                )

        observation_sets[model] = set(
            zip(
                model_df["fold"],
                model_df["user_id"],
            )
        )

    reference_set = observation_sets["Hybrid H2"]

    for model in EXPECTED_MODELS[1:]:

        if observation_sets[model] != reference_set:
            raise ValueError(
                f"User-fold alignment mismatch for {model}."
            )

    # --------------------------------------------------------
    # NaN VALIDATION
    # --------------------------------------------------------

    # Precision must never be missing.
    if df["precision_at_3"].isna().any():
        raise ValueError(
            "Precision contains missing values."
        )

    # Recall and NDCG must be undefined for the same
    # user-fold observations within each model.
    for model in EXPECTED_MODELS:

        model_df = df[
            df["model"] == model
        ]

        recall_missing = model_df[
            "recall_at_3"
        ].isna()

        ndcg_missing = model_df[
            "ndcg_at_3"
        ].isna()

        if not recall_missing.equals(ndcg_missing):
            raise ValueError(
                f"{model}: Recall and NDCG missing-value "
                "patterns do not match."
            )

    # Missing-value patterns must also match across
    # all three models for every fold-user observation.
    for metric in [
        "recall_at_3",
        "ndcg_at_3",
    ]:

        missing_mask = (
            df.pivot(
                index=["fold", "user_id"],
                columns="model",
                values=metric,
            )
            .isna()
        )

        reference_mask = missing_mask[
            "Hybrid H2"
        ]

        for model in EXPECTED_MODELS[1:]:

            if not reference_mask.equals(
                missing_mask[model]
            ):
                raise ValueError(
                    f"{metric}: missing-value pattern "
                    f"mismatch between Hybrid H2 and {model}."
                )

    expected_total_rows = (
        EXPECTED_USERS
        * EXPECTED_FOLDS
        * len(EXPECTED_MODELS)
    )

    if len(df) != expected_total_rows:
        raise ValueError(
            f"Expected {expected_total_rows} total rows, "
            f"found {len(df)}."
        )

    print("Users per model: 1000")
    print("Folds per model: 5")
    print("Models: 3")
    print(f"Rows per model: {expected_rows_per_model}")
    print(f"Total rows: {len(df)}")
    print("Duplicate observations: 0")
    print("User-fold alignment: PASSED")
    print("Precision missing values: 0")

    for metric in [
        "recall_at_3",
        "ndcg_at_3",
    ]:

        missing_count = int(
            df[metric].isna().sum()
        )

        print(
            f"{metric} undefined observations: "
            f"{missing_count}"
        )

    print("NaN pattern alignment: PASSED")

    return df


# ============================================================
# SAVE RESULTS
# ============================================================

def save_results(df):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_file = OUTPUT_FILE.with_suffix(".tmp")

    df.to_csv(
        temporary_file,
        index=False,
    )

    temporary_file.replace(OUTPUT_FILE)

    print("\nSaved comparison input:")
    print(OUTPUT_FILE)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("PREPARING FINAL STATISTICAL COMPARISON DATA")
    print("=" * 75)

    hybrid_results = load_hybrid_results()

    knowledge_results = load_knowledge_results()

    combined = pd.concat(
        [
            hybrid_results,
            *knowledge_results,
        ],
        ignore_index=True,
    )

    combined = combined.sort_values(
        by=["fold", "user_id", "model"],
        kind="mergesort",
    ).reset_index(drop=True)

    combined = validate_combined_results(
        combined
    )

    save_results(combined)

    print("\n" + "=" * 75)
    print("STATISTICAL COMPARISON DATA PREPARATION COMPLETED")
    print("=" * 75)


if __name__ == "__main__":
    main()
