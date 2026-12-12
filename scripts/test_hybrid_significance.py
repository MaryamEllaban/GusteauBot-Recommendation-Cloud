
import numpy as np
import pandas as pd

from pathlib import Path
from scipy.stats import wilcoxon, rankdata


# ============================================================
# CONFIGURATION
# ============================================================

INPUT_PATH = Path(
    "reports/final_evaluation/final_component_comparison_per_user.csv"
)

OUTPUT_DIR = Path("reports/final_evaluation")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

EXPECTED_FOLDS = 5

MODELS = [
    "Hybrid H2",
    "Popularity",
    "Knowledge-Based",
]

METRICS = [
    "precision_at_3",
    "recall_at_3",
    "ndcg_at_3",
]

METRIC_LABELS = {
    "precision_at_3": "Precision@3",
    "recall_at_3": "Recall@3",
    "ndcg_at_3": "NDCG@3",
}

COMPARISONS = [
    ("Hybrid H2", "Popularity"),
    ("Hybrid H2", "Knowledge-Based"),
]

BOOTSTRAP_ITERATIONS = 10000
RANDOM_SEED = 20261211


# ============================================================
# HOLM-BONFERRONI CORRECTION
# ============================================================

def holm_correction(p_values):
    """Holm-Bonferroni adjusted p-values."""

    p_values = np.asarray(p_values, dtype=float)

    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)

    running_max = 0.0
    total = len(p_values)

    for rank, index in enumerate(order):
        corrected = (total - rank) * p_values[index]
        running_max = max(running_max, corrected)
        adjusted[index] = min(running_max, 1.0)

    return adjusted


# ============================================================
# EFFECT SIZE
# ============================================================

def paired_rank_biserial(differences):
    """Calculate paired rank-biserial correlation."""

    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]

    nonzero = differences[differences != 0]

    if len(nonzero) == 0:
        return 0.0

    ranks = rankdata(np.abs(nonzero), method="average")

    positive_rank_sum = ranks[nonzero > 0].sum()
    negative_rank_sum = ranks[nonzero < 0].sum()

    total_rank_sum = positive_rank_sum + negative_rank_sum

    return (
        (positive_rank_sum - negative_rank_sum) / total_rank_sum
    )


# ============================================================
# BOOTSTRAP CONFIDENCE INTERVAL
# ============================================================

def bootstrap_mean_ci(differences, rng):
    """User-level paired bootstrap confidence interval."""

    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]

    n = len(differences)

    if n == 0:
        return np.nan, np.nan

    bootstrap_means = np.empty(
        BOOTSTRAP_ITERATIONS,
        dtype=float
    )

    for i in range(BOOTSTRAP_ITERATIONS):
        sample = rng.choice(
            differences,
            size=n,
            replace=True
        )

        bootstrap_means[i] = sample.mean()

    lower, upper = np.percentile(
        bootstrap_means,
        [2.5, 97.5]
    )

    return float(lower), float(upper)


# ============================================================
# WILCOXON SIGNED-RANK TEST
# ============================================================

def run_wilcoxon(differences):
    """Run a two-sided paired Wilcoxon test."""

    differences = np.asarray(differences, dtype=float)
    differences = differences[np.isfinite(differences)]

    if len(differences) == 0:
        return np.nan, np.nan

    if np.all(differences == 0):
        return 0.0, 1.0

    result = wilcoxon(
        differences,
        zero_method="wilcox",
        alternative="two-sided",
        method="auto"
    )

    return float(result.statistic), float(result.pvalue)


# ============================================================
# INPUT VALIDATION
# ============================================================

def validate_input_data(df):

    required_columns = {
        "fold",
        "user_id",
        "model",
        *METRICS,
    }

    missing = required_columns - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    df = df[df["model"].isin(MODELS)].copy()

    if df.empty:
        raise ValueError("No comparison models found.")

    if df[["fold", "user_id", "model"]].isna().any().any():
        raise ValueError(
            "Missing fold, user_id, or model values."
        )

    if df.duplicated(
        subset=["fold", "user_id", "model"]
    ).any():
        raise ValueError(
            "Duplicate user-fold-model observations found."
        )

    observed_folds = sorted(df["fold"].unique())

    if len(observed_folds) != EXPECTED_FOLDS:
        raise ValueError(
            f"Expected {EXPECTED_FOLDS} folds, "
            f"found {len(observed_folds)}."
        )

    all_users = set(df["user_id"].unique())

    if not all_users:
        raise ValueError("No users found in input data.")

    # Every fold must contain the same user set.
    for fold_number in observed_folds:

        fold_users = set(
            df.loc[
                df["fold"] == fold_number,
                "user_id"
            ].unique()
        )

        if fold_users != all_users:
            raise ValueError(
                f"User set mismatch in fold {fold_number}."
            )

    expected_observations = (
        len(all_users) * EXPECTED_FOLDS
    )

    model_counts = df.groupby("model").size()

    print("\nRows per model:")
    print(model_counts.to_string())

    for model in MODELS:

        actual_count = int(model_counts.get(model, 0))

        if actual_count != expected_observations:
            raise ValueError(
                f"{model}: expected "
                f"{expected_observations} observations "
                f"({len(all_users)} users x "
                f"{EXPECTED_FOLDS} folds), "
                f"found {actual_count}."
            )

    # Confirm that all models use identical user-fold observations.
    observation_sets = {}

    for model in MODELS:

        subset = df[df["model"] == model]

        observation_sets[model] = set(
            zip(subset["fold"], subset["user_id"])
        )

    reference_set = observation_sets["Hybrid H2"]

    for model in MODELS[1:]:

        if observation_sets[model] != reference_set:
            raise ValueError(
                f"User-fold observations differ for {model}."
            )

    if len(reference_set) != expected_observations:
        raise ValueError(
            "Unexpected number of aligned user-fold observations."
        )

    return df, len(all_users), expected_observations


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 80)
    print("HYBRID H2 - STATISTICAL SIGNIFICANCE TESTING")
    print("=" * 80)

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    print("\n========== INPUT VALIDATION ==========")

    print("Original rows:", len(df))
    print("Models:", sorted(df["model"].dropna().unique()))

    df, number_of_users, expected_observations = (
        validate_input_data(df)
    )

    print("Folds:", EXPECTED_FOLDS)
    print("Unique users:", number_of_users)
    print("Expected observations per model:", expected_observations)

    print("\nUser-fold alignment: PASSED")

    # Aggregate the five folds into one observation per user.
    # NaN Recall/NDCG values are excluded, not converted to zero.
    user_level = (
        df.groupby(["user_id", "model"])[METRICS]
        .mean()
        .reset_index()
    )

    print("\n========== USER-LEVEL AGGREGATION ==========")
    print("Aggregated rows:", len(user_level))

    rng = np.random.default_rng(RANDOM_SEED)

    results = []

    for metric in METRICS:

        for proposed_model, comparison_model in COMPARISONS:

            wide = user_level.pivot(
                index="user_id",
                columns="model",
                values=metric
            )

            paired = wide[
                [proposed_model, comparison_model]
            ].dropna()

            hybrid_values = paired[proposed_model].to_numpy()
            comparison_values = paired[comparison_model].to_numpy()

            differences = hybrid_values - comparison_values

            n = len(differences)

            if n < 2:
                raise ValueError(
                    f"Insufficient paired users for {metric}."
                )

            statistic, p_value = run_wilcoxon(differences)

            effect_size = paired_rank_biserial(differences)

            ci_lower, ci_upper = bootstrap_mean_ci(
                differences,
                rng
            )

            results.append({
                "metric": METRIC_LABELS[metric],
                "hybrid_model": proposed_model,
                "comparison_model": comparison_model,
                "paired_users": n,
                "hybrid_mean": hybrid_values.mean(),
                "comparison_mean": comparison_values.mean(),
                "mean_difference": differences.mean(),
                "median_difference": np.median(differences),
                "ci_95_lower": ci_lower,
                "ci_95_upper": ci_upper,
                "wilcoxon_statistic": statistic,
                "p_value": p_value,
                "rank_biserial_effect": effect_size,
            })

    results_df = pd.DataFrame(results)

    # Correct all six comparisons together.
    results_df["holm_adjusted_p"] = holm_correction(
        results_df["p_value"].to_numpy()
    )

    results_df["significant_at_0_05"] = (
        results_df["holm_adjusted_p"] < 0.05
    )

    results_df["direction"] = np.where(
        results_df["mean_difference"] > 0,
        "Hybrid H2 higher",
        np.where(
            results_df["mean_difference"] < 0,
            "Comparison model higher",
            "Equal mean"
        )
    )

    output_path = (
        OUTPUT_DIR / "hybrid_significance_results.csv"
    )

    results_df.to_csv(output_path, index=False)

    print("\n" + "=" * 110)
    print("PAIRED WILCOXON TEST - USER-LEVEL RESULTS")
    print("=" * 110)

    display_columns = [
        "metric",
        "comparison_model",
        "paired_users",
        "hybrid_mean",
        "comparison_mean",
        "mean_difference",
        "ci_95_lower",
        "ci_95_upper",
        "p_value",
        "holm_adjusted_p",
        "rank_biserial_effect",
        "significant_at_0_05",
    ]

    print(
        results_df[display_columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.6f}"
        )
    )

    print("\n========== INTERPRETATION ==========")

    for _, row in results_df.iterrows():

        print(
            f"\n{row['metric']} - "
            f"Hybrid H2 vs {row['comparison_model']}"
        )

        print("Direction:", row["direction"])
        print(
            "Mean difference:",
            f"{row['mean_difference']:.6f}"
        )
        print(
            "95% CI:",
            f"[{row['ci_95_lower']:.6f}, "
            f"{row['ci_95_upper']:.6f}]"
        )
        print(
            "Holm-adjusted p-value:",
            f"{row['holm_adjusted_p']:.6f}"
        )
        print(
            "Rank-biserial effect:",
            f"{row['rank_biserial_effect']:.6f}"
        )

        if row["significant_at_0_05"]:
            print(
                "Conclusion: Statistically significant "
                "difference after Holm correction."
            )
        else:
            print(
                "Conclusion: No statistically significant "
                "difference after Holm correction."
            )

    print("\n========== SAVED REPORT ==========")
    print(output_path)

    print("\nSTATISTICAL SIGNIFICANCE TESTING COMPLETED")


if __name__ == "__main__":
    main()
