
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_hybrid import (
    N_FOLDS,
    OUTPUT_DIR,
    load_validation_fold,
)


# ============================================================
# CONFIGURATION
# ============================================================

K = 3
RELEVANT_RATING_THRESHOLD = 4

KB_WEIGHT_OPTIONS = [0.20, 0.40, 0.60]

BASE_SCORE_FILE = "component_scores_fold_{}.csv"
CF_SCORE_FILE = "cf_component_scores_fold_{}.csv"

OUTPUT_PER_USER = OUTPUT_DIR / "hybrid_validation_per_user.csv"
OUTPUT_PER_FOLD = OUTPUT_DIR / "hybrid_validation_per_fold.csv"
OUTPUT_SUMMARY = OUTPUT_DIR / "hybrid_validation_summary.csv"

REQUIRED_RANK_COLUMNS = [
    "content_score_rank",
    "knowledge_score_rank",
    "popularity_score_rank",
    "user_cf_score_rank",
    "item_cf_score_rank",
    "mf_score_rank",
]

HYBRID_CONFIGURATIONS = [
    (
        "H1_Content_UserCF_KB",
        [
            "content_score_rank",
            "user_cf_score_rank",
        ],
    ),
    (
        "H2_ItemCF_MF_KB",
        [
            "item_cf_score_rank",
            "mf_score_rank",
        ],
    ),
    (
        "H3_Content_ItemCF_KB",
        [
            "content_score_rank",
            "item_cf_score_rank",
        ],
    ),
    (
        "H4_All_Five_Components",
        [
            "content_score_rank",
            "user_cf_score_rank",
            "item_cf_score_rank",
            "mf_score_rank",
        ],
    ),
]


# ============================================================
# DATA VALIDATION
# ============================================================

def validate_fold_data(
    train,
    validation,
    candidates,
    fold_number,
):

    required = {"user_id", "item_id", "rating"}

    for name, data in [
        ("sub_train", train),
        ("validation", validation),
    ]:

        if not required.issubset(data.columns):
            raise ValueError(
                f"Invalid {name} columns in fold {fold_number}."
            )

        if data.empty:
            raise ValueError(
                f"Empty {name} data in fold {fold_number}."
            )

        if data.duplicated(
            ["user_id", "item_id"]
        ).any():

            raise ValueError(
                f"Duplicate user-item pairs in {name}."
            )

        if not data["rating"].between(1, 5).all():
            raise ValueError(
                f"Invalid ratings in {name}."
            )

    train_pairs = set(
        zip(train["user_id"], train["item_id"])
    )

    validation_pairs = set(
        zip(validation["user_id"], validation["item_id"])
    )

    candidate_pairs = set(
        zip(candidates["user_id"], candidates["item_id"])
    )

    if train_pairs.intersection(validation_pairs):
        raise ValueError(
            "Training/validation leakage detected."
        )

    if train_pairs.intersection(candidate_pairs):
        raise ValueError(
            "Seen training items in candidate set."
        )

    if not validation_pairs.issubset(candidate_pairs):
        raise ValueError(
            "Some validation items are missing from candidates."
        )

    if candidates.duplicated(
        ["user_id", "item_id"]
    ).any():

        raise ValueError(
            "Duplicate candidate pairs."
        )

    if set(candidates["user_id"]) != set(train["user_id"]):
        raise ValueError(
            "Candidate users differ from training users."
        )

    if set(train["user_id"]) != set(validation["user_id"]):
        raise ValueError(
            "Training and validation user sets differ."
        )

    if not set(REQUIRED_RANK_COLUMNS).issubset(
        candidates.columns
    ):

        raise ValueError(
            "Missing component percentile rank columns."
        )

    for column in REQUIRED_RANK_COLUMNS:

        values = candidates[column].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values in {column}."
            )

        if (values < 0).any() or (values > 1).any():
            raise ValueError(
                f"Percentile ranks outside [0, 1]: {column}."
            )

    if (candidates.groupby("user_id").size() < K).any():
        raise ValueError(
            "A user has fewer than K candidates."
        )


# ============================================================
# TIE-AWARE METRICS
# ============================================================

def dcg_at_k(relevance, k):

    relevance = np.asarray(
        relevance[:k],
        dtype=float,
    )

    if len(relevance) == 0:
        return 0.0

    discounts = 1.0 / np.log2(
        np.arange(2, len(relevance) + 2)
    )

    return float(
        np.sum(relevance * discounts)
    )


def expected_dcg_with_ties(
    user_data,
    score_column,
):

    ranked = user_data.sort_values(
        score_column,
        ascending=False,
        kind="mergesort",
    )

    expected_dcg = 0.0
    current_position = 0
    boundary_info = None

    for score, group in ranked.groupby(
        score_column,
        sort=False,
    ):

        group_size = len(group)

        remaining_positions = K - current_position

        if remaining_positions <= 0:
            break

        selected_positions = min(
            group_size,
            remaining_positions,
        )

        relevant_in_group = int(
            group["is_relevant"].sum()
        )

        relevance_probability = (
            relevant_in_group / group_size
        )

        positions = np.arange(
            current_position + 2,
            current_position + selected_positions + 2,
        )

        discounts = 1.0 / np.log2(positions)

        expected_dcg += (
            relevance_probability * discounts.sum()
        )

        if (
            boundary_info is None
            and current_position < K
            and current_position + group_size >= K
        ):

            boundary_info = {
                "boundary_tie_count": group_size,
                "boundary_slots_available": selected_positions,
                "boundary_tie_affects_top3": (
                    group_size > selected_positions
                ),
            }

        current_position += group_size

    if boundary_info is None:
        raise ValueError(
            "Could not identify the Top-K boundary."
        )

    return float(expected_dcg), boundary_info


def evaluate_one_user(
    user_data,
    score_column,
    model_name,
    fold_number,
):

    candidate_count = len(user_data)

    if candidate_count < K:
        raise ValueError(
            "Fewer than K candidates."
        )

    ranked = user_data.sort_values(
        score_column,
        ascending=False,
        kind="mergesort",
    )

    expected_hits = 0.0
    current_position = 0

    for score, group in ranked.groupby(
        score_column,
        sort=False,
    ):

        group_size = len(group)

        remaining_positions = K - current_position

        if remaining_positions <= 0:
            break

        selected_positions = min(
            group_size,
            remaining_positions,
        )

        relevant_in_group = int(
            group["is_relevant"].sum()
        )

        expected_hits += (
            selected_positions
            * relevant_in_group
            / group_size
        )

        current_position += group_size

    expected_precision = expected_hits / K

    relevant_count = int(
        user_data["is_relevant"].sum()
    )

    if relevant_count > 0:

        expected_recall = (
            expected_hits / relevant_count
        )

        ideal_relevance = np.sort(
            user_data["is_relevant"].to_numpy(
                dtype=int
            )
        )[::-1]

        ideal_dcg = dcg_at_k(
            ideal_relevance,
            K,
        )

        expected_dcg, boundary_info = (
            expected_dcg_with_ties(
                user_data,
                score_column,
            )
        )

        expected_ndcg = (
            expected_dcg / ideal_dcg
            if ideal_dcg > 0
            else 0.0
        )

    else:

        expected_recall = np.nan
        expected_ndcg = np.nan

        _, boundary_info = expected_dcg_with_ties(
            user_data,
            score_column,
        )

    return {
        "fold": fold_number,
        "user_id": int(
            user_data["user_id"].iloc[0]
        ),
        "model": model_name,
        "candidate_items": candidate_count,
        "relevant_items": relevant_count,
        "expected_hits_at_3": expected_hits,
        "expected_precision_at_3": expected_precision,
        "expected_recall_at_3": expected_recall,
        "expected_ndcg_at_3": expected_ndcg,
        "unique_scores": int(
            user_data[score_column].nunique()
        ),
        **boundary_info,
    }


# ============================================================
# MODEL CONFIGURATIONS
# ============================================================

def build_model_scores(candidates):

    model_columns = []

    individual_models = [
        ("Content-Based", "content_score_rank"),
        ("Knowledge-Based", "knowledge_score_rank"),
        ("Popularity", "popularity_score_rank"),
        ("User-Based CF", "user_cf_score_rank"),
        ("Item-Based CF", "item_cf_score_rank"),
        ("Matrix Factorization", "mf_score_rank"),
    ]

    for model_name, score_column in individual_models:

        model_columns.append(
            (model_name, score_column)
        )

    for configuration_name, component_columns in (
        HYBRID_CONFIGURATIONS
    ):

        component_count = len(component_columns)

        for kb_weight in KB_WEIGHT_OPTIONS:

            remaining_weight = 1.0 - kb_weight

            component_weight = (
                remaining_weight / component_count
            )

            score_column = (
                "hybrid_"
                + configuration_name
                + f"_KB_{kb_weight:.2f}"
            )

            candidates[score_column] = (
                kb_weight
                * candidates["knowledge_score_rank"]
            )

            for component_column in component_columns:

                candidates[score_column] += (
                    component_weight
                    * candidates[component_column]
                )

            weight_sum = (
                kb_weight
                + component_count * component_weight
            )

            if not np.isclose(weight_sum, 1.0):
                raise ValueError(
                    f"Invalid weight sum for {configuration_name}."
                )

            model_name = (
                f"{configuration_name}_KB_{kb_weight:.2f}"
            )

            model_columns.append(
                (model_name, score_column)
            )

    return candidates, model_columns


# ============================================================
# FOLD EVALUATION
# ============================================================

def evaluate_fold(fold_number):

    print(
        f"\nProcessing Fold {fold_number}..."
    )

    train, validation = load_validation_fold(
        fold_number
    )

    train = train.copy()
    validation = validation.copy()

    train["item_id"] = train["item_id"].astype(str)
    validation["item_id"] = validation["item_id"].astype(str)

    base_file = (
        OUTPUT_DIR
        / BASE_SCORE_FILE.format(fold_number)
    )

    cf_file = (
        OUTPUT_DIR
        / CF_SCORE_FILE.format(fold_number)
    )

    if not base_file.exists() or not cf_file.exists():

        raise FileNotFoundError(
            f"Missing component score files for fold {fold_number}."
        )

    base = pd.read_csv(base_file)
    candidates = pd.read_csv(cf_file)

    base["item_id"] = base["item_id"].astype(str)
    candidates["item_id"] = candidates["item_id"].astype(str)

    base_pairs = set(
        zip(base["user_id"], base["item_id"])
    )

    candidate_pairs = set(
        zip(candidates["user_id"], candidates["item_id"])
    )

    if base_pairs != candidate_pairs:
        raise ValueError(
            "Base and CF candidate sets differ."
        )

    validate_fold_data(
        train,
        validation,
        candidates,
        fold_number,
    )

    # Attach validation labels only after component scores
    # have already been generated.
    validation_labels = validation[
        ["user_id", "item_id", "rating"]
    ].rename(
        columns={
            "rating": "validation_rating"
        }
    )

    candidates = candidates.merge(
        validation_labels,
        on=["user_id", "item_id"],
        how="left",
        validate="one_to_one",
    )

    candidates["is_relevant"] = (
        candidates["validation_rating"]
        .ge(RELEVANT_RATING_THRESHOLD)
        .fillna(False)
        .astype(bool)
    )

    candidates, model_columns = build_model_scores(
        candidates
    )

    fold_results = []

    for model_name, score_column in model_columns:

        for user_id, user_data in candidates.groupby(
            "user_id",
            sort=False,
        ):

            result = evaluate_one_user(
                user_data,
                score_column,
                model_name,
                fold_number,
            )

            fold_results.append(result)

    results = pd.DataFrame(fold_results)

    print(
        f"Users evaluated: {results['user_id'].nunique()}"
    )

    print(
        f"Models evaluated: {results['model'].nunique()}"
    )

    print(
        f"User-model evaluations: {len(results)}"
    )

    print(
        "User-model evaluations with relevant items: "
        f"{(results['relevant_items'] > 0).sum()}"
    )

    return results


# ============================================================
# REPORT SUMMARIES
# ============================================================

def build_fold_summary(results):

    summary = (
        results.groupby(
            ["fold", "model"],
            as_index=False,
        )
        .agg(
            user_fold_evaluations=(
                "user_id",
                "count",
            ),
            evaluations_with_relevant_items=(
                "relevant_items",
                lambda values: int(
                    (values > 0).sum()
                ),
            ),
            mean_precision_at_3=(
                "expected_precision_at_3",
                "mean",
            ),
            mean_recall_at_3=(
                "expected_recall_at_3",
                "mean",
            ),
            mean_ndcg_at_3=(
                "expected_ndcg_at_3",
                "mean",
            ),
            mean_candidate_items=(
                "candidate_items",
                "mean",
            ),
        )
    )

    return summary


def build_overall_summary(
    results,
    fold_summary,
):

    overall = (
        results.groupby(
            "model",
            as_index=False,
        )
        .agg(
            user_fold_evaluations=(
                "user_id",
                "count",
            ),
            evaluations_with_relevant_items=(
                "relevant_items",
                lambda values: int(
                    (values > 0).sum()
                ),
            ),
            mean_precision_at_3=(
                "expected_precision_at_3",
                "mean",
            ),
            std_precision_at_3=(
                "expected_precision_at_3",
                "std",
            ),
            mean_recall_at_3=(
                "expected_recall_at_3",
                "mean",
            ),
            std_recall_at_3=(
                "expected_recall_at_3",
                "std",
            ),
            mean_ndcg_at_3=(
                "expected_ndcg_at_3",
                "mean",
            ),
            std_ndcg_at_3=(
                "expected_ndcg_at_3",
                "std",
            ),
            mean_candidate_items=(
                "candidate_items",
                "mean",
            ),
        )
    )

    fold_variability = (
        fold_summary.groupby("model")
        .agg(
            fold_mean_ndcg=(
                "mean_ndcg_at_3",
                "mean",
            ),
            fold_std_ndcg=(
                "mean_ndcg_at_3",
                "std",
            ),
        )
        .reset_index()
    )

    overall = overall.merge(
        fold_variability,
        on="model",
        how="left",
        validate="one_to_one",
    )

    overall = overall.sort_values(
        [
            "mean_ndcg_at_3",
            "mean_recall_at_3",
            "mean_precision_at_3",
        ],
        ascending=False,
        na_position="last",
    )

    return overall


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("GUSTEAUBOT HYBRID CONFIGURATION VALIDATION")
    print("=" * 75)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    all_results = []

    for fold_number in range(
        1,
        N_FOLDS + 1,
    ):

        fold_results = evaluate_fold(
            fold_number
        )

        all_results.append(fold_results)

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    fold_summary = build_fold_summary(
        results
    )

    overall_summary = build_overall_summary(
        results,
        fold_summary,
    )

    results.to_csv(
        OUTPUT_PER_USER,
        index=False,
    )

    fold_summary.to_csv(
        OUTPUT_PER_FOLD,
        index=False,
    )

    overall_summary.to_csv(
        OUTPUT_SUMMARY,
        index=False,
    )

    print("\n" + "=" * 75)
    print("OVERALL VALIDATION RESULTS")
    print("=" * 75)

    display_columns = [
        "model",
        "mean_precision_at_3",
        "mean_recall_at_3",
        "mean_ndcg_at_3",
        "evaluations_with_relevant_items",
    ]

    print(
        overall_summary[display_columns].to_string(
            index=False,
            float_format=lambda value: f"{value:.5f}",
        )
    )

    print("\nSaved reports:")

    print(OUTPUT_PER_USER)
    print(OUTPUT_PER_FOLD)
    print(OUTPUT_SUMMARY)

    print("\n" + "=" * 75)
    print("HYBRID VALIDATION COMPLETED")
    print("=" * 75)

    print(
        f"Total user-model evaluations: {len(results)}"
    )

    print(
        "Models evaluated per fold: "
        f"{results['model'].nunique()}"
    )

    print(
        "\nOnly sub_train.csv was used to generate component scores."
    )

    print(
        "Validation ratings were used only for relevance evaluation."
    )

    print(
        "Original test files were not accessed."
    )


if __name__ == "__main__":
    main()
