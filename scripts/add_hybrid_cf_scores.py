
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_user_based import calculate_user_similarities
from evaluate_item_based import calculate_item_similarities
from evaluate_matrix_factorization import (
    train_matrix_factorization,
    predict_rating,
)
from evaluate_hybrid import (
    N_FOLDS,
    OUTPUT_DIR,
    load_validation_fold,
)


# ============================================================
# CONFIGURATION
# ============================================================

MENU_FILE = Path("datasets/raw/menu_catalog.csv")

REQUIRED_COLUMNS = {"user_id", "item_id", "rating"}

USER_CF_MIN_COMMON_ITEMS = 2
ITEM_CF_MIN_COMMON_USERS = 2

# Keep these settings consistent with the original models.
# Similarity functions use their original module constants:
# SHRINKAGE = 10.0


# ============================================================
# VALIDATION
# ============================================================

def validate_training_data(train, fold_number):

    if set(train.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            f"Unexpected training columns in fold {fold_number}."
        )

    if train.empty:
        raise ValueError(
            f"Empty training data in fold {fold_number}."
        )

    if not train["rating"].between(1, 5).all():
        raise ValueError("Training ratings must be between 1 and 5.")

    if train.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate training user-item pairs.")

    training_users = train["user_id"].nunique()

    if training_users == 0:
        raise ValueError(
            f"No training users found in fold {fold_number}."
        )


def validate_candidate_file(candidates, train, fold_number):

    required = {
        "fold",
        "user_id",
        "item_id",
        "content_score",
        "knowledge_score",
        "popularity_score",
    }

    if not required.issubset(candidates.columns):
        raise ValueError(
            f"Missing columns in component score file for fold {fold_number}."
        )

    if candidates.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate candidate user-item pairs.")

    if candidates["fold"].nunique() != 1:
        raise ValueError("Unexpected fold values in candidate file.")

    if int(candidates["fold"].iloc[0]) != fold_number:
        raise ValueError("Candidate file fold number mismatch.")

    train_pairs = set(
        zip(train["user_id"], train["item_id"])
    )

    candidate_pairs = set(
        zip(candidates["user_id"], candidates["item_id"])
    )

    if train_pairs.intersection(candidate_pairs):
        raise ValueError(
            "Training items found in recommendation candidates."
        )

    if set(candidates["user_id"]) != set(train["user_id"]):
        raise ValueError("Candidate users do not match training users.")


# ============================================================
# USER-BASED CF
# ============================================================

def calculate_user_cf_scores(train, candidates):

    (
        matrix,
        user_means,
        similarities,
        user_index,
    ) = calculate_user_similarities(train)

    user_histories = {
        user_id: group.set_index("item_id")["rating"].to_dict()
        for user_id, group in train.groupby("user_id")
    }

    scores = []
    fallback_count = 0

    for row in candidates.itertuples(index=False):

        user_id = row.user_id
        item_id = str(row.item_id)

        if user_id not in user_index:
            raise ValueError(
                f"Unknown user {user_id} in User-Based CF."
            )

        target_index = user_index[user_id]

        user_mean = float(user_means.loc[user_id])

        neighbor_indices = np.argsort(
            similarities[target_index]
        )[::-1]

        weighted_deviations = 0.0
        similarity_sum = 0.0

        for neighbor_index in neighbor_indices:

            neighbor_id = matrix.index[neighbor_index]

            if neighbor_id == user_id:
                continue

            similarity = float(
                similarities[target_index, neighbor_index]
            )

            if similarity <= 0:
                continue

            neighbor_history = user_histories.get(
                neighbor_id, {}
            )

            if item_id not in neighbor_history:
                continue

            neighbor_rating = float(
                neighbor_history[item_id]
            )

            neighbor_mean = float(
                user_means.loc[neighbor_id]
            )

            weighted_deviations += similarity * (
                neighbor_rating - neighbor_mean
            )

            similarity_sum += similarity

        if similarity_sum > 1e-12:

            prediction = user_mean + (
                weighted_deviations / similarity_sum
            )

        else:

            prediction = user_mean
            fallback_count += 1

        scores.append(
            float(np.clip(prediction, 1, 5))
        )

    return scores, fallback_count


# ============================================================
# ITEM-BASED CF
# ============================================================

def calculate_item_cf_scores(train, candidates):

    (
        matrix,
        user_means,
        similarities,
        item_index,
    ) = calculate_item_similarities(train)

    user_histories = {
        user_id: group.set_index("item_id")["rating"].to_dict()
        for user_id, group in train.groupby("user_id")
    }

    global_mean = float(train["rating"].mean())

    scores = []
    fallback_count = 0

    for row in candidates.itertuples(index=False):

        user_id = row.user_id
        item_id = str(row.item_id)

        history = user_histories.get(user_id, {})

        if (
            item_id not in item_index
            or not history
            or user_id not in user_means.index
        ):

            prediction = global_mean
            fallback_count += 1

        else:

            target_index = item_index[item_id]
            user_mean = float(user_means.loc[user_id])

            weighted_deviations = 0.0
            similarity_sum = 0.0

            for history_item, history_rating in history.items():

                if history_item not in item_index:
                    continue

                history_index = item_index[history_item]

                similarity = float(
                    similarities[target_index, history_index]
                )

                if similarity <= 0:
                    continue

                weighted_deviations += similarity * (
                    float(history_rating) - user_mean
                )

                similarity_sum += similarity

            if similarity_sum > 1e-12:

                prediction = user_mean + (
                    weighted_deviations / similarity_sum
                )

            else:

                prediction = user_mean
                fallback_count += 1

        scores.append(
            float(np.clip(prediction, 1, 5))
        )

    return scores, fallback_count


# ============================================================
# MATRIX FACTORIZATION
# ============================================================

def calculate_mf_scores(train, candidates, fold_number):

    model = train_matrix_factorization(
        train,
        fold_number,
    )

    scores = []
    fallback_count = 0

    for row in candidates.itertuples(index=False):

        prediction, used_fallback = predict_rating(
            model,
            row.user_id,
            str(row.item_id),
        )

        scores.append(float(prediction))

        if used_fallback:
            fallback_count += 1

    return scores, fallback_count


# ============================================================
# SCORE VALIDATION AND NORMALIZATION
# ============================================================

def validate_and_normalize_scores(candidates, fold_number):

    score_columns = [
        "user_cf_score",
        "item_cf_score",
        "mf_score",
    ]

    for column in score_columns:

        candidates[column] = pd.to_numeric(
            candidates[column],
            errors="raise",
        )

        values = candidates[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values in {column}, fold {fold_number}."
            )

        if (values < 1).any() or (values > 5).any():
            raise ValueError(
                f"Scores outside [1, 5] in {column}."
            )

        candidates[f"{column}_rank"] = (
            candidates.groupby("user_id")[column]
            .rank(method="average", pct=True)
        )

        rank_values = candidates[
            f"{column}_rank"
        ].to_numpy(dtype=float)

        if not np.isfinite(rank_values).all():
            raise ValueError(
                f"Non-finite percentile ranks in {column}."
            )

    return candidates


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("HYBRID COLLABORATIVE FILTERING + MATRIX FACTORIZATION SCORES")
    print("=" * 70)

    total_candidates = 0

    for fold_number in range(1, N_FOLDS + 1):

        print(f"\nProcessing Fold {fold_number}...")

        # Only sub_train and validation are loaded.
        # Validation ratings are not used to calculate model scores.
        train, validation = load_validation_fold(fold_number)

        train = train.copy()
        train["item_id"] = train["item_id"].astype(str)

        validate_training_data(train, fold_number)

        base_file = (
            OUTPUT_DIR
            / f"component_scores_fold_{fold_number}.csv"
        )

        if not base_file.exists():
            raise FileNotFoundError(
                f"Missing base component file: {base_file}"
            )

        candidates = pd.read_csv(base_file)

        candidates["item_id"] = (
            candidates["item_id"].astype(str)
        )

        validate_candidate_file(
            candidates,
            train,
            fold_number,
        )

        print(f"Candidate rows: {len(candidates)}")
        print("Calculating User-Based CF...")

        user_scores, user_fallbacks = calculate_user_cf_scores(
            train,
            candidates,
        )

        candidates["user_cf_score"] = user_scores

        print("Calculating Item-Based CF...")

        item_scores, item_fallbacks = calculate_item_cf_scores(
            train,
            candidates,
        )

        candidates["item_cf_score"] = item_scores

        print("Training Matrix Factorization...")

        mf_scores, mf_fallbacks = calculate_mf_scores(
            train,
            candidates,
            fold_number,
        )

        candidates["mf_score"] = mf_scores

        candidates = validate_and_normalize_scores(
            candidates,
            fold_number,
        )

        output_file = (
            OUTPUT_DIR
            / f"cf_component_scores_fold_{fold_number}.csv"
        )

        candidates.to_csv(
            output_file,
            index=False,
        )

        total_candidates += len(candidates)

        print("\nFallback counts:")
        print(f"User-Based CF: {user_fallbacks}")
        print(f"Item-Based CF: {item_fallbacks}")
        print(f"Matrix Factorization: {mf_fallbacks}")

        print("\nRaw score ranges:")

        for column in [
            "user_cf_score",
            "item_cf_score",
            "mf_score",
        ]:

            print(
                f"{column}: "
                f"min={candidates[column].min():.4f}, "
                f"max={candidates[column].max():.4f}, "
                f"mean={candidates[column].mean():.4f}"
            )

        print("\nPercentile rank ranges:")

        for column in [
            "user_cf_score_rank",
            "item_cf_score_rank",
            "mf_score_rank",
        ]:

            print(
                f"{column}: "
                f"min={candidates[column].min():.4f}, "
                f"max={candidates[column].max():.4f}, "
                f"mean={candidates[column].mean():.4f}"
            )

        print(f"\nSaved: {output_file}")

    print("\n" + "=" * 70)
    print("CF AND MF SCORE GENERATION COMPLETED")
    print("=" * 70)

    print(f"Total candidate rows: {total_candidates}")
    print("Training used sub_train.csv only.")
    print("Validation labels were not used to calculate scores.")
    print("Original test files were not accessed.")
    print("Original component score files were not modified.")


if __name__ == "__main__":
    main()
