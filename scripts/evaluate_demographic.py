
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.database import get_db_connection


SPLITS_DIR = ROOT / "datasets" / "splits"
OUTPUT_DIR = ROOT / "reports"

FOLD_COUNT = 5
SMOOTHING_ALPHA = 20.0

REQUIRED_COLUMNS = {"user_id", "item_id", "rating"}


def load_demographics():
    """Load demographic attributes for synthetic users only."""

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT user_id, age_group, gender
                FROM users
                WHERE is_synthetic = TRUE
                ORDER BY user_id;
                """
            )

            rows = cursor.fetchall()

    demographics = pd.DataFrame(
        rows,
        columns=["user_id", "age_group", "gender"],
    )

    if demographics.empty:
        raise ValueError("No synthetic user demographics found.")

    if demographics["user_id"].duplicated().any():
        raise ValueError("Duplicate user IDs in demographic data.")

    if demographics[["age_group", "gender"]].isna().any().any():
        raise ValueError(
            "Missing age_group or gender in synthetic users."
        )

    print(f"Loaded demographic profiles: {len(demographics)}")

    return demographics


def validate_data(data, name, fold_number):
    if set(data.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            f"Unexpected columns in fold {fold_number} {name}."
        )

    if data.empty:
        raise ValueError(
            f"Empty {name} data in fold {fold_number}."
        )

    if not data["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    if data.duplicated(["user_id", "item_id"]).any():
        raise ValueError(
            f"Duplicate user-item pairs in fold {fold_number} {name}."
        )


def make_group_key(row, group_columns):
    return tuple(row[column] for column in group_columns)


def build_group_statistics(train, group_columns):
    """
    Build demographic group statistics from training ratings only.

    The statistics are stored as:
        group_key -> [rating_sum, rating_count]

    A second dictionary stores each user's own contribution,
    so that the target user's ratings can be excluded.
    """

    group_totals = {}
    user_group_totals = {}

    for row in train.itertuples(index=False):
        values = row._asdict()
        group_key = tuple(
            values[column] for column in group_columns
        )

        user_id = values["user_id"]
        rating = float(values["rating"])

        if group_key not in group_totals:
            group_totals[group_key] = [0.0, 0]

        group_totals[group_key][0] += rating
        group_totals[group_key][1] += 1

        user_key = (user_id, group_key)

        if user_key not in user_group_totals:
            user_group_totals[user_key] = [0.0, 0]

        user_group_totals[user_key][0] += rating
        user_group_totals[user_key][1] += 1

    return group_totals, user_group_totals


def predict_demographic_rating(
    user_id,
    group_key,
    global_mean,
    group_totals,
    user_group_totals,
):
    """
    Predict using other users in the same demographic group.

    The target user's own training ratings are excluded.
    Smoothing pulls small-group estimates toward the global mean.
    """

    total_sum, total_count = group_totals.get(
        group_key,
        [0.0, 0],
    )

    own_sum, own_count = user_group_totals.get(
        (user_id, group_key),
        [0.0, 0],
    )

    other_users_count = total_count - own_count
    other_users_sum = total_sum - own_sum

    if other_users_count <= 0:
        return global_mean, True

    prediction = (
        other_users_sum + SMOOTHING_ALPHA * global_mean
    ) / (
        other_users_count + SMOOTHING_ALPHA
    )

    return float(np.clip(prediction, 1, 5)), False


def evaluate_model(
    train,
    test,
    group_columns,
    model_name,
    fold_number,
):
    global_mean = float(train["rating"].mean())

    group_totals, user_group_totals = build_group_statistics(
        train,
        group_columns,
    )

    predictions = []
    actual = []
    fallback_count = 0

    for row in test.itertuples(index=False):
        values = row._asdict()

        user_id = values["user_id"]
        group_key = tuple(
            values[column] for column in group_columns
        )

        prediction, used_fallback = predict_demographic_rating(
            user_id=user_id,
            group_key=group_key,
            global_mean=global_mean,
            group_totals=group_totals,
            user_group_totals=user_group_totals,
        )

        predictions.append(prediction)
        actual.append(float(values["rating"]))

        if used_fallback:
            fallback_count += 1

    errors = np.array(actual) - np.array(predictions)

    return {
        "fold": fold_number,
        "model": model_name,
        "mae": float(np.mean(np.abs(errors))),
        "rmse": float(np.sqrt(np.mean(errors ** 2))),
        "test_ratings": len(test),
        "fallback_predictions": fallback_count,
        "smoothing_alpha": SMOOTHING_ALPHA,
        "global_mean": global_mean,
    }


def evaluate_fold(fold_number, demographics):
    fold_dir = SPLITS_DIR / f"fold_{fold_number}"

    train = pd.read_csv(fold_dir / "train.csv")
    test = pd.read_csv(fold_dir / "test.csv")

    validate_data(train, "train", fold_number)
    validate_data(test, "test", fold_number)

    train_pairs = set(
        zip(train["user_id"], train["item_id"])
    )
    test_pairs = set(
        zip(test["user_id"], test["item_id"])
    )

    if train_pairs.intersection(test_pairs):
        raise ValueError("Train/test leakage detected.")

    demographic_ids = set(demographics["user_id"])

    fold_user_ids = (
        set(train["user_id"]) | set(test["user_id"])
    )

    if not fold_user_ids.issubset(demographic_ids):
        raise ValueError(
            "A fold contains users without synthetic demographics."
        )

    train = train.merge(
        demographics,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    test = test.merge(
        demographics,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    if train[["age_group", "gender"]].isna().any().any():
        raise ValueError("Missing demographic data in training set.")

    if test[["age_group", "gender"]].isna().any().any():
        raise ValueError("Missing demographic data in test set.")

    age_result = evaluate_model(
        train=train,
        test=test,
        group_columns=["age_group"],
        model_name="Age-Based",
        fold_number=fold_number,
    )

    age_gender_result = evaluate_model(
        train=train,
        test=test,
        group_columns=["age_group", "gender"],
        model_name="Age + Gender-Based",
        fold_number=fold_number,
    )

    return [age_result, age_gender_result]


def main():
    print("Evaluating Demographic Filtering...")
    print(f"Smoothing alpha: {SMOOTHING_ALPHA}")
    print("Models: Age-Based and Age + Gender-Based")

    demographics = load_demographics()

    all_results = []

    for fold_number in range(1, FOLD_COUNT + 1):
        fold_results = evaluate_fold(
            fold_number,
            demographics,
        )

        all_results.extend(fold_results)

        for result in fold_results:
            print(
                f"\nFold {fold_number} - {result['model']}: "
                f"MAE={result['mae']:.4f}, "
                f"RMSE={result['rmse']:.4f}, "
                f"Fallbacks={result['fallback_predictions']}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(all_results)

    per_fold_file = (
        OUTPUT_DIR / "demographic_results_per_fold.csv"
    )

    summary_file = (
        OUTPUT_DIR / "demographic_results_summary.csv"
    )

    results_df.to_csv(per_fold_file, index=False)

    summary = (
        results_df.groupby("model")
        .agg(
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            total_test_ratings=("test_ratings", "sum"),
            total_fallback_predictions=(
                "fallback_predictions",
                "sum",
            ),
        )
        .reset_index()
    )

    summary["smoothing_alpha"] = SMOOTHING_ALPHA

    summary.to_csv(summary_file, index=False)

    print("\n" + "=" * 65)
    print("DEMOGRAPHIC FILTERING CROSS-VALIDATION SUMMARY")
    print("=" * 65)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved files:")
    print(per_fold_file)
    print(summary_file)


if __name__ == "__main__":
    main()
