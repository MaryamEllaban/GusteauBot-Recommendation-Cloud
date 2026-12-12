
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS_DIR = Path("datasets/splits")
OUTPUT_DIR = Path("reports")

FOLD_COUNT = 5
MIN_COMMON_USERS = 2
SHRINKAGE = 10.0

REQUIRED_COLUMNS = {"user_id", "item_id", "rating"}


def calculate_item_similarities(train):
    """
    Calculate item-item adjusted cosine similarity.

    Each user's ratings are centered around their own
    training mean before comparing commonly rated items.
    """

    matrix = train.pivot(
        index="user_id",
        columns="item_id",
        values="rating",
    )

    user_means = train.groupby("user_id")["rating"].mean()

    centered = matrix.sub(user_means, axis=0)

    item_ids = matrix.columns.tolist()
    item_count = len(item_ids)

    similarities = np.zeros(
        (item_count, item_count),
        dtype=float,
    )

    for i in range(item_count):
        similarities[i, i] = 1.0

        for j in range(i + 1, item_count):
            item_a = item_ids[i]
            item_b = item_ids[j]

            ratings_a = centered[item_a]
            ratings_b = centered[item_b]

            common_mask = (
                ratings_a.notna() & ratings_b.notna()
            )

            common_count = int(common_mask.sum())

            if common_count < MIN_COMMON_USERS:
                continue

            values_a = ratings_a[common_mask].to_numpy(
                dtype=float
            )

            values_b = ratings_b[common_mask].to_numpy(
                dtype=float
            )

            denominator = (
                np.linalg.norm(values_a)
                * np.linalg.norm(values_b)
            )

            if denominator <= 1e-12:
                continue

            similarity = float(
                np.dot(values_a, values_b) / denominator
            )

            similarity *= (
                common_count / (common_count + SHRINKAGE)
            )

            similarities[i, j] = similarity
            similarities[j, i] = similarity

    item_index = {
        item_id: index
        for index, item_id in enumerate(item_ids)
    }

    return matrix, user_means, similarities, item_index


def evaluate_fold(fold_number):
    fold_dir = SPLITS_DIR / f"fold_{fold_number}"

    train = pd.read_csv(fold_dir / "train.csv")
    test = pd.read_csv(fold_dir / "test.csv")

    for name, data in [("train", train), ("test", test)]:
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

    train_pairs = set(zip(train["user_id"], train["item_id"]))
    test_pairs = set(zip(test["user_id"], test["item_id"]))

    if train_pairs.intersection(test_pairs):
        raise ValueError("Train/test leakage detected.")

    (
        matrix,
        user_means,
        similarities,
        item_index,
    ) = calculate_item_similarities(train)

    global_mean = float(train["rating"].mean())

    # Keep each user's training ratings only.
    user_histories = {
        user_id: group.set_index("item_id")["rating"].to_dict()
        for user_id, group in train.groupby("user_id")
    }

    predictions = []
    actual = []
    fallback_count = 0

    for row in test.itertuples(index=False):
        user_id = row.user_id
        target_item = str(row.item_id)

        history = user_histories.get(user_id, {})

        if target_item not in item_index or not history:
            prediction = global_mean
            fallback_count += 1

        else:
            target_index = item_index[target_item]

            weighted_deviations = 0.0
            similarity_sum = 0.0

            for history_item, history_rating in history.items():
                if history_item not in item_index:
                    continue

                history_index = item_index[history_item]

                similarity = float(
                    similarities[
                        target_index,
                        history_index,
                    ]
                )

                # Positive similarities only.
                if similarity <= 0:
                    continue

                user_mean = float(user_means.loc[user_id])

                weighted_deviations += similarity * (
                    float(history_rating) - user_mean
                )

                similarity_sum += similarity

            if similarity_sum > 1e-12:
                user_mean = float(user_means.loc[user_id])

                prediction = user_mean + (
                    weighted_deviations / similarity_sum
                )

            else:
                prediction = float(user_means.loc[user_id])
                fallback_count += 1

        prediction = float(np.clip(prediction, 1, 5))

        predictions.append(prediction)
        actual.append(float(row.rating))

    errors = np.array(actual) - np.array(predictions)

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    return {
        "fold": fold_number,
        "model": "Item-Based Collaborative Filtering",
        "mae": mae,
        "rmse": rmse,
        "test_ratings": len(test),
        "global_mean": global_mean,
        "fallback_predictions": fallback_count,
        "min_common_users": MIN_COMMON_USERS,
        "shrinkage": SHRINKAGE,
    }


def main():
    print("Evaluating Item-Based Collaborative Filtering...")
    print(f"Minimum common users: {MIN_COMMON_USERS}")
    print(f"Similarity shrinkage: {SHRINKAGE}")

    results = []

    for fold_number in range(1, FOLD_COUNT + 1):
        result = evaluate_fold(fold_number)
        results.append(result)

        print(
            f"\nFold {fold_number}: "
            f"MAE={result['mae']:.4f}, "
            f"RMSE={result['rmse']:.4f}, "
            f"Fallbacks={result['fallback_predictions']}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    per_fold_file = (
        OUTPUT_DIR / "item_based_results_per_fold.csv"
    )

    summary_file = (
        OUTPUT_DIR / "item_based_results_summary.csv"
    )

    results_df.to_csv(per_fold_file, index=False)

    summary = pd.DataFrame([{
        "model": "Item-Based Collaborative Filtering",
        "mean_mae": results_df["mae"].mean(),
        "std_mae": results_df["mae"].std(),
        "mean_rmse": results_df["rmse"].mean(),
        "std_rmse": results_df["rmse"].std(),
        "total_test_ratings": results_df["test_ratings"].sum(),
        "total_fallback_predictions": (
            results_df["fallback_predictions"].sum()
        ),
    }])

    summary.to_csv(summary_file, index=False)

    print("\n" + "=" * 55)
    print("ITEM-BASED COLLABORATIVE FILTERING SUMMARY")
    print("=" * 55)
    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSaved files:")
    print(per_fold_file)
    print(summary_file)


if __name__ == "__main__":
    main()
