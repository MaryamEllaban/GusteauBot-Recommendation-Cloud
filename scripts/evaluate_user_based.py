
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS_DIR = Path("datasets/splits")
OUTPUT_DIR = Path("reports")

FOLD_COUNT = 5
MIN_COMMON_ITEMS = 2
SHRINKAGE = 10.0

REQUIRED_COLUMNS = {"user_id", "item_id", "rating"}


def calculate_user_similarities(train):
    """
    Calculate user-user similarities using training ratings only.

    Similarity is centered cosine similarity over commonly
    rated items, with shrinkage to reduce unreliable similarities.
    """

    matrix = train.pivot(
        index="user_id",
        columns="item_id",
        values="rating",
    )

    user_means = train.groupby("user_id")["rating"].mean()
    users = matrix.index.tolist()

    similarities = np.zeros(
        (len(users), len(users)),
        dtype=float,
    )

    for i in range(len(users)):
        similarities[i, i] = 1.0

        for j in range(i + 1, len(users)):
            user_a = users[i]
            user_b = users[j]

            ratings_a = matrix.loc[user_a]
            ratings_b = matrix.loc[user_b]

            common_mask = ratings_a.notna() & ratings_b.notna()

            common_count = int(common_mask.sum())

            if common_count < MIN_COMMON_ITEMS:
                continue

            values_a = (
                ratings_a[common_mask].to_numpy(dtype=float)
                - float(user_means.loc[user_a])
            )

            values_b = (
                ratings_b[common_mask].to_numpy(dtype=float)
                - float(user_means.loc[user_b])
            )

            norm_a = np.linalg.norm(values_a)
            norm_b = np.linalg.norm(values_b)

            denominator = norm_a * norm_b

            if denominator <= 1e-12:
                continue

            similarity = float(
                np.dot(values_a, values_b) / denominator
            )

            # Reduce the influence of similarities based on
            # very few commonly rated items.
            similarity *= (
                common_count / (common_count + SHRINKAGE)
            )

            similarities[i, j] = similarity
            similarities[j, i] = similarity

    user_index = {
        user_id: index
        for index, user_id in enumerate(users)
    }

    return matrix, user_means, similarities, user_index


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
        user_index,
    ) = calculate_user_similarities(train)

    global_mean = float(train["rating"].mean())

    # Store training ratings for fast neighbor lookups.
    user_histories = {
        user_id: group.set_index("item_id")["rating"].to_dict()
        for user_id, group in train.groupby("user_id")
    }

    predictions = []
    actual = []
    fallback_count = 0
    no_neighbor_count = 0

    for row in test.itertuples(index=False):
        target_user = row.user_id
        target_item = str(row.item_id)

        if target_user not in user_index:
            prediction = global_mean
            fallback_count += 1

        else:
            target_user_index = user_index[target_user]
            target_user_mean = float(
                user_means.loc[target_user]
            )

            neighbor_indices = np.argsort(
                similarities[target_user_index]
            )[::-1]

            weighted_deviations = 0.0
            similarity_sum = 0.0

            for neighbor_index in neighbor_indices:
                neighbor_id = matrix.index[neighbor_index]

                if neighbor_id == target_user:
                    continue

                similarity = float(
                    similarities[
                        target_user_index,
                        neighbor_index,
                    ]
                )

                # Use positive similarities only.
                if similarity <= 0:
                    continue

                neighbor_history = user_histories.get(
                    neighbor_id, {}
                )

                if target_item not in neighbor_history:
                    continue

                neighbor_rating = float(
                    neighbor_history[target_item]
                )

                neighbor_mean = float(
                    user_means.loc[neighbor_id]
                )

                weighted_deviations += similarity * (
                    neighbor_rating - neighbor_mean
                )

                similarity_sum += similarity

            if similarity_sum > 1e-12:
                prediction = target_user_mean + (
                    weighted_deviations / similarity_sum
                )
            else:
                # Fall back to the target user's training mean.
                prediction = target_user_mean
                fallback_count += 1
                no_neighbor_count += 1

        prediction = float(np.clip(prediction, 1, 5))

        predictions.append(prediction)
        actual.append(float(row.rating))

    errors = np.array(actual) - np.array(predictions)

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    return {
        "fold": fold_number,
        "model": "User-Based Collaborative Filtering",
        "mae": mae,
        "rmse": rmse,
        "test_ratings": len(test),
        "global_mean": global_mean,
        "fallback_predictions": fallback_count,
        "no_positive_neighbor_predictions": no_neighbor_count,
        "min_common_items": MIN_COMMON_ITEMS,
        "shrinkage": SHRINKAGE,
    }


def main():
    print("Evaluating User-Based Collaborative Filtering...")
    print(f"Minimum common items: {MIN_COMMON_ITEMS}")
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
        OUTPUT_DIR / "user_based_results_per_fold.csv"
    )

    summary_file = (
        OUTPUT_DIR / "user_based_results_summary.csv"
    )

    results_df.to_csv(per_fold_file, index=False)

    summary = pd.DataFrame([{
        "model": "User-Based Collaborative Filtering",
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
    print("USER-BASED COLLABORATIVE FILTERING SUMMARY")
    print("=" * 55)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nSaved files:")
    print(per_fold_file)
    print(summary_file)


if __name__ == "__main__":
    main()
