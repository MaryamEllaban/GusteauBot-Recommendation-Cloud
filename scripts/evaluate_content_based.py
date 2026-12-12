
from pathlib import Path

import numpy as np
import pandas as pd

from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


MENU_FILE = Path("datasets/raw/menu_catalog.csv")
SPLITS_DIR = Path("datasets/splits")
OUTPUT_DIR = Path("reports")

FOLD_COUNT = 5

REQUIRED_RATING_COLUMNS = {"user_id", "item_id", "rating"}


def load_menu_features():
    menu = pd.read_csv(MENU_FILE)

    required_columns = {
        "item_id",
        "name_en",
        "name_ar",
        "category",
        "description",
    }

    if not required_columns.issubset(menu.columns):
        raise ValueError("Menu catalog is missing required columns.")

    if menu["item_id"].duplicated().any():
        raise ValueError("Duplicate item IDs in menu catalog.")

    if menu[list(required_columns)].isna().all(axis=1).any():
        raise ValueError("A menu item has no usable feature data.")

    menu = menu.fillna({
        "name_en": "",
        "name_ar": "",
        "category": "",
        "description": "",
    })

    menu["item_id"] = menu["item_id"].astype(str)

    # Build separate text representations for each feature.
    vectorizers = [
        ("name_en", 1.0),
        ("name_ar", 1.0),
        ("category", 1.5),
        ("description", 0.7),
    ]

    feature_matrices = []

    for column, weight in vectorizers:
        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )

        matrix = vectorizer.fit_transform(menu[column])

        feature_matrices.append(matrix * weight)

    item_features = hstack(feature_matrices).tocsr()

    similarities = cosine_similarity(item_features)

    item_ids = menu["item_id"].tolist()
    item_index = {
        item_id: index
        for index, item_id in enumerate(item_ids)
    }

    return menu, similarities, item_index


def calculate_metrics(actual, predicted):
    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return float(mae), float(rmse)


def evaluate_fold(
    fold_number,
    similarities,
    item_index,
):
    fold_dir = SPLITS_DIR / f"fold_{fold_number}"

    train = pd.read_csv(fold_dir / "train.csv")
    test = pd.read_csv(fold_dir / "test.csv")

    for name, data in [("train", train), ("test", test)]:
        if set(data.columns) != REQUIRED_RATING_COLUMNS:
            raise ValueError(
                f"Unexpected columns in fold {fold_number} {name}."
            )

        if data.empty:
            raise ValueError(
                f"Empty {name} data in fold {fold_number}."
            )

        if not data["rating"].between(1, 5).all():
            raise ValueError("Ratings must be between 1 and 5.")

        if not data["item_id"].isin(item_index).all():
            raise ValueError(
                f"Unknown menu item in fold {fold_number} {name}."
            )

    train_pairs = set(zip(train["user_id"], train["item_id"]))
    test_pairs = set(zip(test["user_id"], test["item_id"]))

    if train_pairs.intersection(test_pairs):
        raise ValueError("Train/test leakage detected.")

    global_mean = float(train["rating"].mean())

    # Build each user's history using training ratings only.
    user_histories = {
        user_id: group
        for user_id, group in train.groupby("user_id")
    }

    predictions = []
    actual = []
    fallback_count = 0

    for row in test.itertuples(index=False):
        user_id = row.user_id
        target_item = str(row.item_id)

        history = user_histories.get(user_id)

        if history is None or history.empty:
            prediction = global_mean
            fallback_count += 1

        else:
            history_indices = [
                item_index[str(item_id)]
                for item_id in history["item_id"]
            ]

            history_ratings = history["rating"].to_numpy(
                dtype=float
            )

            target_index = item_index[target_item]

            weights = similarities[
                target_index,
                history_indices,
            ]

            # Ignore zero-similarity items.
            positive_mask = weights > 0

            weights = weights[positive_mask]
            ratings = history_ratings[positive_mask]

            if len(weights) == 0 or weights.sum() <= 1e-12:
                prediction = global_mean
                fallback_count += 1

            else:
                # Predict relative to the training global mean.
                prediction = global_mean + np.sum(
                    weights * (ratings - global_mean)
                ) / np.sum(weights)

        # Keep predicted ratings within the valid scale.
        prediction = float(np.clip(prediction, 1, 5))

        predictions.append(prediction)
        actual.append(float(row.rating))

    mae, rmse = calculate_metrics(
        np.array(actual),
        np.array(predictions),
    )

    return {
        "fold": fold_number,
        "model": "Content-Based TF-IDF",
        "mae": mae,
        "rmse": rmse,
        "test_ratings": len(test),
        "global_mean": global_mean,
        "fallback_predictions": fallback_count,
    }


def main():
    print("Loading menu catalog and building TF-IDF features...")

    menu, similarities, item_index = load_menu_features()

    print(f"Menu items: {len(menu)}")
    print(f"Feature matrix similarity shape: {similarities.shape}")

    results = []

    for fold_number in range(1, FOLD_COUNT + 1):
        result = evaluate_fold(
            fold_number,
            similarities,
            item_index,
        )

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
        OUTPUT_DIR / "content_based_results_per_fold.csv"
    )

    summary_file = (
        OUTPUT_DIR / "content_based_results_summary.csv"
    )

    results_df.to_csv(per_fold_file, index=False)

    summary = results_df.agg({
        "mae": ["mean", "std"],
        "rmse": ["mean", "std"],
        "test_ratings": "sum",
        "fallback_predictions": "sum",
    })

    summary.to_csv(summary_file)

    print("\n" + "=" * 55)
    print("CONTENT-BASED CROSS-VALIDATION SUMMARY")
    print("=" * 55)
    print(summary.to_string(float_format=lambda x: f"{x:.4f}"))

    print("\nSaved files:")
    print(per_fold_file)
    print(summary_file)


if __name__ == "__main__":
    main()
