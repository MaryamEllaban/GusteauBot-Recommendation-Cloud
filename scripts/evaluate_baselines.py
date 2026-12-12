
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS_DIR = Path("datasets/splits")
OUTPUT_DIR = Path("reports")

FOLD_COUNT = 5

REQUIRED_COLUMNS = {"user_id", "item_id", "rating"}


def calculate_metrics(actual, predicted):
    errors = actual - predicted

    mae = np.mean(np.abs(errors))
    rmse = np.sqrt(np.mean(errors ** 2))

    return float(mae), float(rmse)


def evaluate_fold(fold_number):
    fold_dir = SPLITS_DIR / f"fold_{fold_number}"

    train_file = fold_dir / "train.csv"
    test_file = fold_dir / "test.csv"

    if not train_file.exists() or not test_file.exists():
        raise FileNotFoundError(
            f"Missing train or test file in {fold_dir}"
        )

    train = pd.read_csv(train_file)
    test = pd.read_csv(test_file)

    for name, data in [("train", train), ("test", test)]:
        if set(data.columns) != REQUIRED_COLUMNS:
            raise ValueError(
                f"Unexpected columns in fold {fold_number} {name}"
            )

        if data.empty:
            raise ValueError(
                f"Empty {name} data in fold {fold_number}"
            )

        if not data["rating"].between(1, 5).all():
            raise ValueError(
                f"Invalid ratings in fold {fold_number} {name}"
            )

    if train.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate pairs in training data.")

    if test.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate pairs in testing data.")

    train_pairs = set(zip(train["user_id"], train["item_id"]))
    test_pairs = set(zip(test["user_id"], test["item_id"]))

    if train_pairs.intersection(test_pairs):
        raise ValueError("Train/test data leakage detected.")

    global_mean = float(train["rating"].mean())

    item_means = train.groupby("item_id")["rating"].mean()

    # Model 1: Global Average Baseline
    global_predictions = np.full(
        len(test),
        global_mean,
        dtype=float,
    )

    # Model 2: Item Average Baseline
    item_predictions = (
        test["item_id"]
        .map(item_means)
        .fillna(global_mean)
        .to_numpy(dtype=float)
    )

    actual = test["rating"].to_numpy(dtype=float)

    global_mae, global_rmse = calculate_metrics(
        actual,
        global_predictions,
    )

    item_mae, item_rmse = calculate_metrics(
        actual,
        item_predictions,
    )

    unknown_items = int(
        (~test["item_id"].isin(item_means.index)).sum()
    )

    return [
        {
            "fold": fold_number,
            "model": "Global Average",
            "mae": global_mae,
            "rmse": global_rmse,
            "test_ratings": len(test),
            "global_mean": global_mean,
            "unknown_test_items": 0,
        },
        {
            "fold": fold_number,
            "model": "Item Average",
            "mae": item_mae,
            "rmse": item_rmse,
            "test_ratings": len(test),
            "global_mean": global_mean,
            "unknown_test_items": unknown_items,
        },
    ]


def main():
    all_results = []

    for fold_number in range(1, FOLD_COUNT + 1):
        fold_results = evaluate_fold(fold_number)
        all_results.extend(fold_results)

        print(f"\nFold {fold_number}")

        for result in fold_results:
            print(
                f"{result['model']}: "
                f"MAE={result['mae']:.4f}, "
                f"RMSE={result['rmse']:.4f}"
            )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results = pd.DataFrame(all_results)

    per_fold_file = OUTPUT_DIR / "baseline_results_per_fold.csv"
    summary_file = OUTPUT_DIR / "baseline_results_summary.csv"

    results.to_csv(per_fold_file, index=False)

    summary = (
        results.groupby("model")
        .agg(
            mean_mae=("mae", "mean"),
            std_mae=("mae", "std"),
            mean_rmse=("rmse", "mean"),
            std_rmse=("rmse", "std"),
            total_test_ratings=("test_ratings", "sum"),
            unknown_test_items=("unknown_test_items", "sum"),
        )
        .reset_index()
    )

    summary.to_csv(summary_file, index=False)

    print("\n" + "=" * 55)
    print("BASELINE CROSS-VALIDATION SUMMARY")
    print("=" * 55)
    print(summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nSaved files:")
    print(per_fold_file)
    print(summary_file)


if __name__ == "__main__":
    main()
