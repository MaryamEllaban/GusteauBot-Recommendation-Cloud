
from pathlib import Path
import json

import numpy as np
import pandas as pd


INPUT_FILE = Path("datasets/processed/ratings.csv")
OUTPUT_DIR = Path("datasets/splits")

N_SPLITS = 5
RANDOM_SEED = 20261210


def main():
    ratings = pd.read_csv(INPUT_FILE)

    required_columns = {"user_id", "item_id", "rating"}
    if set(ratings.columns) != required_columns:
        raise ValueError(
            f"Unexpected columns: {ratings.columns.tolist()}"
        )

    if ratings.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate user-item pairs detected.")

    if not ratings["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    user_counts = ratings.groupby("user_id").size()

    if user_counts.min() < N_SPLITS:
        raise ValueError("Every user needs at least 5 ratings.")

    rng = np.random.default_rng(RANDOM_SEED)
    fold_assignment = np.full(len(ratings), -1, dtype=int)

    for user_id, positions in ratings.groupby(
        "user_id", sort=True
    ).indices.items():
        shuffled = rng.permutation(positions)
        chunks = np.array_split(shuffled, N_SPLITS)

        for fold_number, chunk in enumerate(chunks):
            fold_assignment[chunk] = fold_number

    if (fold_assignment < 0).any():
        raise RuntimeError("Some ratings were not assigned.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    summary_rows = []
    tested_indices = []

    for fold_number in range(N_SPLITS):
        test_mask = fold_assignment == fold_number

        train_df = ratings.loc[~test_mask].copy()
        test_df = ratings.loc[test_mask].copy()

        train_pairs = set(
            zip(train_df["user_id"], train_df["item_id"])
        )
        test_pairs = set(
            zip(test_df["user_id"], test_df["item_id"])
        )

        if train_pairs.intersection(test_pairs):
            raise RuntimeError("Train/test overlap detected.")

        if set(train_df["user_id"]) != set(ratings["user_id"]):
            raise RuntimeError("A user is missing from training.")

        if set(test_df["user_id"]) != set(ratings["user_id"]):
            raise RuntimeError("A user is missing from testing.")

        fold_dir = OUTPUT_DIR / f"fold_{fold_number + 1}"
        fold_dir.mkdir(parents=True, exist_ok=True)

        train_df.to_csv(fold_dir / "train.csv", index=False)
        test_df.to_csv(fold_dir / "test.csv", index=False)

        tested_indices.extend(ratings.index[test_mask].tolist())

        summary_rows.append({
            "fold": fold_number + 1,
            "train_ratings": len(train_df),
            "test_ratings": len(test_df),
            "train_users": train_df["user_id"].nunique(),
            "test_users": test_df["user_id"].nunique(),
            "train_items": train_df["item_id"].nunique(),
            "test_items": test_df["item_id"].nunique(),
        })

        print(
            f"Fold {fold_number + 1}: "
            f"train={len(train_df)}, "
            f"test={len(test_df)}, "
            f"users={test_df['user_id'].nunique()}, "
            f"items in train={train_df['item_id'].nunique()}"
        )

    if len(tested_indices) != len(ratings):
        raise RuntimeError("Incorrect total test count.")

    if len(set(tested_indices)) != len(ratings):
        raise RuntimeError("A rating appears in multiple test folds.")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(OUTPUT_DIR / "fold_summary.csv", index=False)

    validation = {
        "method": "Per-user 5-Fold Cross-Validation",
        "n_splits": N_SPLITS,
        "random_seed": RANDOM_SEED,
        "total_ratings": len(ratings),
        "total_users": ratings["user_id"].nunique(),
        "total_items": ratings["item_id"].nunique(),
        "all_ratings_tested_exactly_once": True,
        "train_test_overlap": False,
    }

    with open(
        OUTPUT_DIR / "validation.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(validation, file, indent=4)

    print("\nCross-validation completed successfully.")
    print("\nFold summary:")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    main()
