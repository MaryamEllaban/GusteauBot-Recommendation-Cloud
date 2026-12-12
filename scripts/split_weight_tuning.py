
from pathlib import Path
import json

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "datasets" / "splits"
OUTPUT_DIR = ROOT / "datasets" / "weight_tuning"

N_FOLDS = 5
RANDOM_SEED = 20261211
VALIDATION_FRACTION = 0.20


def validate_input(ratings, fold_number):
    required_columns = {
        "user_id",
        "item_id",
        "rating",
    }

    if set(ratings.columns) != required_columns:
        raise ValueError(
            f"Fold {fold_number}: unexpected columns "
            f"{ratings.columns.tolist()}"
        )

    if ratings.empty:
        raise ValueError(
            f"Fold {fold_number}: input is empty."
        )

    if ratings.duplicated(
        ["user_id", "item_id"]
    ).any():
        raise ValueError(
            f"Fold {fold_number}: duplicate user-item pairs."
        )

    if not ratings["rating"].between(1, 5).all():
        raise ValueError(
            f"Fold {fold_number}: ratings must be 1 to 5."
        )

    user_counts = ratings.groupby("user_id").size()

    if user_counts.min() < 2:
        raise ValueError(
            f"Fold {fold_number}: every user needs "
            "at least 2 ratings."
        )


def split_one_fold(fold_number, rng):
    input_path = (
        INPUT_DIR
        / f"fold_{fold_number}"
        / "train.csv"
    )

    if not input_path.exists():
        raise FileNotFoundError(input_path)

    ratings = pd.read_csv(input_path)

    validate_input(ratings, fold_number)

    sub_train_parts = []
    validation_parts = []

    for user_id, user_data in ratings.groupby(
        "user_id",
        sort=True,
    ):
        positions = rng.permutation(len(user_data))

        validation_count = max(
            1,
            int(round(
                len(user_data) * VALIDATION_FRACTION
            )),
        )

        validation_count = min(
            validation_count,
            len(user_data) - 1,
        )

        validation_positions = positions[
            :validation_count
        ]

        train_positions = positions[
            validation_count:
        ]

        validation_parts.append(
            user_data.iloc[
                validation_positions
            ].copy()
        )

        sub_train_parts.append(
            user_data.iloc[
                train_positions
            ].copy()
        )

    sub_train = pd.concat(
        sub_train_parts,
        ignore_index=True,
    )

    validation = pd.concat(
        validation_parts,
        ignore_index=True,
    )

    original_users = set(ratings["user_id"])
    train_users = set(sub_train["user_id"])
    validation_users = set(validation["user_id"])

    if train_users != original_users:
        raise RuntimeError(
            f"Fold {fold_number}: users missing from sub-training."
        )

    if validation_users != original_users:
        raise RuntimeError(
            f"Fold {fold_number}: users missing from validation."
        )

    train_pairs = set(
        zip(sub_train["user_id"], sub_train["item_id"])
    )

    validation_pairs = set(
        zip(validation["user_id"], validation["item_id"])
    )

    if train_pairs.intersection(validation_pairs):
        raise RuntimeError(
            f"Fold {fold_number}: train-validation leakage."
        )

    original_pairs = set(
        zip(ratings["user_id"], ratings["item_id"])
    )

    if train_pairs.union(validation_pairs) != original_pairs:
        raise RuntimeError(
            f"Fold {fold_number}: ratings were lost or duplicated."
        )

    fold_dir = OUTPUT_DIR / f"fold_{fold_number}"
    fold_dir.mkdir(parents=True, exist_ok=True)

    sub_train.to_csv(
        fold_dir / "sub_train.csv",
        index=False,
    )

    validation.to_csv(
        fold_dir / "validation.csv",
        index=False,
    )

    return {
        "fold": fold_number,
        "original_train_ratings": len(ratings),
        "sub_train_ratings": len(sub_train),
        "validation_ratings": len(validation),
        "sub_train_users": sub_train["user_id"].nunique(),
        "validation_users": validation["user_id"].nunique(),
        "sub_train_items": sub_train["item_id"].nunique(),
        "validation_items": validation["item_id"].nunique(),
        "train_validation_overlap": False,
        "all_ratings_preserved": True,
    }


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    rng = np.random.default_rng(RANDOM_SEED)

    summary_rows = []

    print("Creating weight-tuning splits...")
    print(f"Random seed: {RANDOM_SEED}")
    print(
        "Validation fraction: "
        f"{VALIDATION_FRACTION:.0%}"
    )

    for fold_number in range(1, N_FOLDS + 1):
        result = split_one_fold(
            fold_number,
            rng,
        )

        summary_rows.append(result)

        print(
            f"Fold {fold_number}: "
            f"sub_train={result['sub_train_ratings']}, "
            f"validation={result['validation_ratings']}, "
            f"users={result['sub_train_users']}"
        )

    summary = pd.DataFrame(summary_rows)

    summary.to_csv(
        OUTPUT_DIR / "summary.csv",
        index=False,
    )

    report = {
        "method": (
            "Per-user 80/20 split inside each original "
            "cross-validation training fold"
        ),
        "n_folds": N_FOLDS,
        "random_seed": RANDOM_SEED,
        "validation_fraction": VALIDATION_FRACTION,
        "original_test_files_modified": False,
        "all_users_present_in_both_sets": True,
        "no_train_validation_overlap": True,
        "all_original_training_ratings_preserved": True,
        "folds": summary_rows,
    }

    with open(
        OUTPUT_DIR / "validation_report.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            report,
            file,
            indent=4,
        )

    print("\nWeight-tuning splits created successfully.")
    print("\nSummary:")
    print(summary.to_string(index=False))

    print("\nOutput directory:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
