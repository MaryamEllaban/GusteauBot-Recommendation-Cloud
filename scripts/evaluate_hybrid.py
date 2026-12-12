
from pathlib import Path

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

WEIGHT_TUNING_DIR = ROOT / "datasets" / "weight_tuning"
MENU_FILE = ROOT / "datasets" / "raw" / "menu_catalog.csv"

OUTPUT_DIR = ROOT / "reports" / "hybrid"

N_FOLDS = 5
K = 3
RELEVANT_RATING_THRESHOLD = 4

# Frozen Knowledge-Based weights from the previous experiment.
CATEGORY_WEIGHT = 0.60
BUDGET_WEIGHT = 0.40

# Content-Based feature weights.
CONTENT_FEATURE_WEIGHTS = {
    "name_en": 1.0,
    "name_ar": 1.0,
    "category": 1.5,
    "description": 0.7,
}


# ============================================================
# CONTENT-BASED FEATURE PREPARATION
# ============================================================

def load_content_similarity():
    """
    Build a content similarity matrix using menu text only.

    No ratings or validation labels are used here.
    """

    if not MENU_FILE.exists():
        raise FileNotFoundError(
            f"Menu file not found: {MENU_FILE}"
        )

    menu = pd.read_csv(MENU_FILE)

    required_columns = {
        "item_id",
        "name_en",
        "name_ar",
        "category",
        "description",
    }

    missing = required_columns - set(menu.columns)

    if missing:
        raise ValueError(
            f"Missing menu columns: {sorted(missing)}"
        )

    if menu["item_id"].isna().any():
        raise ValueError("Menu contains missing item IDs.")

    if menu["item_id"].duplicated().any():
        raise ValueError("Menu contains duplicate item IDs.")

    menu = menu.copy()

    for column in CONTENT_FEATURE_WEIGHTS:
        menu[column] = (
            menu[column]
            .fillna("")
            .astype(str)
            .str.strip()
        )

    weighted_similarities = np.zeros(
        (len(menu), len(menu)),
        dtype=np.float64,
    )

    total_weight = 0.0

    for column, weight in CONTENT_FEATURE_WEIGHTS.items():

        text_values = menu[column]

        if not text_values.str.len().gt(0).any():
            print(
                f"Skipping empty content feature: {column}"
            )
            continue

        vectorizer = TfidfVectorizer(
            lowercase=True,
            strip_accents=None,
            token_pattern=r"(?u)\b\w+\b",
        )

        feature_matrix = vectorizer.fit_transform(
            text_values
        )

        feature_similarity = cosine_similarity(
            feature_matrix,
            dense_output=True,
        )

        weighted_similarities += (
            weight * feature_similarity
        )

        total_weight += weight

        print(
            f"Content feature loaded: {column} "
            f"| vocabulary={len(vectorizer.vocabulary_)} "
            f"| weight={weight}"
        )

    if total_weight == 0:
        raise ValueError(
            "No usable content features were found."
        )

    content_similarity = (
        weighted_similarities / total_weight
    )

    content_similarity = np.clip(
        content_similarity,
        0.0,
        1.0,
    )

    item_index = {
        item_id: index
        for index, item_id in enumerate(menu["item_id"])
    }

    return menu, content_similarity, item_index


# ============================================================
# VALIDATION DATA LOADING
# ============================================================

def load_validation_fold(fold_number):
    """
    Load only sub_train.csv and validation.csv.

    Original cross-validation train/test files are not accessed.
    """

    fold_dir = (
        WEIGHT_TUNING_DIR / f"fold_{fold_number}"
    )

    train_file = fold_dir / "sub_train.csv"
    validation_file = fold_dir / "validation.csv"

    if not train_file.exists():
        raise FileNotFoundError(train_file)

    if not validation_file.exists():
        raise FileNotFoundError(validation_file)

    train = pd.read_csv(train_file)
    validation = pd.read_csv(validation_file)

    required_columns = {
        "user_id",
        "item_id",
        "rating",
    }

    for name, dataframe in [
        ("sub_train", train),
        ("validation", validation),
    ]:
        missing = required_columns - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"{name} is missing columns: "
                f"{sorted(missing)}"
            )

        if dataframe[list(required_columns)].isna().any().any():
            raise ValueError(
                f"{name} contains missing required values."
            )

        if not dataframe["rating"].between(1, 5).all():
            raise ValueError(
                f"{name} contains ratings outside 1-5."
            )

        if dataframe.duplicated(
            subset=["user_id", "item_id"]
        ).any():
            raise ValueError(
                f"{name} contains duplicate user-item pairs."
            )

    train_pairs = set(
        zip(train["user_id"], train["item_id"])
    )

    validation_pairs = set(
        zip(validation["user_id"], validation["item_id"])
    )

    overlap = train_pairs.intersection(validation_pairs)

    if overlap:
        raise ValueError(
            f"Fold {fold_number}: "
            f"train-validation overlap detected."
        )

    train_users = set(train["user_id"])
    validation_users = set(validation["user_id"])

    if train_users != validation_users:
        raise ValueError(
            f"Fold {fold_number}: "
            "train and validation user sets differ."
        )

    return train, validation


# ============================================================
# FOLD DATA VALIDATION
# ============================================================

def validate_fold_items(
    train,
    validation,
    menu,
    fold_number,
):
    menu_items = set(menu["item_id"])

    train_items = set(train["item_id"])
    validation_items = set(validation["item_id"])

    unknown_items = (
        train_items.union(validation_items)
        - menu_items
    )

    if unknown_items:
        raise ValueError(
            f"Fold {fold_number}: "
            f"unknown menu items found: "
            f"{len(unknown_items)}"
        )


# ============================================================
# MAIN DIAGNOSTIC
# ============================================================

def main():

    print("=" * 65)
    print("GUSTEAUBOT HYBRID RECOMMENDATION")
    print("VALIDATION DATA AND CONTENT PREPARATION")
    print("=" * 65)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading menu and building content similarity...")

    menu, content_similarity, item_index = (
        load_content_similarity()
    )

    print("\nContent preparation completed.")
    print(f"Menu items: {len(menu)}")
    print(
        "Similarity matrix shape: "
        f"{content_similarity.shape}"
    )
    print(
        "Similarity minimum: "
        f"{content_similarity.min():.4f}"
    )
    print(
        "Similarity maximum: "
        f"{content_similarity.max():.4f}"
    )

    print("\nChecking validation folds...")

    total_train = 0
    total_validation = 0

    for fold_number in range(1, N_FOLDS + 1):

        train, validation = load_validation_fold(
            fold_number
        )

        validate_fold_items(
            train,
            validation,
            menu,
            fold_number,
        )

        user_counts = train.groupby("user_id").size()

        total_train += len(train)
        total_validation += len(validation)

        print(f"\nFold {fold_number}")
        print("-" * 40)
        print(f"Sub-train ratings: {len(train)}")
        print(f"Validation ratings: {len(validation)}")
        print(f"Users: {train['user_id'].nunique()}")
        print(f"Training items: {train['item_id'].nunique()}")
        print(f"Validation items: {validation['item_id'].nunique()}")
        print(f"Minimum user history: {user_counts.min()}")
        print(f"Maximum user history: {user_counts.max()}")
        print(
            "Relevant validation ratings (>=4): "
            f"{(validation['rating'] >= RELEVANT_RATING_THRESHOLD).sum()}"
        )

    print("\n" + "=" * 65)
    print("ALL VALIDATION CHECKS PASSED")
    print("=" * 65)

    print(f"Total sub-train ratings: {total_train}")
    print(f"Total validation ratings: {total_validation}")
    print(f"Total menu items: {len(menu)}")
    print(
        "Total users per fold: "
        f"{train['user_id'].nunique()}"
    )

    print(
        "\nOriginal test files were not read or modified."
    )

    print(
        "No previous reports or experiment results were modified."
    )


if __name__ == "__main__":
    main()
