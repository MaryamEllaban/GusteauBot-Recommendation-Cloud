
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error


ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "datasets" / "splits"
REPORTS_DIR = ROOT / "reports"

sys.path.insert(0, str(ROOT / "backend"))

from app.database import get_db_connection


# Model configuration
CATEGORY_WEIGHT = 0.60
BUDGET_WEIGHT = 0.40

MIN_RATING = 1.0
MAX_RATING = 5.0

MODEL_NAME = "Knowledge-Based"


def load_items():
    query = """
        SELECT
            item_id,
            category,
            price_min_egp,
            price_max_egp
        FROM menu_items
        ORDER BY item_id;
    """

    with get_db_connection() as connection:
        rows = connection.execute(query).fetchall()

    items = pd.DataFrame(
        rows,
        columns=[
            "item_id",
            "category",
            "price_min_egp",
            "price_max_egp",
        ],
    )

    if items.empty:
        raise ValueError("No menu items found.")

    if items["item_id"].duplicated().any():
        raise ValueError("Duplicate item IDs found.")

    if items["category"].isna().any():
        raise ValueError("Some menu items have missing categories.")

    if items[
        ["price_min_egp", "price_max_egp"]
    ].isna().any().any():
        raise ValueError("Some menu items have missing prices.")

    items["price_min_egp"] = pd.to_numeric(
        items["price_min_egp"]
    )
    items["price_max_egp"] = pd.to_numeric(
        items["price_max_egp"]
    )

    if (
        items["price_min_egp"] > items["price_max_egp"]
    ).any():
        raise ValueError("Invalid item price range found.")

    items["price_midpoint"] = (
        items["price_min_egp"] + items["price_max_egp"]
    ) / 2.0

    return items


def load_preferences():
    query = """
        SELECT
            u.user_id,
            up.budget_min_egp,
            up.budget_max_egp,
            up.preferred_categories
        FROM users u
        JOIN user_preferences up
            ON up.user_id = u.user_id
        WHERE u.is_synthetic = TRUE
        ORDER BY u.user_id;
    """

    with get_db_connection() as connection:
        rows = connection.execute(query).fetchall()

    preferences = pd.DataFrame(
        rows,
        columns=[
            "user_id",
            "budget_min_egp",
            "budget_max_egp",
            "preferred_categories",
        ],
    )

    if preferences.empty:
        raise ValueError("No synthetic user preferences found.")

    if preferences["user_id"].duplicated().any():
        raise ValueError("Duplicate user preference profiles found.")

    required_columns = [
        "budget_min_egp",
        "budget_max_egp",
        "preferred_categories",
    ]

    if preferences[required_columns].isna().any().any():
        raise ValueError("Incomplete user preference profiles found.")

    preferences["budget_min_egp"] = pd.to_numeric(
        preferences["budget_min_egp"]
    )
    preferences["budget_max_egp"] = pd.to_numeric(
        preferences["budget_max_egp"]
    )

    if (
        preferences["budget_min_egp"]
        > preferences["budget_max_egp"]
    ).any():
        raise ValueError("Invalid user budget range found.")

    preferences["preferred_categories"] = preferences[
        "preferred_categories"
    ].apply(lambda value: list(value) if value else [])

    if preferences["preferred_categories"].apply(
        lambda categories: len(categories) == 0
    ).any():
        raise ValueError("A user has no preferred categories.")

    return preferences


def calculate_category_score(item_category, preferred_categories):
    if item_category in preferred_categories:
        return 1.0

    return 0.0


def calculate_budget_score(
    item_min,
    item_max,
    budget_min,
    budget_max,
):
    """
    Score price compatibility using the item's price interval.

    1.0: Entire item price range is within the user budget.
    0.5: Price range partially overlaps the user budget.
    0.0: No overlap with the user budget.
    """

    if item_min >= budget_min and item_max <= budget_max:
        return 1.0

    if item_max < budget_min or item_min > budget_max:
        return 0.0

    return 0.5


def calculate_knowledge_score(user, item):
    category_score = calculate_category_score(
        item["category"],
        user["preferred_categories"],
    )

    budget_score = calculate_budget_score(
        item["price_min_egp"],
        item["price_max_egp"],
        user["budget_min_egp"],
        user["budget_max_egp"],
    )

    final_score = (
        CATEGORY_WEIGHT * category_score
        + BUDGET_WEIGHT * budget_score
    )

    return float(final_score)


def build_user_predictions(preferences, items, user_ids):
    """
    Build predictions for users using preference information only.

    Rating history and test ratings are not used to calculate
    knowledge-based recommendation scores.
    """

    item_lookup = items.set_index("item_id")

    predictions = []

    for _, user in preferences.iterrows():
        user_id = int(user["user_id"])

        if user_id not in user_ids:
            continue

        for item_id, item in item_lookup.iterrows():
            score = calculate_knowledge_score(user, item)

            predicted_rating = (
                MIN_RATING
                + score * (MAX_RATING - MIN_RATING)
            )

            predictions.append(
                {
                    "user_id": user_id,
                    "item_id": item_id,
                    "prediction": predicted_rating,
                    "knowledge_score": score,
                }
            )

    return pd.DataFrame(predictions)


def validate_split(train, test, fold_number):
    required_columns = {"user_id", "item_id", "rating"}

    if not required_columns.issubset(train.columns):
        raise ValueError(
            f"Fold {fold_number}: invalid train columns."
        )

    if not required_columns.issubset(test.columns):
        raise ValueError(
            f"Fold {fold_number}: invalid test columns."
        )

    if train.empty or test.empty:
        raise ValueError(
            f"Fold {fold_number}: empty train or test split."
        )

    if train.duplicated(["user_id", "item_id"]).any():
        raise ValueError(
            f"Fold {fold_number}: duplicate train ratings."
        )

    if test.duplicated(["user_id", "item_id"]).any():
        raise ValueError(
            f"Fold {fold_number}: duplicate test ratings."
        )

    overlap = train.merge(
        test,
        on=["user_id", "item_id"],
        how="inner",
    )

    if not overlap.empty:
        raise ValueError(
            f"Fold {fold_number}: train/test leakage detected."
        )

    for frame in [train, test]:
        if not frame["rating"].between(1, 5).all():
            raise ValueError(
                f"Fold {fold_number}: invalid rating values."
            )


def evaluate_fold(fold_number, preferences, items):
    fold_dir = SPLITS_DIR / f"fold_{fold_number}"

    train_path = fold_dir / "train.csv"
    test_path = fold_dir / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing split files for fold {fold_number}."
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    validate_split(train, test, fold_number)

    synthetic_ids = set(preferences["user_id"].astype(int))
    fold_users = set(train["user_id"].astype(int))
    test_users = set(test["user_id"].astype(int))

    if not fold_users.issubset(synthetic_ids):
        raise ValueError(
            f"Fold {fold_number}: unknown training users."
        )

    if not test_users.issubset(synthetic_ids):
        raise ValueError(
            f"Fold {fold_number}: unknown test users."
        )

    if not set(train["item_id"]).issubset(set(items["item_id"])):
        raise ValueError(
            f"Fold {fold_number}: unknown training items."
        )

    if not set(test["item_id"]).issubset(set(items["item_id"])):
        raise ValueError(
            f"Fold {fold_number}: unknown test items."
        )

    # Generate scores using preference profiles only.
    predictions = build_user_predictions(
        preferences,
        items,
        test_users,
    )

    # Select predictions for held-out user-item pairs.
    evaluation = test.merge(
        predictions[["user_id", "item_id", "prediction"]],
        on=["user_id", "item_id"],
        how="left",
        validate="one_to_one",
    )

    if evaluation["prediction"].isna().any():
        raise ValueError(
            f"Fold {fold_number}: missing predictions."
        )

    y_true = evaluation["rating"].to_numpy(dtype=float)
    y_pred = evaluation["prediction"].to_numpy(dtype=float)

    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))

    return {
        "fold": fold_number,
        "model": MODEL_NAME,
        "mae": float(mae),
        "rmse": float(rmse),
        "test_ratings": len(evaluation),
        "fallback_predictions": 0,
        "category_weight": CATEGORY_WEIGHT,
        "budget_weight": BUDGET_WEIGHT,
    }


def main():
    print("Evaluating Knowledge-Based Filtering...")
    print(f"Category weight: {CATEGORY_WEIGHT}")
    print(f"Budget weight: {BUDGET_WEIGHT}")

    items = load_items()
    preferences = load_preferences()

    print(f"Loaded menu items: {len(items)}")
    print(f"Loaded synthetic preference profiles: {len(preferences)}")

    results = []

    for fold_number in range(1, 6):
        result = evaluate_fold(
            fold_number,
            preferences,
            items,
        )

        results.append(result)

        print(
            f"\nFold {fold_number} - Knowledge-Based: "
            f"MAE={result['mae']:.4f}, "
            f"RMSE={result['rmse']:.4f}, "
            f"Fallbacks={result['fallback_predictions']}"
        )

    results_df = pd.DataFrame(results)

    summary = {
        "model": MODEL_NAME,
        "mean_mae": results_df["mae"].mean(),
        "std_mae": results_df["mae"].std(ddof=0),
        "mean_rmse": results_df["rmse"].mean(),
        "std_rmse": results_df["rmse"].std(ddof=0),
        "total_test_ratings": results_df["test_ratings"].sum(),
        "total_fallback_predictions": results_df[
            "fallback_predictions"
        ].sum(),
        "category_weight": CATEGORY_WEIGHT,
        "budget_weight": BUDGET_WEIGHT,
    }

    summary_df = pd.DataFrame([summary])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    per_fold_path = (
        REPORTS_DIR / "knowledge_based_results_per_fold.csv"
    )

    summary_path = (
        REPORTS_DIR / "knowledge_based_results_summary.csv"
    )

    results_df.to_csv(per_fold_path, index=False)
    summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 65)
    print("KNOWLEDGE-BASED FILTERING CROSS-VALIDATION SUMMARY")
    print("=" * 65)

    print(summary_df.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nSaved files:")
    print(per_fold_path)
    print(summary_path)


if __name__ == "__main__":
    main()
