
from pathlib import Path
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SPLITS_DIR = ROOT / "datasets" / "splits"
REPORTS_DIR = ROOT / "reports"

sys.path.insert(0, str(ROOT / "backend"))

from app.database import get_db_connection


# Evaluation configuration
K = 3
RELEVANT_RATING_THRESHOLD = 4

CATEGORY_WEIGHT = 0.60
BUDGET_WEIGHT = 0.40

N_FOLDS = 5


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
        raise ValueError("Duplicate menu item IDs found.")

    if items[
        ["category", "price_min_egp", "price_max_egp"]
    ].isna().any().any():
        raise ValueError("Menu item metadata is incomplete.")

    items["price_min_egp"] = pd.to_numeric(
        items["price_min_egp"]
    )
    items["price_max_egp"] = pd.to_numeric(
        items["price_max_egp"]
    )

    if (
        items["price_min_egp"] > items["price_max_egp"]
    ).any():
        raise ValueError("Invalid item price range.")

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
        raise ValueError("No synthetic preferences found.")

    if preferences["user_id"].duplicated().any():
        raise ValueError("Duplicate preference profiles found.")

    required = [
        "budget_min_egp",
        "budget_max_egp",
        "preferred_categories",
    ]

    if preferences[required].isna().any().any():
        raise ValueError("Incomplete preference profiles found.")

    preferences["budget_min_egp"] = pd.to_numeric(
        preferences["budget_min_egp"]
    )
    preferences["budget_max_egp"] = pd.to_numeric(
        preferences["budget_max_egp"]
    )

    preferences["preferred_categories"] = preferences[
        "preferred_categories"
    ].apply(lambda value: list(value) if value else [])

    if preferences["preferred_categories"].apply(
        lambda value: len(value) == 0
    ).any():
        raise ValueError("A user has no preferred categories.")

    return preferences


def calculate_budget_score(
    item_min,
    item_max,
    budget_min,
    budget_max,
):
    if item_min >= budget_min and item_max <= budget_max:
        return 1.0

    if item_max < budget_min or item_min > budget_max:
        return 0.0

    return 0.5


def calculate_knowledge_score(row):
    category_score = float(
        row["category"] in row["preferred_categories"]
    )

    budget_score = calculate_budget_score(
        row["price_min_egp"],
        row["price_max_egp"],
        row["budget_min_egp"],
        row["budget_max_egp"],
    )

    return (
        CATEGORY_WEIGHT * category_score
        + BUDGET_WEIGHT * budget_score
    )


def validate_test_data(test, fold_number):
    required = {"user_id", "item_id", "rating"}

    if not required.issubset(test.columns):
        raise ValueError(
            f"Fold {fold_number}: invalid test columns."
        )

    if test.empty:
        raise ValueError(
            f"Fold {fold_number}: empty test data."
        )

    if test.duplicated(["user_id", "item_id"]).any():
        raise ValueError(
            f"Fold {fold_number}: duplicate test ratings."
        )

    if not test["rating"].between(1, 5).all():
        raise ValueError(
            f"Fold {fold_number}: invalid rating values."
        )


def dcg_at_k(relevance, k):
    relevance = np.asarray(relevance[:k], dtype=float)

    if len(relevance) == 0:
        return 0.0

    discounts = np.log2(
        np.arange(2, len(relevance) + 2)
    )

    return float(
        np.sum(relevance / discounts)
    )


def evaluate_user_ranking(user_data):
    ranked = user_data.sort_values(
        ["knowledge_score", "item_id"],
        ascending=[False, True],
        kind="mergesort",
    )

    top_k = ranked.head(K)

    relevance = (
        ranked["rating"].to_numpy()
        >= RELEVANT_RATING_THRESHOLD
    ).astype(int)

    top_relevance = (
        top_k["rating"].to_numpy()
        >= RELEVANT_RATING_THRESHOLD
    ).astype(int)

    relevant_count = int(relevance.sum())
    hits = int(top_relevance.sum())

    precision = hits / K

    if relevant_count > 0:
        recall = hits / relevant_count

        ideal_relevance = np.sort(relevance)[::-1]

        ideal_dcg = dcg_at_k(ideal_relevance, K)
        actual_dcg = dcg_at_k(top_relevance, K)

        ndcg = (
            actual_dcg / ideal_dcg
            if ideal_dcg > 0
            else 0.0
        )
    else:
        recall = np.nan
        ndcg = np.nan

    return {
        "user_id": int(user_data["user_id"].iloc[0]),
        "candidate_items": len(user_data),
        "relevant_items": relevant_count,
        "hits_at_3": hits,
        "precision_at_3": precision,
        "recall_at_3": recall,
        "ndcg_at_3": ndcg,
    }


def evaluate_fold(
    fold_number,
    preferences,
    items,
):
    test_path = (
        SPLITS_DIR
        / f"fold_{fold_number}"
        / "test.csv"
    )

    if not test_path.exists():
        raise FileNotFoundError(
            f"Missing test file: {test_path}"
        )

    test = pd.read_csv(test_path)

    validate_test_data(test, fold_number)

    # Only held-out rated items are used as candidates.
    candidates = test.merge(
        preferences,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    candidates = candidates.merge(
        items,
        on="item_id",
        how="left",
        validate="many_to_one",
    )

    required_columns = [
        "preferred_categories",
        "budget_min_egp",
        "budget_max_egp",
        "category",
        "price_min_egp",
        "price_max_egp",
    ]

    if candidates[required_columns].isna().any().any():
        raise ValueError(
            f"Fold {fold_number}: missing candidate metadata."
        )

    candidates["knowledge_score"] = candidates.apply(
        calculate_knowledge_score,
        axis=1,
    )

    user_results = []

    for user_id, user_data in candidates.groupby(
        "user_id",
        sort=True,
    ):
        if len(user_data) < K:
            raise ValueError(
                f"Fold {fold_number}: user {user_id} "
                f"has fewer than {K} candidate items."
            )

        user_results.append(
            evaluate_user_ranking(user_data)
        )

    user_results_df = pd.DataFrame(user_results)

    return user_results_df


def main():
    print("Evaluating Knowledge-Based Top-K Ranking...")
    print(f"K: {K}")
    print(
        "Relevant rating threshold: "
        f"{RELEVANT_RATING_THRESHOLD}"
    )
    print(f"Category weight: {CATEGORY_WEIGHT}")
    print(f"Budget weight: {BUDGET_WEIGHT}")

    items = load_items()
    preferences = load_preferences()

    print(f"Loaded menu items: {len(items)}")
    print(
        "Loaded synthetic preference profiles: "
        f"{len(preferences)}"
    )

    all_user_results = []
    fold_summaries = []

    for fold_number in range(1, N_FOLDS + 1):
        user_results = evaluate_fold(
            fold_number,
            preferences,
            items,
        )

        user_results.insert(0, "fold", fold_number)

        all_user_results.append(user_results)

        fold_summary = {
            "fold": fold_number,
            "users_evaluated": len(user_results),
            "users_with_relevant_items": int(
                user_results["relevant_items"].gt(0).sum()
            ),
            "mean_precision_at_3": (
                user_results["precision_at_3"].mean()
            ),
            "mean_recall_at_3": (
                user_results["recall_at_3"].mean()
            ),
            "mean_ndcg_at_3": (
                user_results["ndcg_at_3"].mean()
            ),
            "total_hits_at_3": int(
                user_results["hits_at_3"].sum()
            ),
        }

        fold_summaries.append(fold_summary)

        print(
            f"\nFold {fold_number}: "
            f"Users={fold_summary['users_evaluated']}, "
            f"Precision@3="
            f"{fold_summary['mean_precision_at_3']:.4f}, "
            f"Recall@3="
            f"{fold_summary['mean_recall_at_3']:.4f}, "
            f"NDCG@3="
            f"{fold_summary['mean_ndcg_at_3']:.4f}"
        )

    all_users_df = pd.concat(
        all_user_results,
        ignore_index=True,
    )

    fold_summary_df = pd.DataFrame(fold_summaries)

    # Macro average across all user-fold evaluations.
    overall_summary = {
        "model": "Knowledge-Based",
        "evaluation": "Observed-test-item ranking",
        "k": K,
        "relevant_rating_threshold": (
            RELEVANT_RATING_THRESHOLD
        ),
        "total_user_fold_evaluations": len(all_users_df),
        "users_with_relevant_items": int(
            all_users_df["relevant_items"].gt(0).sum()
        ),
        "mean_precision_at_3": (
            all_users_df["precision_at_3"].mean()
        ),
        "mean_recall_at_3": (
            all_users_df["recall_at_3"].mean()
        ),
        "mean_ndcg_at_3": (
            all_users_df["ndcg_at_3"].mean()
        ),
        "category_weight": CATEGORY_WEIGHT,
        "budget_weight": BUDGET_WEIGHT,
    }

    overall_df = pd.DataFrame([overall_summary])

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    user_path = (
        REPORTS_DIR
        / "knowledge_based_ranking_per_user.csv"
    )

    fold_path = (
        REPORTS_DIR
        / "knowledge_based_ranking_per_fold.csv"
    )

    summary_path = (
        REPORTS_DIR
        / "knowledge_based_ranking_summary.csv"
    )

    all_users_df.to_csv(user_path, index=False)
    fold_summary_df.to_csv(fold_path, index=False)
    overall_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 65)
    print("KNOWLEDGE-BASED TOP-K RANKING SUMMARY")
    print("=" * 65)

    print(
        overall_df.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved files:")
    print(user_path)
    print(fold_path)
    print(summary_path)


if __name__ == "__main__":
    main()
