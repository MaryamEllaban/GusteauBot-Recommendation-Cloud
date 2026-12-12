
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

MODELS = ["Knowledge-Based", "Popularity"]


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

    required = [
        "category",
        "price_min_egp",
        "price_max_egp",
    ]

    if items[required].isna().any().any():
        raise ValueError("Incomplete menu metadata.")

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
        raise ValueError("Duplicate preference profiles.")

    required = [
        "budget_min_egp",
        "budget_max_egp",
        "preferred_categories",
    ]

    if preferences[required].isna().any().any():
        raise ValueError("Incomplete preference profiles.")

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


def validate_fold_data(train, test, items, fold_number):
    required = {"user_id", "item_id", "rating"}

    for name, data in [("train", train), ("test", test)]:
        if not required.issubset(data.columns):
            raise ValueError(
                f"Fold {fold_number}: invalid {name} columns."
            )

        if data.empty:
            raise ValueError(
                f"Fold {fold_number}: empty {name} data."
            )

        if data.duplicated(["user_id", "item_id"]).any():
            raise ValueError(
                f"Fold {fold_number}: duplicate {name} ratings."
            )

        if not data["rating"].between(1, 5).all():
            raise ValueError(
                f"Fold {fold_number}: invalid {name} ratings."
            )

    train_users = set(train["user_id"])
    test_users = set(test["user_id"])

    if train_users != test_users:
        raise ValueError(
            f"Fold {fold_number}: train/test users differ."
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

    catalog_ids = set(items["item_id"])

    unknown_ids = (
        set(train["item_id"]) | set(test["item_id"])
    ) - catalog_ids

    if unknown_ids:
        raise ValueError(
            f"Fold {fold_number}: unknown item IDs: "
            f"{sorted(unknown_ids)}"
        )


def dcg_at_k(relevance, k):
    relevance = np.asarray(relevance[:k], dtype=float)

    if len(relevance) == 0:
        return 0.0

    discounts = np.log2(
        np.arange(2, len(relevance) + 2)
    )

    return float(np.sum(relevance / discounts))


def evaluate_ranking(
    user_data,
    score_column,
    model_name,
    fold_number,
):
    ranked = user_data.sort_values(
        [score_column, "item_id"],
        ascending=[False, True],
        kind="mergesort",
    )

    top_k = ranked.head(K)

    relevance = (
        ranked["is_relevant"].to_numpy(dtype=int)
    )

    top_relevance = (
        top_k["is_relevant"].to_numpy(dtype=int)
    )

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
        "fold": fold_number,
        "user_id": int(user_data["user_id"].iloc[0]),
        "model": model_name,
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
    fold_dir = SPLITS_DIR / f"fold_{fold_number}"

    train_path = fold_dir / "train.csv"
    test_path = fold_dir / "test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Missing train/test files for fold {fold_number}."
        )

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    validate_fold_data(
        train,
        test,
        items,
        fold_number,
    )

    train_users = set(train["user_id"])
    preference_users = set(preferences["user_id"])

    if not train_users.issubset(preference_users):
        raise ValueError(
            f"Fold {fold_number}: missing user preferences."
        )

    # Popularity is calculated from training data only.
    popularity = (
        train.groupby("item_id")
        .size()
        .rename("popularity_count")
        .reset_index()
    )

    catalog = items.merge(
        popularity,
        on="item_id",
        how="left",
        validate="one_to_one",
    )

    catalog["popularity_count"] = (
        catalog["popularity_count"]
        .fillna(0)
        .astype(int)
    )

    # Remove each user's training items from their candidates.
    candidates = train[
        ["user_id", "item_id"]
    ].merge(
        catalog,
        on="item_id",
        how="inner",
        validate="many_to_one",
    )

    candidates = candidates[
        ["user_id", "item_id"]
    ].drop_duplicates()

    all_users = pd.DataFrame(
        {"user_id": sorted(train_users)}
    )

    all_items = catalog[
        ["item_id"]
    ].copy()

    all_users["_key"] = 1
    all_items["_key"] = 1

    candidates = all_users.merge(
        all_items,
        on="_key",
        how="inner",
    ).drop(columns="_key")

    # Exclude items rated by this user in training.
    candidates = candidates.merge(
        train[["user_id", "item_id"]].assign(
            seen_in_train=True
        ),
        on=["user_id", "item_id"],
        how="left",
        validate="one_to_one",
    )

    candidates = candidates[
        candidates["seen_in_train"].isna()
    ].drop(columns="seen_in_train")

    # Attach catalog information.
    candidates = candidates.merge(
        catalog,
        on="item_id",
        how="left",
        validate="many_to_one",
    )

    # Attach known test ratings.
    candidates = candidates.merge(
        test[["user_id", "item_id", "rating"]],
        on=["user_id", "item_id"],
        how="left",
        validate="one_to_one",
    )

    # Unrated candidates are unknown, not confirmed dislikes.
    # For this offline ranking experiment only, they are treated
    # as non-relevant under the standard implicit-feedback assumption.
    candidates["is_relevant"] = (
        candidates["rating"].fillna(0)
        >= RELEVANT_RATING_THRESHOLD
    ).astype(int)

    candidates = candidates.merge(
        preferences,
        on="user_id",
        how="left",
        validate="many_to_one",
    )

    if candidates[
        [
            "category",
            "price_min_egp",
            "price_max_egp",
            "budget_min_egp",
            "budget_max_egp",
            "preferred_categories",
        ]
    ].isna().any().any():
        raise ValueError(
            f"Fold {fold_number}: incomplete candidate metadata."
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
                f"has fewer than {K} candidates."
            )

        for model_name, score_column in [
            ("Knowledge-Based", "knowledge_score"),
            ("Popularity", "popularity_count"),
        ]:
            user_results.append(
                evaluate_ranking(
                    user_data,
                    score_column,
                    model_name,
                    fold_number,
                )
            )

    return pd.DataFrame(user_results)


def build_summary(all_results):
    summaries = []

    for (fold, model), group in all_results.groupby(
        ["fold", "model"],
        sort=True,
    ):
        summaries.append({
            "fold": int(fold),
            "model": model,
            "users_evaluated": len(group),
            "users_with_relevant_items": int(
                group["relevant_items"].gt(0).sum()
            ),
            "mean_candidate_items": (
                group["candidate_items"].mean()
            ),
            "mean_precision_at_3": (
                group["precision_at_3"].mean()
            ),
            "mean_recall_at_3": (
                group["recall_at_3"].mean()
            ),
            "mean_ndcg_at_3": (
                group["ndcg_at_3"].mean()
            ),
        })

    return pd.DataFrame(summaries)


def build_overall_summary(all_results):
    summaries = []

    for model, group in all_results.groupby("model", sort=True):
        summaries.append({
            "model": model,
            "evaluation": "Catalog-wide ranking",
            "candidate_strategy": (
                "All catalog items except user's training items"
            ),
            "k": K,
            "relevant_rating_threshold": (
                RELEVANT_RATING_THRESHOLD
            ),
            "total_user_fold_evaluations": len(group),
            "users_with_relevant_items": int(
                group["relevant_items"].gt(0).sum()
            ),
            "mean_candidate_items": (
                group["candidate_items"].mean()
            ),
            "mean_precision_at_3": (
                group["precision_at_3"].mean()
            ),
            "mean_recall_at_3": (
                group["recall_at_3"].mean()
            ),
            "mean_ndcg_at_3": (
                group["ndcg_at_3"].mean()
            ),
        })

    return pd.DataFrame(summaries)


def main():
    print("Evaluating Catalog-Wide Top-K Ranking...")
    print(f"K: {K}")
    print(
        "Relevant rating threshold: "
        f"{RELEVANT_RATING_THRESHOLD}"
    )
    print(f"Category weight: {CATEGORY_WEIGHT}")
    print(f"Budget weight: {BUDGET_WEIGHT}")
    print(f"Folds: {N_FOLDS}")

    items = load_items()
    preferences = load_preferences()

    print(f"\nLoaded menu items: {len(items)}")
    print(
        "Loaded synthetic preference profiles: "
        f"{len(preferences)}"
    )

    all_fold_results = []

    for fold_number in range(1, N_FOLDS + 1):
        fold_results = evaluate_fold(
            fold_number,
            preferences,
            items,
        )

        all_fold_results.append(fold_results)

        fold_summary = (
            fold_results.groupby("model")
            .agg(
                users=("user_id", "count"),
                precision=("precision_at_3", "mean"),
                recall=("recall_at_3", "mean"),
                ndcg=("ndcg_at_3", "mean"),
            )
        )

        print(f"\nFold {fold_number}")

        for model_name in MODELS:
            row = fold_summary.loc[model_name]

            print(
                f"{model_name}: "
                f"Users={int(row['users'])}, "
                f"Precision@3={row['precision']:.4f}, "
                f"Recall@3={row['recall']:.4f}, "
                f"NDCG@3={row['ndcg']:.4f}"
            )

    all_results = pd.concat(
        all_fold_results,
        ignore_index=True,
    )

    fold_summary_df = build_summary(all_results)
    overall_summary_df = build_overall_summary(all_results)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    user_path = (
        REPORTS_DIR / "catalog_ranking_per_user.csv"
    )

    fold_path = (
        REPORTS_DIR / "catalog_ranking_per_fold.csv"
    )

    summary_path = (
        REPORTS_DIR / "catalog_ranking_summary.csv"
    )

    all_results.to_csv(user_path, index=False)
    fold_summary_df.to_csv(fold_path, index=False)
    overall_summary_df.to_csv(summary_path, index=False)

    print("\n" + "=" * 75)
    print("CATALOG-WIDE TOP-K RANKING SUMMARY")
    print("=" * 75)

    print(
        overall_summary_df.to_string(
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
