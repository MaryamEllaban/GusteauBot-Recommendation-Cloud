
from pathlib import Path

import pandas as pd

from app.database import get_db_connection


ROOT = Path(__file__).resolve().parents[1]

SPLITS_DIR = ROOT / "datasets" / "splits"
REPORTS_DIR = ROOT / "reports"

K = 3
N_FOLDS = 5

CATEGORY_WEIGHT = 0.6
BUDGET_WEIGHT = 0.4


def load_menu_items():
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
        return pd.read_sql_query(query, connection)


def load_user_preferences():
    query = """
        SELECT
            u.user_id,
            u.age_group,
            u.gender,
            p.budget_min_egp,
            p.budget_max_egp,
            p.preferred_categories,
            p.preferred_cuisines,
            p.dietary_preferences
        FROM users AS u
        INNER JOIN user_preferences AS p
            ON u.user_id = p.user_id
        WHERE u.is_synthetic = TRUE
        ORDER BY u.user_id;
    """

    with get_db_connection() as connection:
        return pd.read_sql_query(query, connection)


def calculate_knowledge_score(data):
    category_match = data.apply(
        lambda row: (
            1.0
            if row["category"] in (
                row["preferred_categories"] or []
            )
            else 0.0
        ),
        axis=1,
    )

    def calculate_budget_score(row):
        item_min = row["price_min_egp"]
        item_max = row["price_max_egp"]

        budget_min = row["budget_min_egp"]
        budget_max = row["budget_max_egp"]

        if pd.isna(item_min) or pd.isna(item_max):
            return 0.0

        if pd.isna(budget_min) or pd.isna(budget_max):
            return 0.0

        if item_min >= budget_min and item_max <= budget_max:
            return 1.0

        if item_max >= budget_min and item_min <= budget_max:
            return 0.5

        return 0.0

    budget_match = data.apply(
        calculate_budget_score,
        axis=1,
    )

    return (
        CATEGORY_WEIGHT * category_match
        + BUDGET_WEIGHT * budget_match
    )


def analyze_ties(user_data, fold_number, model_name, score_column):
    score_counts = user_data[score_column].value_counts()

    tied_groups = score_counts[score_counts > 1]

    total_tied_items = int(tied_groups.sum())

    top_score = user_data[score_column].max()

    top_score_tie_count = int(
        user_data[score_column].eq(top_score).sum()
    )

    ranked_scores = user_data[score_column].sort_values(
        ascending=False
    )

    boundary_score = float(ranked_scores.iloc[K - 1])

    items_above_boundary = int(
        user_data[score_column].gt(boundary_score).sum()
    )

    boundary_tie_count = int(
        user_data[score_column].eq(boundary_score).sum()
    )

    boundary_slots_available = K - items_above_boundary

    selected_boundary_count = min(
        boundary_slots_available,
        boundary_tie_count,
    )

    tie_affects_top3 = (
        boundary_tie_count > boundary_slots_available
    )

    return {
        "fold": fold_number,
        "user_id": int(user_data["user_id"].iloc[0]),
        "model": model_name,
        "candidate_items": len(user_data),
        "unique_scores": int(user_data[score_column].nunique()),
        "tied_score_groups": len(tied_groups),
        "items_in_tied_groups": total_tied_items,
        "top_score": float(top_score),
        "top_score_tie_count": top_score_tie_count,
        "top3_boundary_score": boundary_score,
        "items_above_boundary": items_above_boundary,
        "boundary_tie_count": boundary_tie_count,
        "boundary_slots_available": boundary_slots_available,
        "boundary_items_selected": selected_boundary_count,
        "boundary_tie_affects_top3": tie_affects_top3,
    }


def validate_fold(train, test, fold_number):
    required_columns = {
        "user_id",
        "item_id",
        "rating",
    }

    for name, dataframe in [
        ("train", train),
        ("test", test),
    ]:
        missing = required_columns - set(dataframe.columns)

        if missing:
            raise ValueError(
                f"Fold {fold_number}: {name} is missing "
                f"columns: {sorted(missing)}"
            )

        if dataframe.duplicated(
            subset=["user_id", "item_id"]
        ).any():
            raise ValueError(
                f"Fold {fold_number}: duplicate user-item "
                f"records found in {name}."
            )

    train_pairs = set(
        zip(train["user_id"], train["item_id"])
    )

    test_pairs = set(
        zip(test["user_id"], test["item_id"])
    )

    overlap = train_pairs.intersection(test_pairs)

    if overlap:
        raise ValueError(
            f"Fold {fold_number}: train/test leakage detected."
        )

    train_users = set(train["user_id"])
    test_users = set(test["user_id"])

    if train_users != test_users:
        raise ValueError(
            f"Fold {fold_number}: train/test user sets differ."
        )


def analyze_fold(
    fold_number,
    menu_items,
    user_preferences,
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

    validate_fold(train, test, fold_number)

    popularity = (
        train.groupby("item_id")
        .size()
        .rename("popularity_score")
        .reset_index()
    )

    all_users = sorted(train["user_id"].unique())

    fold_results = []

    for user_id in all_users:
        user_train = train[
            train["user_id"] == user_id
        ]

        seen_items = set(user_train["item_id"])

        candidates = menu_items[
            ~menu_items["item_id"].isin(seen_items)
        ].copy()

        if len(candidates) < K:
            raise ValueError(
                f"Fold {fold_number}, user {user_id}: "
                f"fewer than {K} candidate items."
            )

        preference = user_preferences[
            user_preferences["user_id"] == user_id
        ]

        if len(preference) != 1:
            raise ValueError(
                f"Expected exactly one preference profile "
                f"for synthetic user {user_id}."
            )

        preference_row = preference.iloc[0]

        for column in [
            "budget_min_egp",
            "budget_max_egp",
        ]:
            candidates[column] = preference_row[column]

        for column in [
            "preferred_categories",
            "preferred_cuisines",
            "dietary_preferences",
        ]:
            candidates[column] = [
                preference_row[column]
            ] * len(candidates)

        candidates["user_id"] = user_id

        candidates = candidates.merge(
            popularity,
            on="item_id",
            how="left",
        )

        candidates["popularity_score"] = (
            candidates["popularity_score"].fillna(0)
        )

        candidates["knowledge_score"] = (
            calculate_knowledge_score(candidates)
        )

        kb_result = analyze_ties(
            candidates,
            fold_number,
            "Knowledge-Based",
            "knowledge_score",
        )

        popularity_result = analyze_ties(
            candidates,
            fold_number,
            "Popularity",
            "popularity_score",
        )

        fold_results.append(kb_result)
        fold_results.append(popularity_result)

    print(
        f"Fold {fold_number}: "
        f"users={len(all_users)}, "
        f"candidates={sum(r['candidate_items'] for r in fold_results[::2])}"
    )

    return fold_results


def main():
    print("Analyzing Catalog-Wide Ranking Ties...")
    print(f"Top K: {K}")

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    menu_items = load_menu_items()

    user_preferences = load_user_preferences()

    print(f"Menu items: {len(menu_items)}")
    print(f"Synthetic users: {len(user_preferences)}")

    if menu_items["item_id"].duplicated().any():
        raise ValueError("Duplicate menu item IDs found.")

    if user_preferences["user_id"].duplicated().any():
        raise ValueError("Duplicate synthetic user profiles found.")

    if menu_items[
        ["price_min_egp", "price_max_egp"]
    ].isna().all(axis=None):
        raise ValueError("Menu price data is entirely missing.")

    all_results = []

    for fold_number in range(1, N_FOLDS + 1):
        results = analyze_fold(
            fold_number,
            menu_items,
            user_preferences,
        )

        all_results.extend(results)

    per_user = pd.DataFrame(all_results)

    per_user_path = (
        REPORTS_DIR / "catalog_ranking_ties_per_user.csv"
    )

    per_user.to_csv(
        per_user_path,
        index=False,
    )

    summary = (
        per_user.groupby("model")
        .agg(
            user_fold_evaluations=("user_id", "count"),
            mean_candidate_items=("candidate_items", "mean"),
            mean_unique_scores=("unique_scores", "mean"),
            mean_tied_score_groups=("tied_score_groups", "mean"),
            mean_items_in_tied_groups=("items_in_tied_groups", "mean"),
            mean_top_score_tie_count=("top_score_tie_count", "mean"),
            mean_boundary_tie_count=("boundary_tie_count", "mean"),
            affected_top3_evaluations=(
                "boundary_tie_affects_top3",
                "sum",
            ),
            affected_top3_percentage=(
                "boundary_tie_affects_top3",
                lambda values: values.mean() * 100,
            ),
        )
        .reset_index()
    )

    summary_path = (
        REPORTS_DIR / "catalog_ranking_ties_summary.csv"
    )

    summary.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("CATALOG-WIDE RANKING TIE ANALYSIS")
    print("=" * 75)

    print(
        summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved files:")
    print(per_user_path.resolve())
    print(summary_path.resolve())


if __name__ == "__main__":
    main()
