
from pathlib import Path
import json
import sys

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

SPLITS_DIR = ROOT / "datasets" / "splits"
REPORTS_DIR = ROOT / "reports" / "final_evaluation"

EXPERIMENT_CONFIG_FILE = (
    ROOT / "reports" / "experiment_config.json"
)

sys.path.insert(0, str(ROOT / "backend"))

from app.database import get_db_connection


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

K = 3
RELEVANT_RATING_THRESHOLD = 4

N_FOLDS = 5

KNOWLEDGE_WEIGHTS_CACHE = None

MODELS = {
    "Knowledge-Based": "knowledge_score",
    "Popularity": "popularity_count",
}


def load_knowledge_weights():

    global KNOWLEDGE_WEIGHTS_CACHE

    if KNOWLEDGE_WEIGHTS_CACHE is not None:
        return KNOWLEDGE_WEIGHTS_CACHE

    if not EXPERIMENT_CONFIG_FILE.exists():
        raise FileNotFoundError(
            "\nExperiment configuration file is missing:\n"
            f"{EXPERIMENT_CONFIG_FILE}\n"
            "Run the knowledge-weight selection stage first."
        )

    try:
        with EXPERIMENT_CONFIG_FILE.open(
            "r",
            encoding="utf-8",
        ) as file:
            config = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            "Experiment configuration contains invalid JSON."
        ) from error

    if not isinstance(config, dict):
        raise ValueError(
            "Experiment configuration must be a JSON object."
        )

    knowledge_weights = config.get(
        "knowledge_weights"
    )

    if not isinstance(knowledge_weights, dict):
        raise ValueError(
            "Missing 'knowledge_weights' configuration."
        )

    required_keys = [
        "category_weight",
        "budget_weight",
    ]

    for key in required_keys:
        if key not in knowledge_weights:
            raise ValueError(
                f"Missing knowledge weight: {key}"
            )

    category_weight = float(
        knowledge_weights["category_weight"]
    )

    budget_weight = float(
        knowledge_weights["budget_weight"]
    )

    weights = np.array(
        [category_weight, budget_weight],
        dtype=float,
    )

    if not np.isfinite(weights).all():
        raise ValueError(
            "Knowledge weights must be finite numbers."
        )

    if (weights < 0).any():
        raise ValueError(
            "Knowledge weights cannot be negative."
        )

    if not np.isclose(
        category_weight + budget_weight,
        1.0,
        atol=1e-9,
    ):
        raise ValueError(
            "Category and budget weights must sum to 1.0."
        )

    KNOWLEDGE_WEIGHTS_CACHE = {
        "category_weight": category_weight,
        "budget_weight": budget_weight,
    }

    return KNOWLEDGE_WEIGHTS_CACHE


# ============================================================
# DATABASE DATA
# ============================================================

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
        raise ValueError(
            "No menu items found."
        )

    if items["item_id"].duplicated().any():
        raise ValueError(
            "Duplicate menu item IDs found."
        )

    required = [
        "category",
        "price_min_egp",
        "price_max_egp",
    ]

    if items[required].isna().any().any():
        raise ValueError(
            "Incomplete menu metadata."
        )

    items["price_min_egp"] = pd.to_numeric(
        items["price_min_egp"]
    )

    items["price_max_egp"] = pd.to_numeric(
        items["price_max_egp"]
    )

    if (
        items["price_min_egp"]
        > items["price_max_egp"]
    ).any():
        raise ValueError(
            "Invalid item price range."
        )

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
        raise ValueError(
            "No synthetic preferences found."
        )

    if preferences["user_id"].duplicated().any():
        raise ValueError(
            "Duplicate preference profiles."
        )

    required = [
        "budget_min_egp",
        "budget_max_egp",
        "preferred_categories",
    ]

    if preferences[required].isna().any().any():
        raise ValueError(
            "Incomplete preference profiles."
        )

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
        raise ValueError(
            "Invalid user budget range."
        )

    preferences["preferred_categories"] = preferences[
        "preferred_categories"
    ].apply(
        lambda value: list(value) if value else []
    )

    if preferences["preferred_categories"].apply(
        lambda value: len(value) == 0
    ).any():
        raise ValueError(
            "A user has no preferred categories."
        )

    return preferences


# ============================================================
# KNOWLEDGE-BASED SCORING
# ============================================================

def calculate_budget_score(
    item_min,
    item_max,
    budget_min,
    budget_max,
):

    if (
        item_min >= budget_min
        and item_max <= budget_max
    ):
        return 1.0

    if (
        item_max < budget_min
        or item_min > budget_max
    ):
        return 0.0

    return 0.5


def calculate_knowledge_score(row):

    weights = load_knowledge_weights()

    category_weight = weights["category_weight"]
    budget_weight = weights["budget_weight"]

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
        category_weight * category_score
        + budget_weight * budget_score
    )


# ============================================================
# FOLD VALIDATION
# ============================================================

def validate_fold_data(
    train,
    test,
    items,
    fold_number,
):

    required = {
        "user_id",
        "item_id",
        "rating",
    }

    for name, data in [
        ("train", train),
        ("test", test),
    ]:

        if not required.issubset(data.columns):
            raise ValueError(
                f"Fold {fold_number}: invalid {name} columns."
            )

        if data.empty:
            raise ValueError(
                f"Fold {fold_number}: empty {name} data."
            )

        if data[
            ["user_id", "item_id", "rating"]
        ].isna().any().any():
            raise ValueError(
                f"Fold {fold_number}: missing values in {name}."
            )

        if data.duplicated(
            ["user_id", "item_id"]
        ).any():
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
        set(train["item_id"])
        | set(test["item_id"])
    ) - catalog_ids

    if unknown_ids:
        raise ValueError(
            f"Fold {fold_number}: unknown item IDs: "
            f"{sorted(unknown_ids)}"
        )


# ============================================================
# RANKING METRICS
# ============================================================

def dcg_at_k(relevance, k):

    relevance = np.asarray(
        relevance[:k],
        dtype=float,
    )

    if len(relevance) == 0:
        return 0.0

    discounts = 1.0 / np.log2(
        np.arange(2, len(relevance) + 2)
    )

    return float(
        np.sum(relevance * discounts)
    )


def expected_dcg_with_ties(
    user_data,
    score_column,
):

    ranked = user_data.sort_values(
        score_column,
        ascending=False,
        kind="mergesort",
    )

    expected_dcg = 0.0
    current_position = 0
    boundary_info = None

    for score, group in ranked.groupby(
        score_column,
        sort=False,
    ):

        group_size = len(group)

        remaining_positions = (
            K - current_position
        )

        if remaining_positions <= 0:
            break

        selected_positions = min(
            group_size,
            remaining_positions,
        )

        relevant_in_group = int(
            group["is_relevant"].sum()
        )

        relevance_probability = (
            relevant_in_group / group_size
        )

        positions = np.arange(
            current_position + 2,
            current_position + selected_positions + 2,
        )

        discounts = 1.0 / np.log2(positions)

        expected_dcg += (
            relevance_probability * discounts.sum()
        )

        if (
            boundary_info is None
            and current_position < K
            and current_position + group_size >= K
        ):

            boundary_info = {
                "boundary_score": float(score),
                "items_above_boundary": current_position,
                "boundary_tie_count": group_size,
                "boundary_slots_available": selected_positions,
                "boundary_tie_affects_top3": (
                    group_size > selected_positions
                ),
            }

        current_position += group_size

    if boundary_info is None:
        raise ValueError(
            "Could not identify the Top-K boundary group."
        )

    return float(expected_dcg), boundary_info


def evaluate_tie_aware_ranking(
    user_data,
    score_column,
    model_name,
    fold_number,
):

    candidate_count = len(user_data)

    if candidate_count < K:
        raise ValueError(
            f"User has fewer than {K} candidates."
        )

    score_counts = user_data[
        score_column
    ].value_counts()

    tied_groups = score_counts[
        score_counts > 1
    ]

    top_score = user_data[
        score_column
    ].max()

    top_score_tie_count = int(
        user_data[score_column].eq(top_score).sum()
    )

    expected_hits = 0.0
    current_position = 0

    ranked = user_data.sort_values(
        score_column,
        ascending=False,
        kind="mergesort",
    )

    for score, group in ranked.groupby(
        score_column,
        sort=False,
    ):

        group_size = len(group)

        remaining_positions = K - current_position

        if remaining_positions <= 0:
            break

        selected_positions = min(
            group_size,
            remaining_positions,
        )

        relevant_in_group = int(
            group["is_relevant"].sum()
        )

        expected_hits += (
            selected_positions
            * relevant_in_group
            / group_size
        )

        current_position += group_size

    expected_precision = expected_hits / K

    relevant_count = int(
        user_data["is_relevant"].sum()
    )

    if relevant_count > 0:

        expected_recall = (
            expected_hits / relevant_count
        )

        ideal_relevance = np.sort(
            user_data["is_relevant"].to_numpy(
                dtype=int
            )
        )[::-1]

        ideal_dcg = dcg_at_k(
            ideal_relevance,
            K,
        )

        expected_dcg, boundary_info = (
            expected_dcg_with_ties(
                user_data,
                score_column,
            )
        )

        expected_ndcg = (
            expected_dcg / ideal_dcg
            if ideal_dcg > 0
            else 0.0
        )

    else:

        expected_recall = np.nan
        expected_ndcg = np.nan

        _, boundary_info = expected_dcg_with_ties(
            user_data,
            score_column,
        )

    return {
        "fold": fold_number,
        "user_id": int(
            user_data["user_id"].iloc[0]
        ),
        "model": model_name,
        "candidate_items": candidate_count,
        "relevant_items": relevant_count,
        "expected_hits_at_3": expected_hits,
        "expected_precision_at_3": expected_precision,
        "expected_recall_at_3": expected_recall,
        "expected_ndcg_at_3": expected_ndcg,
        "unique_scores": int(
            user_data[score_column].nunique()
        ),
        "tied_score_groups": int(
            len(tied_groups)
        ),
        "items_in_tied_groups": int(
            tied_groups.sum()
        ),
        "top_score_tie_count": top_score_tie_count,
        **boundary_info,
    }


# ============================================================
# FOLD EVALUATION
# ============================================================

def evaluate_fold(
    fold_number,
    preferences,
    items,
):

    fold_dir = (
        SPLITS_DIR / f"fold_{fold_number}"
    )

    train_path = fold_dir / "train.csv"
    test_path = fold_dir / "test.csv"

    if (
        not train_path.exists()
        or not test_path.exists()
    ):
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

    if train_users != preference_users:
        raise ValueError(
            f"Fold {fold_number}: preference users "
            "do not match train/test users."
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

    # Create every user-catalog candidate combination.
    all_users = pd.DataFrame(
        {"user_id": sorted(train_users)}
    )

    all_items = catalog[["item_id"]].copy()

    all_users["_key"] = 1
    all_items["_key"] = 1

    candidates = all_users.merge(
        all_items,
        on="_key",
        how="inner",
    ).drop(columns="_key")

    # Exclude items rated by the user in training.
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

    candidates = candidates.merge(
        catalog,
        on="item_id",
        how="left",
        validate="many_to_one",
    )

    # Attach held-out test ratings for relevance evaluation.
    candidates = candidates.merge(
        test[["user_id", "item_id", "rating"]],
        on=["user_id", "item_id"],
        how="left",
        validate="one_to_one",
    )

    # Unrated items are treated as non-relevant only
    # for this offline implicit-feedback experiment.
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

    required_metadata = [
        "category",
        "price_min_egp",
        "price_max_egp",
        "budget_min_egp",
        "budget_max_egp",
        "preferred_categories",
        "popularity_count",
    ]

    if candidates[
        required_metadata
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

        for model_name, score_column in MODELS.items():

            result = evaluate_tie_aware_ranking(
                user_data,
                score_column,
                model_name,
                fold_number,
            )

            user_results.append(result)

    print(
        f"Fold {fold_number}: "
        f"users={len(all_users)}, "
        f"candidate_items={len(candidates)}, "
        f"test_ratings={len(test)}"
    )

    return pd.DataFrame(user_results)


# ============================================================
# SUMMARIES
# ============================================================

def build_fold_summary(all_results):

    return (
        all_results.groupby(
            ["fold", "model"],
            sort=True,
        )
        .agg(
            users_evaluated=("user_id", "count"),
            users_with_relevant_items=(
                "relevant_items",
                lambda values: int(
                    values.gt(0).sum()
                ),
            ),
            mean_candidate_items=(
                "candidate_items",
                "mean",
            ),
            expected_precision_at_3=(
                "expected_precision_at_3",
                "mean",
            ),
            expected_recall_at_3=(
                "expected_recall_at_3",
                "mean",
            ),
            expected_ndcg_at_3=(
                "expected_ndcg_at_3",
                "mean",
            ),
            affected_top3_evaluations=(
                "boundary_tie_affects_top3",
                "sum",
            ),
        )
        .reset_index()
    )


def build_overall_summary(all_results):

    weights = load_knowledge_weights()

    category_weight = weights["category_weight"]
    budget_weight = weights["budget_weight"]

    summaries = []

    for model_name, group in all_results.groupby(
        "model",
        sort=True,
    ):

        summaries.append({
            "model": model_name,
            "evaluation": (
                "Final tie-aware catalog-wide ranking"
            ),
            "candidate_strategy": (
                "All catalog items except user's training items"
            ),
            "k": K,
            "relevant_rating_threshold": (
                RELEVANT_RATING_THRESHOLD
            ),
            "category_weight": (
                category_weight
                if model_name == "Knowledge-Based"
                else np.nan
            ),
            "budget_weight": (
                budget_weight
                if model_name == "Knowledge-Based"
                else np.nan
            ),
            "total_user_fold_evaluations": len(group),
            "users_with_relevant_items": int(
                group["relevant_items"].gt(0).sum()
            ),
            "mean_candidate_items": (
                group["candidate_items"].mean()
            ),
            "mean_expected_hits_at_3": (
                group["expected_hits_at_3"].mean()
            ),
            "mean_expected_precision_at_3": (
                group["expected_precision_at_3"].mean()
            ),
            "mean_expected_recall_at_3": (
                group["expected_recall_at_3"].mean()
            ),
            "mean_expected_ndcg_at_3": (
                group["expected_ndcg_at_3"].mean()
            ),
            "mean_unique_scores": (
                group["unique_scores"].mean()
            ),
            "mean_boundary_tie_count": (
                group["boundary_tie_count"].mean()
            ),
            "affected_top3_evaluations": int(
                group["boundary_tie_affects_top3"].sum()
            ),
            "affected_top3_percentage": (
                group["boundary_tie_affects_top3"].mean()
                * 100
            ),
        })

    return pd.DataFrame(summaries)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("FINAL KNOWLEDGE-BASED RANKING EVALUATION")
    print("=" * 75)

    weights = load_knowledge_weights()

    category_weight = weights["category_weight"]
    budget_weight = weights["budget_weight"]

    print(f"K: {K}")
    print(
        f"Relevant rating threshold: "
        f"{RELEVANT_RATING_THRESHOLD}"
    )
    print(
        f"Category weight: {category_weight:.4f}"
    )
    print(
        f"Budget weight: {budget_weight:.4f}"
    )
    print(f"Folds: {N_FOLDS}")
    print(
        f"Configuration: {EXPERIMENT_CONFIG_FILE}"
    )

    items = load_items()
    preferences = load_preferences()

    print(f"\nLoaded menu items: {len(items)}")
    print(
        f"Loaded synthetic preference profiles: "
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

    all_results = pd.concat(
        all_fold_results,
        ignore_index=True,
    )

    fold_summary = build_fold_summary(
        all_results
    )

    overall_summary = build_overall_summary(
        all_results
    )

    REPORTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    user_path = (
        REPORTS_DIR / "final_ranking_per_user.csv"
    )

    fold_path = (
        REPORTS_DIR / "final_ranking_per_fold.csv"
    )

    summary_path = (
        REPORTS_DIR / "final_ranking_summary.csv"
    )

    all_results.to_csv(
        user_path,
        index=False,
    )

    fold_summary.to_csv(
        fold_path,
        index=False,
    )

    overall_summary.to_csv(
        summary_path,
        index=False,
    )

    print("\n" + "=" * 75)
    print("FINAL RESULTS PER FOLD")
    print("=" * 75)

    print(
        fold_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\n" + "=" * 75)
    print("OVERALL FINAL TEST RESULTS")
    print("=" * 75)

    print(
        overall_summary.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}",
        )
    )

    print("\nSaved files:")
    print(user_path.resolve())
    print(fold_path.resolve())
    print(summary_path.resolve())

    print("\nFrozen weights were used without retuning.")
    print("Original validation files were not accessed.")
    print("Original train/test files were not modified.")


if __name__ == "__main__":
    main()
