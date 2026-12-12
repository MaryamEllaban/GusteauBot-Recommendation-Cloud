
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.database import get_db_connection
from evaluate_hybrid import (
    N_FOLDS,
    WEIGHT_TUNING_DIR,
    OUTPUT_DIR,
    load_content_similarity,
    load_validation_fold,
    validate_fold_items,
)


# ============================================================
# EXPERIMENT CONFIGURATION
# ============================================================

ROOT_DIR = Path(__file__).resolve().parent.parent

EXPERIMENT_CONFIG_FILE = (
    ROOT_DIR
    / "reports"
    / "experiment_config.json"
)

_KNOWLEDGE_WEIGHTS_CACHE = None


def load_knowledge_weights():

    global _KNOWLEDGE_WEIGHTS_CACHE

    if _KNOWLEDGE_WEIGHTS_CACHE is not None:
        return _KNOWLEDGE_WEIGHTS_CACHE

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

    knowledge_weights = config.get("knowledge_weights")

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

    _KNOWLEDGE_WEIGHTS_CACHE = {
        "category_weight": category_weight,
        "budget_weight": budget_weight,
    }

    return _KNOWLEDGE_WEIGHTS_CACHE


# ============================================================
# DATABASE DATA
# ============================================================

def load_knowledge_data():

    query_items = """
        SELECT
            item_id,
            category,
            price_min_egp,
            price_max_egp
        FROM menu_items
        ORDER BY item_id;
    """

    query_preferences = """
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

        with connection.cursor() as cursor:

            cursor.execute(query_items)
            item_rows = cursor.fetchall()

            item_columns = [
                description.name
                for description in cursor.description
            ]

            cursor.execute(query_preferences)
            preference_rows = cursor.fetchall()

            preference_columns = [
                description.name
                for description in cursor.description
            ]

    items = pd.DataFrame(
        item_rows,
        columns=item_columns,
    )

    preferences = pd.DataFrame(
        preference_rows,
        columns=preference_columns,
    )

    if items.empty:
        raise ValueError(
            "No menu items found in the database."
        )

    if preferences.empty:
        raise ValueError(
            "No synthetic preference profiles found."
        )

    items["item_id"] = items["item_id"].astype(str)

    if items["item_id"].duplicated().any():
        raise ValueError(
            "Duplicate item IDs in database."
        )

    if items[
        ["price_min_egp", "price_max_egp"]
    ].isna().any().any():
        raise ValueError(
            "Missing menu prices in database."
        )

    if preferences["user_id"].duplicated().any():
        raise ValueError(
            "Duplicate user preference profiles."
        )

    if preferences[
        ["budget_min_egp", "budget_max_egp"]
    ].isna().any().any():
        raise ValueError(
            "Missing user budget preferences."
        )

    return items, preferences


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


def calculate_knowledge_score(
    item,
    preference,
    category_weight=None,
    budget_weight=None,
):

    if (
        category_weight is None
        or budget_weight is None
    ):
        weights = load_knowledge_weights()

        category_weight = weights["category_weight"]
        budget_weight = weights["budget_weight"]

    preferred_categories = (
        preference["preferred_categories"] or []
    )

    category_score = (
        1.0
        if item["category"] in preferred_categories
        else 0.0
    )

    budget_score = calculate_budget_score(
        float(item["price_min_egp"]),
        float(item["price_max_egp"]),
        float(preference["budget_min_egp"]),
        float(preference["budget_max_egp"]),
    )

    return (
        category_weight * category_score
        + budget_weight * budget_score
    )


# ============================================================
# CONTENT-BASED PREDICTION
# ============================================================

def predict_content_score(
    target_item_id,
    history,
    content_similarity,
    item_index,
    global_mean,
):

    target_index = item_index[target_item_id]

    if history.empty:
        return float(global_mean)

    history_indices = np.array(
        [
            item_index[item_id]
            for item_id in history["item_id"]
        ],
        dtype=int,
    )

    weights = content_similarity[
        target_index,
        history_indices,
    ]

    positive_mask = weights > 0

    if not positive_mask.any():
        return float(global_mean)

    weights = weights[positive_mask]

    history_ratings = history.loc[
        positive_mask,
        "rating",
    ].to_numpy(dtype=float)

    prediction = (
        global_mean
        + np.sum(
            weights * (history_ratings - global_mean)
        ) / weights.sum()
    )

    return float(np.clip(prediction, 1.0, 5.0))


# ============================================================
# CANDIDATE GENERATION
# ============================================================

def build_candidates(
    train,
    validation,
    menu,
    database_items,
    preferences,
    content_similarity,
    item_index,
    fold_number,
    category_weight,
    budget_weight,
):

    all_items = set(
        menu["item_id"].astype(str)
    )

    train = train.copy()
    validation = validation.copy()

    train["item_id"] = train["item_id"].astype(str)
    validation["item_id"] = validation["item_id"].astype(str)

    train_users = sorted(
        train["user_id"].unique()
    )

    preference_lookup = preferences.set_index(
        "user_id"
    )

    missing_preferences = (
        set(train_users)
        - set(preference_lookup.index)
    )

    if missing_preferences:
        raise ValueError(
            f"Missing preference profiles for "
            f"{len(missing_preferences)} training users."
        )

    item_lookup = database_items.set_index(
        "item_id"
    )

    popularity = (
        train.groupby("item_id")
        .size()
        .to_dict()
    )

    global_mean = float(
        train["rating"].mean()
    )

    records = []

    for user_id in train_users:

        user_history = train[
            train["user_id"] == user_id
        ][["item_id", "rating"]].copy()

        seen_items = set(
            user_history["item_id"]
        )

        candidate_items = sorted(
            all_items - seen_items
        )

        preference = preference_lookup.loc[
            user_id
        ]

        for item_id in candidate_items:

            if item_id not in item_lookup.index:
                raise ValueError(
                    f"Item {item_id} missing from database."
                )

            item = item_lookup.loc[item_id]

            content_score = predict_content_score(
                target_item_id=item_id,
                history=user_history,
                content_similarity=content_similarity,
                item_index=item_index,
                global_mean=global_mean,
            )

            knowledge_score = calculate_knowledge_score(
                item,
                preference,
                category_weight=category_weight,
                budget_weight=budget_weight,
            )

            popularity_score = float(
                popularity.get(item_id, 0)
            )

            records.append(
                {
                    "fold": fold_number,
                    "user_id": user_id,
                    "item_id": item_id,
                    "content_score": content_score,
                    "knowledge_score": knowledge_score,
                    "popularity_score": popularity_score,
                }
            )

    candidates = pd.DataFrame(records)

    if candidates.empty:
        raise ValueError(
            f"No candidate items generated for fold {fold_number}."
        )

    score_columns = [
        "content_score",
        "knowledge_score",
        "popularity_score",
    ]

    for column in score_columns:

        candidates[column] = pd.to_numeric(
            candidates[column],
            errors="raise",
        )

        if not np.isfinite(
            candidates[column].to_numpy()
        ).all():
            raise ValueError(
                f"Non-finite values in {column}"
            )

        candidates[f"{column}_rank"] = (
            candidates.groupby("user_id")[column]
            .rank(method="average", pct=True)
        )

    return candidates


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("HYBRID COMPONENT SCORE GENERATION")
    print("=" * 65)

    print("\nLoading selected knowledge weights...")

    knowledge_weights = load_knowledge_weights()

    category_weight = knowledge_weights[
        "category_weight"
    ]

    budget_weight = knowledge_weights[
        "budget_weight"
    ]

    print(
        f"Category weight: {category_weight:.4f}"
    )

    print(
        f"Budget weight: {budget_weight:.4f}"
    )

    print(
        f"Configuration: {EXPERIMENT_CONFIG_FILE}"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading content similarity...")

    menu, content_similarity, item_index = (
        load_content_similarity()
    )

    print("\nLoading database knowledge data...")

    database_items, preferences = load_knowledge_data()

    if set(menu["item_id"].astype(str)) != set(
        database_items["item_id"]
    ):
        raise ValueError(
            "CSV menu and database menu item IDs differ."
        )

    print(
        f"Database menu items: {len(database_items)}"
    )

    print(
        f"Synthetic preference profiles: {len(preferences)}"
    )

    total_candidates = 0
    fold_user_counts = []

    for fold_number in range(1, N_FOLDS + 1):

        print(
            f"\nProcessing Fold {fold_number}..."
        )

        train, validation = load_validation_fold(
            fold_number
        )

        validate_fold_items(
            train,
            validation,
            menu,
            fold_number,
        )

        candidates = build_candidates(
            train=train,
            validation=validation,
            menu=menu,
            database_items=database_items,
            preferences=preferences,
            content_similarity=content_similarity,
            item_index=item_index,
            fold_number=fold_number,
            category_weight=category_weight,
            budget_weight=budget_weight,
        )

        output_file = (
            OUTPUT_DIR
            / f"component_scores_fold_{fold_number}.csv"
        )

        candidates.to_csv(
            output_file,
            index=False,
        )

        total_candidates += len(candidates)

        fold_users = candidates["user_id"].nunique()

        fold_user_counts.append(fold_users)

        print(
            f"Users: {fold_users}"
        )

        print(
            f"Candidate rows: {len(candidates)}"
        )

        print(
            "Average candidates per user: "
            f"{len(candidates) / fold_users:.2f}"
        )

        print("\nRaw score ranges:")

        for column in [
            "content_score",
            "knowledge_score",
            "popularity_score",
        ]:
            print(
                f"{column}: "
                f"min={candidates[column].min():.4f}, "
                f"max={candidates[column].max():.4f}, "
                f"mean={candidates[column].mean():.4f}"
            )

        print("\nNormalized percentile ranges:")

        for column in [
            "content_score_rank",
            "knowledge_score_rank",
            "popularity_score_rank",
        ]:
            print(
                f"{column}: "
                f"min={candidates[column].min():.4f}, "
                f"max={candidates[column].max():.4f}, "
                f"mean={candidates[column].mean():.4f}"
            )

        print(
            f"Saved: {output_file}"
        )

    if len(set(fold_user_counts)) != 1:
        raise ValueError(
            "Different user counts detected across validation folds: "
            f"{fold_user_counts}"
        )

    print("\n" + "=" * 65)
    print("COMPONENT SCORE GENERATION COMPLETED")
    print("=" * 65)

    print(
        f"Users per fold: {fold_user_counts[0]}"
    )

    print(
        f"Total candidate rows: {total_candidates}"
    )

    print(
        "Validation labels were not used to calculate scores."
    )

    print(
        "Original test files were not accessed."
    )


if __name__ == "__main__":
    main()
