
import json
from pathlib import Path

import numpy as np
import pandas as pd

from app.database import get_db_connection

from add_hybrid_cf_scores import (
    calculate_item_cf_scores,
    calculate_mf_scores,
)

from test_hybrid_scores import (
    load_knowledge_data,
    calculate_knowledge_score,
)


# ============================================================
# PROJECT CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parents[1]

SPLITS_DIR = ROOT / "datasets" / "splits"
MENU_FILE = ROOT / "datasets" / "raw" / "menu_catalog.csv"

OUTPUT_DIR = ROOT / "reports" / "hybrid_final"

EXPERIMENT_CONFIG_FILE = (
    ROOT / "reports" / "experiment_config.json"
)

N_FOLDS = 5
K = 3
RELEVANT_RATING_THRESHOLD = 4

# These values are loaded from the frozen experiment config.
ITEM_CF_WEIGHT = None
MF_WEIGHT = None
KB_WEIGHT = None
HYBRID_MODEL_NAME = None

REQUIRED_COLUMNS = {
    "user_id",
    "item_id",
    "rating",
}


# ============================================================
# EXPERIMENT CONFIGURATION LOADING
# ============================================================

def load_experiment_configuration():

    global ITEM_CF_WEIGHT
    global MF_WEIGHT
    global KB_WEIGHT
    global HYBRID_MODEL_NAME

    if not EXPERIMENT_CONFIG_FILE.exists():
        raise FileNotFoundError(
            "\nExperiment configuration file is missing:\n"
            f"{EXPERIMENT_CONFIG_FILE}\n"
            "Run the validation-based selection stages first."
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

    hybrid_weights = config.get("hybrid_weights")

    if not isinstance(hybrid_weights, dict):
        raise ValueError(
            "Missing 'hybrid_weights' configuration."
        )

    required_keys = [
        "item_cf_weight",
        "mf_weight",
        "kb_weight",
        "model_name",
    ]

    for key in required_keys:
        if key not in hybrid_weights:
            raise ValueError(
                f"Missing hybrid configuration key: {key}"
            )

    ITEM_CF_WEIGHT = float(
        hybrid_weights["item_cf_weight"]
    )

    MF_WEIGHT = float(
        hybrid_weights["mf_weight"]
    )

    KB_WEIGHT = float(
        hybrid_weights["kb_weight"]
    )

    HYBRID_MODEL_NAME = hybrid_weights["model_name"]

    if not isinstance(HYBRID_MODEL_NAME, str):
        raise ValueError(
            "Hybrid model name must be a string."
        )

    HYBRID_MODEL_NAME = HYBRID_MODEL_NAME.strip()

    if not HYBRID_MODEL_NAME:
        raise ValueError(
            "Hybrid model name cannot be empty."
        )

    weights = np.array(
        [
            ITEM_CF_WEIGHT,
            MF_WEIGHT,
            KB_WEIGHT,
        ],
        dtype=float,
    )

    if not np.isfinite(weights).all():
        raise ValueError(
            "Hybrid weights must be finite numbers."
        )

    if (weights < 0).any():
        raise ValueError(
            "Hybrid weights cannot be negative."
        )

    if not np.isclose(
        weights.sum(),
        1.0,
        atol=1e-9,
    ):
        raise ValueError(
            "Hybrid weights must sum to 1.0. "
            f"Current sum: {weights.sum()}"
        )

    return config


def validate_weight_configuration():

    if any(
        weight is None
        for weight in [
            ITEM_CF_WEIGHT,
            MF_WEIGHT,
            KB_WEIGHT,
        ]
    ):
        raise ValueError(
            "Hybrid weights have not been loaded."
        )

    total = (
        ITEM_CF_WEIGHT
        + MF_WEIGHT
        + KB_WEIGHT
    )

    if not np.isclose(total, 1.0):
        raise ValueError(
            f"Hybrid weights must sum to 1. "
            f"Current sum: {total}"
        )

    if min(
        ITEM_CF_WEIGHT,
        MF_WEIGHT,
        KB_WEIGHT,
    ) < 0:
        raise ValueError(
            "Hybrid weights cannot be negative."
        )

    if not HYBRID_MODEL_NAME:
        raise ValueError(
            "Hybrid model name has not been loaded."
        )


# ============================================================
# VALIDATION
# ============================================================

def validate_ratings_data(data, name, fold_number):

    if set(data.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            f"Unexpected columns in {name}, fold {fold_number}."
        )

    if data.empty:
        raise ValueError(
            f"Empty {name} data in fold {fold_number}."
        )

    if data["user_id"].isna().any():
        raise ValueError(
            f"Missing user IDs in {name}."
        )

    if data["item_id"].isna().any():
        raise ValueError(
            f"Missing item IDs in {name}."
        )

    if not data["rating"].between(1, 5).all():
        raise ValueError(
            f"Ratings outside [1, 5] in {name}."
        )

    if data.duplicated(
        ["user_id", "item_id"]
    ).any():
        raise ValueError(
            f"Duplicate user-item pairs in {name}."
        )


def validate_train_test(train, test, fold_number):

    train_pairs = set(
        zip(
            train["user_id"],
            train["item_id"],
        )
    )

    test_pairs = set(
        zip(
            test["user_id"],
            test["item_id"],
        )
    )

    overlap = train_pairs.intersection(test_pairs)

    if overlap:
        raise ValueError(
            f"Train/test leakage in fold {fold_number}: "
            f"{len(overlap)} overlapping pairs."
        )

    train_users = set(train["user_id"])
    test_users = set(test["user_id"])

    if train_users != test_users:
        raise ValueError(
            f"Train/test users differ in fold {fold_number}."
        )

    if not train_users:
        raise ValueError(
            f"No training users found in fold {fold_number}."
        )


# ============================================================
# MENU AND KNOWLEDGE DATA
# ============================================================

def load_menu_and_knowledge_data():

    if not MENU_FILE.exists():
        raise FileNotFoundError(MENU_FILE)

    menu = pd.read_csv(MENU_FILE)

    if "item_id" not in menu.columns:
        raise ValueError(
            "Menu CSV has no item_id column."
        )

    menu["item_id"] = menu["item_id"].astype(str)

    if menu["item_id"].duplicated().any():
        raise ValueError(
            "Duplicate item IDs in menu CSV."
        )

    database_items, preferences = load_knowledge_data()

    database_items["item_id"] = (
        database_items["item_id"].astype(str)
    )

    if set(menu["item_id"]) != set(
        database_items["item_id"]
    ):
        raise ValueError(
            "Menu CSV and database item IDs do not match."
        )

    if preferences["user_id"].duplicated().any():
        raise ValueError(
            "Duplicate preference profiles."
        )

    if preferences.empty:
        raise ValueError(
            "No synthetic preference profiles found."
        )

    return menu, database_items, preferences


# ============================================================
# CANDIDATE GENERATION AND KNOWLEDGE-BASED SCORING
# ============================================================

def build_candidates(
    train,
    menu,
    database_items,
    preferences,
    fold_number,
):

    all_items = set(menu["item_id"])

    preference_lookup = (
        preferences.set_index("user_id")
    )

    item_lookup = (
        database_items.set_index("item_id")
    )

    train_users = sorted(
        train["user_id"].unique()
    )

    missing_preferences = (
        set(train_users)
        - set(preference_lookup.index)
    )

    if missing_preferences:
        raise ValueError(
            f"Missing preference profiles for "
            f"{len(missing_preferences)} users."
        )

    popularity = (
        train.groupby("item_id")
        .size()
        .to_dict()
    )

    records = []

    for user_id in train_users:

        user_history = train[
            train["user_id"] == user_id
        ]

        seen_items = set(
            user_history["item_id"]
        )

        candidate_items = sorted(
            all_items - seen_items
        )

        preference = preference_lookup.loc[user_id]

        for item_id in candidate_items:

            if item_id not in item_lookup.index:
                raise ValueError(
                    f"Missing database item {item_id}."
                )

            item = item_lookup.loc[item_id]

            knowledge_score = calculate_knowledge_score(
                item,
                preference,
            )

            records.append(
                {
                    "fold": fold_number,
                    "user_id": user_id,
                    "item_id": item_id,
                    "knowledge_score": float(
                        knowledge_score
                    ),
                    "popularity_score": float(
                        popularity.get(item_id, 0)
                    ),
                }
            )

    candidates = pd.DataFrame(records)

    if candidates.empty:
        raise ValueError(
            f"No candidates generated for fold {fold_number}."
        )

    if candidates.duplicated(
        ["user_id", "item_id"]
    ).any():
        raise ValueError(
            f"Duplicate candidates in fold {fold_number}."
        )

    if set(candidates["user_id"]) != set(train_users):
        raise ValueError(
            "Candidate users do not match training users."
        )

    return candidates


# ============================================================
# SCORE NORMALIZATION
# ============================================================

def normalize_component_scores(
    candidates,
    fold_number,
):

    score_columns = [
        "item_cf_score",
        "mf_score",
        "knowledge_score",
    ]

    for column in score_columns:

        candidates[column] = pd.to_numeric(
            candidates[column],
            errors="raise",
        )

        values = candidates[column].to_numpy(
            dtype=float
        )

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values in {column}, "
                f"fold {fold_number}."
            )

        if column in [
            "item_cf_score",
            "mf_score",
        ]:
            if (values < 1).any() or (values > 5).any():
                raise ValueError(
                    f"{column} outside [1, 5]."
                )

        else:
            if (values < 0).any() or (values > 1).any():
                raise ValueError(
                    "Knowledge scores outside [0, 1]."
                )

        rank_column = f"{column}_rank"

        candidates[rank_column] = (
            candidates.groupby("user_id")[column]
            .rank(
                method="average",
                pct=True,
            )
        )

        if not np.isfinite(
            candidates[rank_column].to_numpy(
                dtype=float
            )
        ).all():
            raise ValueError(
                f"Invalid percentile ranks in {rank_column}."
            )

    return candidates


# ============================================================
# FINAL HYBRID SCORING
# ============================================================

def calculate_final_hybrid_score(candidates):

    validate_weight_configuration()

    candidates["hybrid_score"] = (
        ITEM_CF_WEIGHT
        * candidates["item_cf_score_rank"]
        +
        MF_WEIGHT
        * candidates["mf_score_rank"]
        +
        KB_WEIGHT
        * candidates["knowledge_score_rank"]
    )

    values = candidates["hybrid_score"].to_numpy(
        dtype=float
    )

    if not np.isfinite(values).all():
        raise ValueError(
            "Non-finite hybrid scores detected."
        )

    if (values < 0).any() or (values > 1).any():
        raise ValueError(
            "Hybrid scores outside [0, 1]."
        )

    return candidates


# ============================================================
# TEST LABEL ATTACHMENT
# ============================================================

def attach_test_labels(
    candidates,
    test,
    fold_number,
):

    test_labels = test[
        ["user_id", "item_id", "rating"]
    ].copy()

    test_labels["item_id"] = (
        test_labels["item_id"].astype(str)
    )

    candidate_pairs = set(
        zip(
            candidates["user_id"],
            candidates["item_id"],
        )
    )

    test_pairs = set(
        zip(
            test_labels["user_id"],
            test_labels["item_id"],
        )
    )

    missing_test_items = test_pairs - candidate_pairs

    if missing_test_items:
        raise ValueError(
            f"{len(missing_test_items)} test items are "
            f"missing from candidates in fold {fold_number}."
        )

    if test_labels.duplicated(
        ["user_id", "item_id"]
    ).any():
        raise ValueError(
            "Duplicate test labels."
        )

    result = candidates.merge(
        test_labels,
        on=["user_id", "item_id"],
        how="left",
        validate="one_to_one",
    )

    # Unrated catalog items are treated as non-relevant
    # for this offline evaluation protocol.
    result["is_relevant"] = (
        result["rating"].notna()
        &
        (
            result["rating"]
            >= RELEVANT_RATING_THRESHOLD
        )
    )

    return result


# ============================================================
# TIE-AWARE RANKING METRICS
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


def expected_hits_at_k(user_data):

    ranked = user_data.sort_values(
        "hybrid_score",
        ascending=False,
        kind="mergesort",
    )

    expected_hits = 0.0
    current_position = 0

    for score, group in ranked.groupby(
        "hybrid_score",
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

        expected_hits += (
            selected_positions
            * relevant_in_group
            / group_size
        )

        current_position += group_size

    return float(expected_hits)


def expected_dcg_at_k(user_data):

    ranked = user_data.sort_values(
        "hybrid_score",
        ascending=False,
        kind="mergesort",
    )

    expected_dcg = 0.0
    current_position = 0

    for score, group in ranked.groupby(
        "hybrid_score",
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

        expected_relevance = (
            relevant_in_group / group_size
        )

        positions = np.arange(
            current_position + 2,
            current_position + selected_positions + 2,
        )

        discounts = 1.0 / np.log2(positions)

        expected_dcg += (
            expected_relevance
            * discounts.sum()
        )

        current_position += group_size

    return float(expected_dcg)


def evaluate_one_user(user_data, fold_number):

    candidate_count = len(user_data)

    if candidate_count < K:
        raise ValueError(
            f"User has fewer than {K} candidates."
        )

    relevant_count = int(
        user_data["is_relevant"].sum()
    )

    expected_hits = expected_hits_at_k(
        user_data
    )

    precision = expected_hits / K

    if relevant_count > 0:

        recall = (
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

        expected_dcg = expected_dcg_at_k(
            user_data
        )

        ndcg = (
            expected_dcg / ideal_dcg
            if ideal_dcg > 0
            else 0.0
        )

    else:

        recall = np.nan
        ndcg = np.nan

    return {
        "fold": fold_number,
        "user_id": int(
            user_data["user_id"].iloc[0]
        ),
        "model": HYBRID_MODEL_NAME,
        "candidate_items": candidate_count,
        "relevant_items": relevant_count,
        "expected_hits_at_3": expected_hits,
        "expected_precision_at_3": precision,
        "expected_recall_at_3": recall,
        "expected_ndcg_at_3": ndcg,
        "unique_hybrid_scores": int(
            user_data["hybrid_score"].nunique()
        ),
    }


# ============================================================
# FOLD EVALUATION
# ============================================================

def evaluate_fold(
    fold_number,
    menu,
    database_items,
    preferences,
):

    print("\n" + "=" * 70)
    print(
        f"PROCESSING FINAL TEST - FOLD {fold_number}"
    )
    print("=" * 70)

    fold_dir = (
        SPLITS_DIR / f"fold_{fold_number}"
    )

    train_file = fold_dir / "train.csv"
    test_file = fold_dir / "test.csv"

    if not train_file.exists():
        raise FileNotFoundError(train_file)

    if not test_file.exists():
        raise FileNotFoundError(test_file)

    # --------------------------------------------------------
    # STEP 1: Load training data only.
    # --------------------------------------------------------

    train = pd.read_csv(train_file)

    train["item_id"] = (
        train["item_id"].astype(str)
    )

    validate_ratings_data(
        train,
        "train",
        fold_number,
    )

    expected_users = train["user_id"].nunique()

    if expected_users == 0:
        raise ValueError(
            f"No training users in fold {fold_number}."
        )

    print(f"Training ratings: {len(train)}")
    print(f"Training users: {expected_users}")

    # --------------------------------------------------------
    # STEP 2: Generate catalog candidates.
    # No test ratings are used here.
    # --------------------------------------------------------

    candidates = build_candidates(
        train=train,
        menu=menu,
        database_items=database_items,
        preferences=preferences,
        fold_number=fold_number,
    )

    print(
        f"Candidate rows: {len(candidates)}"
    )

    print(
        "Average candidates per user: "
        f"{len(candidates) / candidates['user_id'].nunique():.2f}"
    )

    # --------------------------------------------------------
    # STEP 3: Train Item-Based CF on original train.
    # --------------------------------------------------------

    item_scores, item_fallbacks = (
        calculate_item_cf_scores(
            train,
            candidates,
        )
    )

    candidates["item_cf_score"] = item_scores

    print(
        f"Item-Based CF fallbacks: {item_fallbacks}"
    )

    # --------------------------------------------------------
    # STEP 4: Train Matrix Factorization on original train.
    # --------------------------------------------------------

    mf_scores, mf_fallbacks = (
        calculate_mf_scores(
            train,
            candidates,
            fold_number,
        )
    )

    candidates["mf_score"] = mf_scores

    print(
        f"Matrix Factorization fallbacks: {mf_fallbacks}"
    )

    # --------------------------------------------------------
    # STEP 5: Normalize scores and build frozen hybrid.
    # --------------------------------------------------------

    candidates = normalize_component_scores(
        candidates,
        fold_number,
    )

    candidates = calculate_final_hybrid_score(
        candidates
    )

    # Test labels have not been read or used yet.

    print("\nFrozen hybrid weights:")
    print(
        f"Item-Based CF: {ITEM_CF_WEIGHT:.4f}"
    )
    print(
        f"Matrix Factorization: {MF_WEIGHT:.4f}"
    )
    print(
        f"Knowledge-Based: {KB_WEIGHT:.4f}"
    )

    # --------------------------------------------------------
    # STEP 6: Load test labels only after scoring.
    # --------------------------------------------------------

    test = pd.read_csv(test_file)

    test["item_id"] = (
        test["item_id"].astype(str)
    )

    validate_ratings_data(
        test,
        "test",
        fold_number,
    )

    validate_train_test(
        train,
        test,
        fold_number,
    )

    print(f"\nTest ratings: {len(test)}")

    candidates = attach_test_labels(
        candidates,
        test,
        fold_number,
    )

    # --------------------------------------------------------
    # STEP 7: Evaluate each user.
    # --------------------------------------------------------

    user_results = []

    for user_id, user_data in candidates.groupby(
        "user_id",
        sort=True,
    ):

        user_results.append(
            evaluate_one_user(
                user_data,
                fold_number,
            )
        )

    per_user = pd.DataFrame(user_results)

    evaluated_users = set(
        per_user["user_id"]
    )

    training_users = set(
        train["user_id"].unique()
    )

    if len(per_user) != expected_users:
        raise ValueError(
            f"Expected {expected_users} user evaluations "
            f"in fold {fold_number}, got {len(per_user)}."
        )

    if per_user["user_id"].nunique() != expected_users:
        raise ValueError(
            "Duplicate or missing user evaluations."
        )

    if evaluated_users != training_users:
        raise ValueError(
            f"Evaluated users do not match training users "
            f"in fold {fold_number}."
        )

    relevant_users = int(
        per_user["relevant_items"].gt(0).sum()
    )

    fold_summary = {
        "fold": fold_number,
        "model": HYBRID_MODEL_NAME,
        "users_evaluated": len(per_user),
        "evaluations_with_relevant_items": relevant_users,
        "mean_candidate_items": float(
            per_user["candidate_items"].mean()
        ),
        "mean_precision_at_3": float(
            per_user["expected_precision_at_3"].mean()
        ),
        "mean_recall_at_3": float(
            per_user["expected_recall_at_3"].mean()
        ),
        "mean_ndcg_at_3": float(
            per_user["expected_ndcg_at_3"].mean()
        ),
    }

    # --------------------------------------------------------
    # STEP 8: Save audit and evaluation files.
    # --------------------------------------------------------

    per_user_file = (
        OUTPUT_DIR
        / f"hybrid_final_per_user_fold_{fold_number}.csv"
    )

    candidates_file = (
        OUTPUT_DIR
        / f"hybrid_final_candidates_fold_{fold_number}.csv"
    )

    per_user.to_csv(
        per_user_file,
        index=False,
    )

    candidates.to_csv(
        candidates_file,
        index=False,
    )

    print("\nFold results:")
    print(
        f"Precision@3: "
        f"{fold_summary['mean_precision_at_3']:.6f}"
    )
    print(
        f"Recall@3: "
        f"{fold_summary['mean_recall_at_3']:.6f}"
    )
    print(
        f"NDCG@3: "
        f"{fold_summary['mean_ndcg_at_3']:.6f}"
    )
    print(
        f"Users with relevant items: "
        f"{relevant_users}/{len(per_user)}"
    )

    return per_user, fold_summary


# ============================================================
# OVERALL SUMMARY
# ============================================================

def build_overall_summary(
    per_user_all,
    fold_summary,
):

    overall = {
        "model": HYBRID_MODEL_NAME,
        "folds": N_FOLDS,
        "total_user_fold_evaluations": len(per_user_all),
        "evaluations_with_relevant_items": int(
            per_user_all["relevant_items"].gt(0).sum()
        ),
        "mean_precision_at_3": float(
            per_user_all["expected_precision_at_3"].mean()
        ),
        "mean_recall_at_3": float(
            per_user_all["expected_recall_at_3"].mean()
        ),
        "mean_ndcg_at_3": float(
            per_user_all["expected_ndcg_at_3"].mean()
        ),
        "fold_mean_ndcg": float(
            fold_summary["mean_ndcg_at_3"].mean()
        ),
        "fold_std_ndcg": float(
            fold_summary["mean_ndcg_at_3"].std(ddof=1)
        ),
    }

    return pd.DataFrame([overall])


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 70)
    print("GUSTEAUBOT FINAL HYBRID TEST EVALUATION")
    print("=" * 70)

    print("\nLoading frozen experiment configuration...")

    load_experiment_configuration()

    validate_weight_configuration()

    print("\nFrozen configuration:")
    print(f"Model: {HYBRID_MODEL_NAME}")
    print(
        f"Item-Based CF = {ITEM_CF_WEIGHT:.4f}"
    )
    print(
        f"Matrix Factorization = {MF_WEIGHT:.4f}"
    )
    print(
        f"Knowledge-Based = {KB_WEIGHT:.4f}"
    )
    print(f"Ranking cutoff K = {K}")
    print(
        f"Relevant rating threshold = "
        f"{RELEVANT_RATING_THRESHOLD}"
    )

    print(
        f"Configuration file: {EXPERIMENT_CONFIG_FILE}"
    )

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\nLoading menu and knowledge data...")

    menu, database_items, preferences = (
        load_menu_and_knowledge_data()
    )

    print(f"Menu items: {len(menu)}")

    print(
        f"Synthetic preference profiles: "
        f"{len(preferences)}"
    )

    all_user_results = []
    all_fold_summaries = []

    for fold_number in range(1, N_FOLDS + 1):

        per_user, fold_summary = evaluate_fold(
            fold_number=fold_number,
            menu=menu,
            database_items=database_items,
            preferences=preferences,
        )

        all_user_results.append(per_user)
        all_fold_summaries.append(fold_summary)

    per_user_all = pd.concat(
        all_user_results,
        ignore_index=True,
    )

    fold_summary = pd.DataFrame(
        all_fold_summaries
    )

    if len(fold_summary) != N_FOLDS:
        raise ValueError(
            f"Expected {N_FOLDS} fold summaries, "
            f"got {len(fold_summary)}."
        )

    expected_users_per_fold = int(
        fold_summary["users_evaluated"].iloc[0]
    )

    if expected_users_per_fold == 0:
        raise ValueError(
            "No users were evaluated."
        )

    if not (
        fold_summary["users_evaluated"]
        == expected_users_per_fold
    ).all():
        raise ValueError(
            "The number of evaluated users differs between folds."
        )

    expected_total_evaluations = (
        expected_users_per_fold * N_FOLDS
    )

    if len(per_user_all) != expected_total_evaluations:
        raise ValueError(
            f"Expected {expected_total_evaluations} "
            f"user-fold evaluations, got {len(per_user_all)}."
        )

    if per_user_all.duplicated(
        ["fold", "user_id"]
    ).any():
        raise ValueError(
            "Duplicate user-fold evaluations."
        )

    fold_user_sets = [
        set(
            per_user_all.loc[
                per_user_all["fold"] == fold_number,
                "user_id",
            ]
        )
        for fold_number in range(1, N_FOLDS + 1)
    ]

    first_fold_users = fold_user_sets[0]

    for fold_number, users in enumerate(
        fold_user_sets[1:],
        start=2,
    ):
        if users != first_fold_users:
            raise ValueError(
                f"Evaluated user set differs in fold {fold_number}."
            )

    overall_summary = build_overall_summary(
        per_user_all,
        fold_summary,
    )

    # --------------------------------------------------------
    # Save final reports.
    # --------------------------------------------------------

    per_user_all.to_csv(
        OUTPUT_DIR / "hybrid_final_per_user.csv",
        index=False,
    )

    fold_summary.to_csv(
        OUTPUT_DIR / "hybrid_final_per_fold.csv",
        index=False,
    )

    overall_summary.to_csv(
        OUTPUT_DIR / "hybrid_final_summary.csv",
        index=False,
    )

    print("\n" + "=" * 70)
    print("FINAL TEST RESULTS BY FOLD")
    print("=" * 70)

    print(
        fold_summary.to_string(index=False)
    )

    print("\n" + "=" * 70)
    print("OVERALL FINAL TEST RESULTS")
    print("=" * 70)

    print(
        overall_summary.to_string(index=False)
    )

    print("\nSaved reports:")
    print(
        OUTPUT_DIR / "hybrid_final_per_user.csv"
    )
    print(
        OUTPUT_DIR / "hybrid_final_per_fold.csv"
    )
    print(
        OUTPUT_DIR / "hybrid_final_summary.csv"
    )

    print("\n" + "=" * 70)
    print("FINAL HYBRID TEST EVALUATION COMPLETED")
    print("=" * 70)

    print(
        "Training used original train.csv files only."
    )
    print(
        "Test ratings were used only for final evaluation."
    )
    print(
        "Validation files were not accessed."
    )
    print(
        "Original train/test files were not modified."
    )


if __name__ == "__main__":
    main()
