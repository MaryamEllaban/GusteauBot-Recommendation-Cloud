from __future__ import annotations

from typing import Any
import pickle
from pathlib import Path

import numpy as np
import pandas as pd

from app.database import get_db_connection


# ============================================================
# RECOMMENDATION CONFIGURATION
# ============================================================

ITEM_CF_WEIGHT = 0.20
MF_WEIGHT = 0.20
KB_WEIGHT = 0.60

CATEGORY_WEIGHT = 0.60
BUDGET_WEIGHT = 0.40

MIN_COMMON_USERS = 2
SHRINKAGE = 10.0

N_FACTORS = 20
EPOCHS = 50
LEARNING_RATE = 0.01
REGULARIZATION = 0.02
RANDOM_SEED = 20261210

_MODEL_CACHE: dict[str, Any] | None = None

MODEL_ARTIFACT_PATH = (
    Path(__file__).resolve().parents[1]
    / "models"
    / "production_model.pkl"
)


# ============================================================
# DATABASE ACCESS
# ============================================================

def load_recommendation_data():
    """
    Load ratings, menu items, and user preferences
    from the live PostgreSQL database.
    """

    with get_db_connection() as connection:
        with connection.cursor() as cursor:

            cursor.execute(
                """
                SELECT user_id, item_id, rating, updated_at
                FROM ratings
                ORDER BY user_id, item_id;
                """
            )

            ratings_rows = cursor.fetchall()

            cursor.execute(
                """
                SELECT
                    item_id,
                    name_en,
                    name_ar,
                    category,
                    price_egp,
                    price_min_egp,
                    price_max_egp,
                    description
                FROM menu_items
                ORDER BY item_id;
                """
            )

            menu_rows = cursor.fetchall()

            cursor.execute(
                """
                SELECT
                    user_id,
                    budget_min_egp,
                    budget_max_egp,
                    preferred_categories,
                    dietary_preferences,
                    preferred_language
                FROM user_preferences;
                """
            )

            preference_rows = cursor.fetchall()

    ratings = pd.DataFrame(
        ratings_rows,
        columns=[
            "user_id",
            "item_id",
            "rating",
            "updated_at",
        ],
    )

    menu = pd.DataFrame(
        menu_rows,
        columns=[
            "item_id",
            "name_en",
            "name_ar",
            "category",
            "price_egp",
            "price_min_egp",
            "price_max_egp",
            "description",
        ],
    )

    preferences = {
        row[0]: {
            "budget_min_egp": row[1],
            "budget_max_egp": row[2],
            "preferred_categories": row[3] or [],
            "dietary_preferences": row[4] or [],
            "preferred_language": row[5] or "en",
        }
        for row in preference_rows
    }

    if ratings.empty:
        raise ValueError(
            "No ratings are available to build recommendations."
        )

    if menu.empty:
        raise ValueError("The menu database is empty.")

    ratings["item_id"] = ratings["item_id"].astype(str)
    menu["item_id"] = menu["item_id"].astype(str)
    ratings["rating"] = ratings["rating"].astype(float)

    if ratings.duplicated(["user_id", "item_id"]).any():
        raise ValueError("Duplicate user-item ratings detected.")

    if not ratings["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    return ratings, menu, preferences


# ============================================================
# ITEM-BASED COLLABORATIVE FILTERING
# ============================================================

def calculate_item_similarities(
    ratings: pd.DataFrame,
):
    """
    Adjusted cosine similarity.

    Each user's ratings are centered around their own mean.
    Similarities are shrunk using the original experiment setting.
    """

    matrix = ratings.pivot(
        index="user_id",
        columns="item_id",
        values="rating",
    )

    user_means = ratings.groupby("user_id")["rating"].mean()

    centered = matrix.sub(user_means, axis=0)

    item_ids = matrix.columns.tolist()
    item_count = len(item_ids)

    similarities = np.zeros(
        (item_count, item_count),
        dtype=float,
    )

    for i in range(item_count):
        similarities[i, i] = 1.0

        for j in range(i + 1, item_count):

            ratings_a = centered.iloc[:, i]
            ratings_b = centered.iloc[:, j]

            common_mask = (
                ratings_a.notna() & ratings_b.notna()
            )

            common_count = int(common_mask.sum())

            if common_count < MIN_COMMON_USERS:
                continue

            values_a = ratings_a[common_mask].to_numpy(
                dtype=float
            )

            values_b = ratings_b[common_mask].to_numpy(
                dtype=float
            )

            denominator = (
                np.linalg.norm(values_a)
                * np.linalg.norm(values_b)
            )

            if denominator <= 1e-12:
                continue

            similarity = float(
                np.dot(values_a, values_b) / denominator
            )

            similarity *= (
                common_count / (common_count + SHRINKAGE)
            )

            similarities[i, j] = similarity
            similarities[j, i] = similarity

    item_index = {
        item_id: index
        for index, item_id in enumerate(item_ids)
    }

    user_histories = {
        user_id: group.set_index("item_id")["rating"].to_dict()
        for user_id, group in ratings.groupby("user_id")
    }

    return (
        user_means,
        similarities,
        item_index,
        user_histories,
    )


def predict_item_cf(
    user_id: int,
    item_id: str,
    model: dict[str, Any],
) -> float:

    global_mean = model["global_mean"]

    history = model["user_histories"].get(user_id, {})

    if not history or user_id not in model["user_means"].index:
        return global_mean

    item_index = model["item_index"]

    if item_id not in item_index:
        return global_mean

    user_mean = float(model["user_means"].loc[user_id])

    target_index = item_index[item_id]

    weighted_deviations = 0.0
    similarity_sum = 0.0

    for history_item, history_rating in history.items():

        if history_item not in item_index:
            continue

        history_index = item_index[history_item]

        similarity = float(
            model["similarities"][
                target_index,
                history_index,
            ]
        )

        if similarity <= 0:
            continue

        weighted_deviations += similarity * (
            float(history_rating) - user_mean
        )

        similarity_sum += similarity

    if similarity_sum > 1e-12:
        prediction = user_mean + (
            weighted_deviations / similarity_sum
        )
    else:
        prediction = user_mean

    return float(np.clip(prediction, 1, 5))


# ============================================================
# MATRIX FACTORIZATION
# ============================================================

def train_matrix_factorization(
    ratings: pd.DataFrame,
) -> dict[str, Any]:

    users = sorted(ratings["user_id"].unique().tolist())
    items = sorted(ratings["item_id"].unique().tolist())

    user_index = {
        user_id: index
        for index, user_id in enumerate(users)
    }

    item_index = {
        item_id: index
        for index, item_id in enumerate(items)
    }

    user_count = len(users)
    item_count = len(items)

    global_mean = float(ratings["rating"].mean())

    rng = np.random.default_rng(RANDOM_SEED)

    user_factors = rng.normal(
        0,
        0.1,
        size=(user_count, N_FACTORS),
    )

    item_factors = rng.normal(
        0,
        0.1,
        size=(item_count, N_FACTORS),
    )

    user_biases = np.zeros(user_count, dtype=float)
    item_biases = np.zeros(item_count, dtype=float)

    ordered = ratings.sort_values(
        ["user_id", "item_id"]
    )

    user_ids = ordered["user_id"].to_numpy()
    item_ids = ordered["item_id"].to_numpy()
    actual_ratings = ordered["rating"].to_numpy(dtype=float)

    user_indices = np.array(
        [user_index[value] for value in user_ids]
    )

    item_indices = np.array(
        [item_index[value] for value in item_ids]
    )

    order = np.arange(len(ordered))

    for _ in range(EPOCHS):

        rng.shuffle(order)

        for position in order:

            u = user_indices[position]
            i = item_indices[position]
            actual = actual_ratings[position]

            prediction = (
                global_mean
                + user_biases[u]
                + item_biases[i]
                + np.dot(user_factors[u], item_factors[i])
            )

            error = actual - prediction

            old_user_factors = user_factors[u].copy()
            old_item_factors = item_factors[i].copy()

            user_biases[u] += LEARNING_RATE * (
                error - REGULARIZATION * user_biases[u]
            )

            item_biases[i] += LEARNING_RATE * (
                error - REGULARIZATION * item_biases[i]
            )

            user_factors[u] += LEARNING_RATE * (
                error * old_item_factors
                - REGULARIZATION * old_user_factors
            )

            item_factors[i] += LEARNING_RATE * (
                error * old_user_factors
                - REGULARIZATION * old_item_factors
            )

    return {
        "global_mean": global_mean,
        "user_index": user_index,
        "item_index": item_index,
        "user_biases": user_biases,
        "item_biases": item_biases,
        "user_factors": user_factors,
        "item_factors": item_factors,
    }


def predict_mf(
    user_id: int,
    item_id: str,
    model: dict[str, Any],
) -> float:

    if (
        user_id not in model["user_index"]
        or item_id not in model["item_index"]
    ):
        return model["global_mean"]

    u = model["user_index"][user_id]
    i = model["item_index"][item_id]

    prediction = (
        model["global_mean"]
        + model["user_biases"][u]
        + model["item_biases"][i]
        + np.dot(
            model["user_factors"][u],
            model["item_factors"][i],
        )
    )

    return float(np.clip(prediction, 1, 5))


# ============================================================
# KNOWLEDGE-BASED SCORING
# ============================================================

def calculate_budget_score(
    item_min: float,
    item_max: float,
    budget_min: float,
    budget_max: float,
) -> float:

    if item_min >= budget_min and item_max <= budget_max:
        return 1.0

    if item_max < budget_min or item_min > budget_max:
        return 0.0

    return 0.5


def calculate_knowledge_score(
    item: dict[str, Any],
    preference: dict[str, Any],
) -> float:

    preferred_categories = (
        preference.get("preferred_categories") or []
    )

    category_score = (
        1.0
        if item.get("category") in preferred_categories
        else 0.0
    )

    budget_min = preference.get("budget_min_egp")
    budget_max = preference.get("budget_max_egp")

    # Missing budgets are treated as neutral.
    if budget_min is None or budget_max is None:
        budget_score = 0.5
    else:
        item_min = item.get("price_min_egp")
        item_max = item.get("price_max_egp")

        if item_min is None or item_max is None:
            budget_score = 0.5
        else:
            budget_score = calculate_budget_score(
                float(item_min),
                float(item_max),
                float(budget_min),
                float(budget_max),
            )

    return (
        CATEGORY_WEIGHT * category_score
        + BUDGET_WEIGHT * budget_score
    )


# ============================================================
# MODEL CACHE
# ============================================================

def get_cached_models(
    ratings: pd.DataFrame,
) -> dict[str, Any]:
    """
    Load the prebuilt production model artifact.

    Training is intentionally excluded from live API requests.
    The artifact must match the current ratings dataset.
    """

    global _MODEL_CACHE

    signature = (
        len(ratings),
        ratings["updated_at"].max(),
    )

    if (
        _MODEL_CACHE is not None
        and _MODEL_CACHE["signature"] == signature
    ):
        return _MODEL_CACHE

    if not MODEL_ARTIFACT_PATH.is_file():
        raise RuntimeError(
            "Production recommendation model is missing. "
            "Build the production model artifact before serving H2 recommendations."
        )

    try:
        with MODEL_ARTIFACT_PATH.open("rb") as file:
            artifact = pickle.load(file)
    except Exception as error:
        raise RuntimeError(
            "Production recommendation model could not be loaded."
        ) from error

    if not isinstance(artifact, dict):
        raise RuntimeError("Production model artifact has an invalid format.")

    if artifact.get("artifact_version") != 1:
        raise RuntimeError("Unsupported production model artifact version.")

    if artifact.get("signature") != signature:
        raise RuntimeError(
            "Production model is outdated because the ratings dataset changed. "
            "Rebuild the production model artifact before requesting H2 recommendations."
        )

    required_keys = {
        "signature",
        "global_mean",
        "user_means",
        "similarities",
        "item_index",
        "user_histories",
        "mf_model",
    }

    if not required_keys.issubset(artifact):
        raise RuntimeError("Production model artifact is missing required data.")

    mf_model = artifact["mf_model"]
    required_mf_keys = {
        "global_mean",
        "user_index",
        "item_index",
        "user_biases",
        "item_biases",
        "user_factors",
        "item_factors",
    }

    if not isinstance(mf_model, dict) or not required_mf_keys.issubset(mf_model):
        raise RuntimeError("Production matrix-factorization model is invalid.")

    if artifact["similarities"].shape != (
        len(artifact["item_index"]),
        len(artifact["item_index"]),
    ):
        raise RuntimeError("Production Item-CF model dimensions are invalid.")

    if mf_model["user_factors"].shape[1] != N_FACTORS:
        raise RuntimeError("Production model factor count does not match configuration.")

    _MODEL_CACHE = artifact
    return _MODEL_CACHE


# ============================================================
# HYBRID RECOMMENDATIONS
# ============================================================

def get_recommendations(
    user_id: int,
    limit: int = 10,
) -> dict[str, Any]:

    if limit < 1 or limit > 50:
        raise ValueError("Recommendation limit must be between 1 and 50.")

    ratings, menu, preferences = load_recommendation_data()

    if user_id not in set(ratings["user_id"].tolist()):
        # New users are supported through the knowledge component.
        user_ratings = pd.DataFrame(
            columns=["user_id", "item_id", "rating", "updated_at"]
        )
    else:
        user_ratings = ratings[
            ratings["user_id"] == user_id
        ]

    model = get_cached_models(ratings)

    rated_item_ids = set(
        user_ratings["item_id"].astype(str).tolist()
    )

    candidates = menu[
        ~menu["item_id"].isin(rated_item_ids)
    ].copy()

    if candidates.empty:
        return {
            "user_id": user_id,
            "recommendations": [],
            "message": "You have already rated all available menu items.",
        }

    preference = preferences.get(
        user_id,
        {
            "budget_min_egp": None,
            "budget_max_egp": None,
            "preferred_categories": [],
            "dietary_preferences": [],
            "preferred_language": "en",
        },
    )

    candidate_records = candidates.to_dict("records")

    item_cf_scores = []
    mf_scores = []
    kb_scores = []

    for item in candidate_records:

        item_id = str(item["item_id"])

        item_cf_scores.append(
            predict_item_cf(user_id, item_id, model)
        )

        mf_scores.append(
            predict_mf(
                user_id,
                item_id,
                model["mf_model"],
            )
        )

        kb_scores.append(
            calculate_knowledge_score(item, preference)
        )

    candidates["item_cf_score"] = item_cf_scores
    candidates["mf_score"] = mf_scores
    candidates["kb_score"] = kb_scores

    # Convert component scores into percentile ranks.
    # Higher predictions receive higher percentile ranks.
    candidates["item_cf_rank"] = (
        candidates["item_cf_score"].rank(pct=True)
    )

    candidates["mf_rank"] = (
        candidates["mf_score"].rank(pct=True)
    )

    candidates["kb_rank"] = (
        candidates["kb_score"].rank(pct=True)
    )

    candidates["hybrid_score"] = (
        ITEM_CF_WEIGHT * candidates["item_cf_rank"]
        + MF_WEIGHT * candidates["mf_rank"]
        + KB_WEIGHT * candidates["kb_rank"]
    )

    # Popularity is only a tie-breaker, not an extra H2 weight.
    popularity = (
        ratings.groupby("item_id")
        .agg(
            popularity_mean=("rating", "mean"),
            popularity_count=("rating", "count"),
        )
        .reset_index()
    )

    candidates = candidates.merge(
        popularity,
        on="item_id",
        how="left",
    )

    candidates["popularity_mean"] = (
        candidates["popularity_mean"].fillna(0)
    )

    candidates["popularity_count"] = (
        candidates["popularity_count"].fillna(0)
    )

    candidates = candidates.sort_values(
        by=[
            "hybrid_score",
            "popularity_mean",
            "popularity_count",
        ],
        ascending=[False, False, False],
    )

    selected = candidates.head(limit)

    language = preference.get("preferred_language", "en")

    recommendations = []

    for row in selected.to_dict("records"):

        name = (
            row.get("name_ar")
            if language == "ar" and row.get("name_ar")
            else row.get("name_en")
        )

        recommendations.append(
            {
                "item_id": row["item_id"],
                "name": name,
                "name_en": row.get("name_en"),
                "name_ar": row.get("name_ar"),
                "category": row.get("category"),
                "price_egp": row.get("price_egp"),
                "price_min_egp": (
                    float(row["price_min_egp"])
                    if row.get("price_min_egp") is not None
                    else None
                ),
                "price_max_egp": (
                    float(row["price_max_egp"])
                    if row.get("price_max_egp") is not None
                    else None
                ),
                "description": row.get("description"),
                "hybrid_score": round(
                    float(row["hybrid_score"]), 6
                ),
                "component_scores": {
                    "item_cf": round(
                        float(row["item_cf_score"]), 4
                    ),
                    "matrix_factorization": round(
                        float(row["mf_score"]), 4
                    ),
                    "knowledge_based": round(
                        float(row["kb_score"]), 4
                    ),
                },
            }
        )

    return {
        "user_id": user_id,
        "model": "H2_ItemCF_MF_KB",
        "weights": {
            "item_cf": ITEM_CF_WEIGHT,
            "matrix_factorization": MF_WEIGHT,
            "knowledge_based": KB_WEIGHT,
        },
        "recommendations": recommendations,
        "count": len(recommendations),
        "note": (
            "Dietary metadata may be incomplete. "
            "Please verify ingredients and allergens with the restaurant."
        ),
    }


# ============================================================
# LIVE CONTENT-BASED RECOMMENDATIONS
# ============================================================

def get_content_recommendations(
    user_id: int,
    limit: int = 10,
) -> dict[str, Any]:
    """
    Live TF-IDF content recommender.

    Uses the same feature fields and field weights as the
    Content-Based experiment: English name, Arabic name,
    category, and description.

    Users with rating history receive similarity-ranked items.
    New users receive a transparent knowledge-based cold-start
    ranking from their saved categories and budget.
    """

    from scipy.sparse import csr_matrix, hstack
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    if limit < 1 or limit > 50:
        raise ValueError("Recommendation limit must be between 1 and 50.")

    ratings, menu, preferences = load_recommendation_data()

    menu = menu.copy()
    menu["item_id"] = menu["item_id"].astype(str)

    user_ratings = ratings[ratings["user_id"] == user_id].copy()
    user_ratings["item_id"] = user_ratings["item_id"].astype(str)

    rated_item_ids = set(user_ratings["item_id"].tolist())
    candidates = menu[~menu["item_id"].isin(rated_item_ids)].copy()

    if candidates.empty:
        return {
            "user_id": user_id,
            "model": "Content_Based_TFIDF",
            "recommendations": [],
            "count": 0,
            "message": "You have already rated all available menu items.",
        }

    preference = preferences.get(
        user_id,
        {
            "budget_min_egp": None,
            "budget_max_egp": None,
            "preferred_categories": [],
            "dietary_preferences": [],
            "preferred_language": "en",
        },
    )

    # Use the full menu for a consistent TF-IDF vocabulary.
    feature_columns = {
        "name_en": 1.0,
        "name_ar": 1.0,
        "category": 1.5,
        "description": 0.7,
    }

    feature_matrices = []
    for column, weight in feature_columns.items():
        values = (
            menu[column].fillna("").astype(str)
            if column in menu.columns
            else pd.Series([""] * len(menu), index=menu.index)
        )
        vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
        )
        try:
            matrix = vectorizer.fit_transform(values)
        except ValueError:
            # An entirely empty text field contributes zero features.
            matrix = csr_matrix((len(menu), 1), dtype=float)
        feature_matrices.append(matrix * weight)

    item_features = hstack(feature_matrices).tocsr()
    item_positions = {
        item_id: position
        for position, item_id in enumerate(menu["item_id"].tolist())
    }

    popularity = (
        ratings.groupby("item_id")
        .agg(
            popularity_mean=("rating", "mean"),
            popularity_count=("rating", "count"),
        )
    )

    has_history = any(
        item_id in item_positions
        for item_id in user_ratings["item_id"].tolist()
    )

    if has_history:
        history = user_ratings[
            user_ratings["item_id"].isin(item_positions)
        ]

        liked_positions = []
        liked_weights = []
        disliked_positions = []
        disliked_weights = []

        for row in history.to_dict("records"):
            position = item_positions[str(row["item_id"])]
            rating = float(row["rating"])

            if rating >= 4:
                liked_positions.append(position)
                liked_weights.append(rating - 3.0)
            elif rating <= 2:
                disliked_positions.append(position)
                disliked_weights.append(3.0 - rating)

        if liked_positions:
            liked_profile = (
                item_features[liked_positions].multiply(
                    np.asarray(liked_weights)[:, None]
                ).sum(axis=0)
            )
            content_scores = cosine_similarity(
                item_features, np.asarray(liked_profile)
            ).ravel()
        else:
            content_scores = np.zeros(len(menu), dtype=float)

        if disliked_positions:
            disliked_profile = (
                item_features[disliked_positions].multiply(
                    np.asarray(disliked_weights)[:, None]
                ).sum(axis=0)
            )
            disliked_scores = cosine_similarity(
                item_features, np.asarray(disliked_profile)
            ).ravel()
            content_scores = np.clip(
                content_scores - 0.5 * disliked_scores, 0.0, 1.0
            )

        mode = "content_similarity"
        candidates["content_score"] = candidates["item_id"].map(
            lambda item_id: float(content_scores[item_positions[item_id]])
        )
        candidates["knowledge_score"] = candidates.apply(
            lambda row: calculate_knowledge_score(
                row.to_dict(), preference
            ),
            axis=1,
        )
        candidates = candidates.sort_values(
            ["content_score", "knowledge_score"],
            ascending=[False, False],
        )
        note = (
            "TF-IDF similarity is calculated from dishes you rated. "
            "Knowledge-based scores are used as a secondary ranking signal."
        )
    else:
        mode = "cold_start_knowledge"
        candidates["content_score"] = 0.0
        candidates["knowledge_score"] = candidates.apply(
            lambda row: calculate_knowledge_score(
                row.to_dict(), preference
            ),
            axis=1,
        )
        candidates = candidates.sort_values(
            ["knowledge_score", "item_id"],
            ascending=[False, True],
        )
        note = (
            "No rating history is available yet. Recommendations use "
            "your saved category and budget preferences until you rate dishes."
        )

    candidates["popularity_mean"] = candidates["item_id"].map(
        lambda item_id: float(
            popularity.loc[item_id, "popularity_mean"]
        ) if item_id in popularity.index else 0.0
    )

    candidates["popularity_count"] = candidates["item_id"].map(
        lambda item_id: int(
            popularity.loc[item_id, "popularity_count"]
        ) if item_id in popularity.index else 0
    )

    candidates = candidates.sort_values(
        ["content_score", "knowledge_score", "popularity_mean", "popularity_count"],
        ascending=[False, False, False, False],
        kind="stable",
    ) if has_history else candidates.sort_values(
        ["knowledge_score", "popularity_mean", "popularity_count"],
        ascending=[False, False, False],
        kind="stable",
    )

    recommendations = []
    language = preference.get("preferred_language", "en")

    for row in candidates.head(limit).to_dict("records"):
        recommendations.append({
            "item_id": row["item_id"],
            "name": (
                row.get("name_ar")
                if language == "ar" and row.get("name_ar")
                else row.get("name_en")
            ),
            "name_en": row.get("name_en"),
            "name_ar": row.get("name_ar"),
            "category": row.get("category"),
            "price_egp": row.get("price_egp"),
            "price_min_egp": (
                float(row["price_min_egp"])
                if row.get("price_min_egp") is not None else None
            ),
            "price_max_egp": (
                float(row["price_max_egp"])
                if row.get("price_max_egp") is not None else None
            ),
            "description": row.get("description"),
            "hybrid_score": round(
                float(row["content_score"] if has_history else row["knowledge_score"]),
                6,
            ),
            "component_scores": {
                "content_similarity": round(float(row["content_score"]), 4),
                "knowledge_based": round(float(row["knowledge_score"]), 4),
            },
            "recommendation_mode": mode,
        })

    return {
        "user_id": user_id,
        "model": "Content_Based_TFIDF",
        "weights": (
            {"content_similarity": 1.0}
            if has_history
            else {"knowledge_based_cold_start": 1.0}
        ),
        "recommendation_mode": mode,
        "recommendations": recommendations,
        "count": len(recommendations),
        "note": note,
    }



# ============================================================
# LIVE DEMOGRAPHIC RECOMMENDATIONS
# ============================================================

DEMOGRAPHIC_SMOOTHING_ALPHA = 20.0
DEMOGRAPHIC_MIN_GROUP_USERS = 2


def _demographic_smoothed_score(
    group_sum,
    group_count,
    prior,
    alpha=DEMOGRAPHIC_SMOOTHING_ALPHA,
):
    """Smooth a group estimate toward an item-level prior."""
    if group_count <= 0:
        return float(prior)

    return float(
        (group_sum + alpha * prior) / (group_count + alpha)
    )


def _demographic_rating_score(
    item_id,
    age_group,
    gender,
    item_stats,
    age_stats,
    age_gender_stats,
):
    """
    Select the strongest available demographic evidence.

    Backoff order:
      1. Age + gender
      2. Age group
      3. Global item average
      4. Global rating average

    A demographic group must contain at least two distinct
    other users before it is used.
    """

    global_sum, global_count = item_stats["global"]
    prior = (
        global_sum / global_count
        if global_count
        else item_stats["overall_mean"]
    )

    if age_group and gender:
        key = (item_id, age_group, gender)
        stats = age_gender_stats.get(key)

        if stats and stats[1] >= DEMOGRAPHIC_MIN_GROUP_USERS:
            score = _demographic_smoothed_score(
                stats[0],
                stats[2],
                prior,
            )
            return score, "age_gender"

    if age_group:
        key = (item_id, age_group)
        stats = age_stats.get(key)

        if stats and stats[1] >= DEMOGRAPHIC_MIN_GROUP_USERS:
            score = _demographic_smoothed_score(
                stats[0],
                stats[2],
                prior,
            )
            return score, "age_group"

    return float(prior), "item_average"


def get_demographic_recommendations(
    user_id: int,
    limit: int = 10,
) -> dict[str, Any]:
    """
    Live demographic recommender.

    Uses ratings from other users only.
    Does not modify or reuse H2 model weights.
    """

    if limit < 1 or limit > 50:
        raise ValueError(
            "Recommendation limit must be between 1 and 50."
        )

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT age_group, gender
                FROM users
                WHERE user_id = %s AND is_active = TRUE;
                """,
                (user_id,),
            )
            profile = cursor.fetchone()

            if profile is None:
                raise ValueError("Active user profile not found.")

            age_group, gender = profile

            cursor.execute(
                """
                SELECT
                    r.user_id,
                    r.item_id,
                    r.rating,
                    u.age_group,
                    u.gender
                FROM ratings r
                JOIN users u ON u.user_id = r.user_id
                WHERE u.is_active = TRUE
                  AND r.user_id <> %s
                ORDER BY r.item_id, r.user_id;
                """,
                (user_id,),
            )
            rating_rows = cursor.fetchall()

            cursor.execute(
                """
                SELECT
                    item_id,
                    name_en,
                    name_ar,
                    category,
                    price_egp,
                    price_min_egp,
                    price_max_egp,
                    description
                FROM menu_items
                ORDER BY item_id;
                """
            )
            menu_rows = cursor.fetchall()

            cursor.execute(
                """
                SELECT item_id
                FROM ratings
                WHERE user_id = %s;
                """,
                (user_id,),
            )
            rated_rows = cursor.fetchall()

    if not menu_rows:
        raise ValueError("The menu database is empty.")

    if not rating_rows:
        raise ValueError(
            "No ratings from other active users are available."
        )

    overall_values = [
        float(row[2]) for row in rating_rows
    ]
    overall_mean = float(np.mean(overall_values))

    # item_id -> [sum, distinct users, rating count]
    item_stats = {}
    age_stats = {}
    age_gender_stats = {}

    def add_stat(mapping, key, user_id_value, rating):
        entry = mapping.setdefault(
            key,
            {"sum": 0.0, "users": set(), "count": 0},
        )
        entry["sum"] += rating
        entry["users"].add(user_id_value)
        entry["count"] += 1

    for row in rating_rows:
        other_user, item_id, rating, other_age, other_gender = row
        rating = float(rating)
        item_id = str(item_id)

        add_stat(
            item_stats,
            item_id,
            other_user,
            rating,
        )

        if other_age:
            add_stat(
                age_stats,
                (item_id, other_age),
                other_user,
                rating,
            )

        if other_age and other_gender:
            add_stat(
                age_gender_stats,
                (item_id, other_age, other_gender),
                other_user,
                rating,
            )

    def compact(mapping):
        return {
            key: (
                value["sum"],
                len(value["users"]),
                value["count"],
            )
            for key, value in mapping.items()
        }

    item_stats_compact = compact(item_stats)
    age_stats_compact = compact(age_stats)
    age_gender_compact = compact(age_gender_stats)

    rated_ids = {
        str(row[0]) for row in rated_rows
    }

    candidates = []

    for row in menu_rows:
        (
            item_id,
            name_en,
            name_ar,
            category,
            price_egp,
            price_min,
            price_max,
            description,
        ) = row

        item_id = str(item_id)

        if item_id in rated_ids:
            continue

        item_stat = item_stats_compact.get(
            item_id,
            (0.0, 0, 0),
        )

        score, source = _demographic_rating_score(
            item_id=item_id,
            age_group=age_group,
            gender=gender,
            item_stats={
                "global": (item_stat[0], item_stat[2]),
                "overall_mean": overall_mean,
            },
            age_stats=age_stats_compact,
            age_gender_stats=age_gender_compact,
        )

        normalized_score = float(
            np.clip((score - 1.0) / 4.0, 0.0, 1.0)
        )

        candidates.append({
            "item_id": item_id,
            "name_en": name_en,
            "name_ar": name_ar,
            "category": category,
            "price_egp": price_egp,
            "price_min_egp": (
                float(price_min) if price_min is not None else None
            ),
            "price_max_egp": (
                float(price_max) if price_max is not None else None
            ),
            "description": description,
            "predicted_rating": round(float(score), 4),
            "hybrid_score": round(normalized_score, 6),
            "demographic_source": source,
            "component_scores": {
                "demographic_score": round(normalized_score, 4),
                "predicted_rating": round(float(score), 4),
            },
        })

    language = "en"
    if age_group is None and gender is None:
        profile_note = (
            "No demographic profile is available. "
            "Recommendations use global item averages."
        )
    else:
        profile_note = (
            "Recommendations use age and gender group evidence "
            "when enough other users are available, with item-average fallback."
        )

    for item in candidates:
        item["name"] = (
            item["name_ar"]
            if language == "ar" and item["name_ar"]
            else item["name_en"]
        )

    candidates.sort(
        key=lambda item: (
            item["predicted_rating"],
            item["item_id"],
        ),
        reverse=True,
    )

    selected = candidates[:limit]

    return {
        "user_id": user_id,
        "model": "Demographic_Age_Gender",
        "demographic_profile": {
            "age_group": age_group,
            "gender": gender,
        },
        "weights": {
            "demographic": 1.0,
        },
        "recommendations": selected,
        "count": len(selected),
        "note": profile_note,
        "smoothing_alpha": DEMOGRAPHIC_SMOOTHING_ALPHA,
    }
