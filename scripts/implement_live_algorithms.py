from __future__ import annotations

import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVICE = ROOT / "backend/app/services/recommendation_service.py"
API = ROOT / "backend/app/api/recommendations.py"
APP = ROOT / "frontend/src/App.jsx"
CSS = ROOT / "frontend/src/App.css"

STAMP = datetime.now().strftime("%Y%m%d_%H%M%S")
BACKUP = ROOT / "backups" / f"live_algorithms_{STAMP}"

def stop(message: str) -> None:
    print(f"\nERROR: {message}", file=sys.stderr)
    raise SystemExit(1)

def read(path: Path) -> str:
    if not path.is_file():
        stop(f"Required file not found: {path}")
    return path.read_text(encoding="utf-8")

def replace_once(content: str, old: str, new: str, label: str) -> str:
    count = content.count(old)
    if count != 1:
        stop(f"Expected exactly one occurrence for {label}; found {count}. No changes were applied.")
    return content.replace(old, new, 1)

def run(command: list[str], label: str) -> None:
    print(f"\n========== {label} ==========")
    result = subprocess.run(command, cwd=ROOT)
    if result.returncode:
        stop(f"{label} failed with exit code {result.returncode}.")

print("GUSTEAUBOT LIVE ALGORITHMS IMPLEMENTATION")
print(f"Project: {ROOT}")

service = read(SERVICE)
api = read(API)
app = read(APP)
css = read(CSS)

# Validate the exact project version before changing anything.
required_service = [
    "def get_recommendations(",
    "def load_recommendation_data(",
    "CATEGORY_WEIGHT = 0.60",
    "MF_WEIGHT = 0.20",
]
required_app = [
    'const [recommendations, setRecommendations] = useState([]);',
    'const loadRecommendations = useCallback(async (authToken) => {',
    'Your personalized H2 hybrid recommendations.',
    '<div className="model-banner">',
    'item.component_scores.matrix_factorization',
]
for marker in required_service:
    if marker not in service:
        stop(f"Service validation failed: missing {marker!r}")
for marker in required_app:
    if marker not in app:
        stop(f"Frontend validation failed: missing {marker!r}")

if "def get_content_recommendations(" in service:
    stop("Content-Based implementation already exists. No changes made.")
if 'model: str = Query(default="h2")' in api:
    stop("Recommendation API already has algorithm selection. No changes made.")

# Preserve exact original versions before writing.
BACKUP.mkdir(parents=True, exist_ok=False)
for path in (SERVICE, API, APP, CSS):
    destination = BACKUP / path.relative_to(ROOT)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, destination)
print(f"\nBackup created: {BACKUP.relative_to(ROOT)}")

# Add a live Content-Based recommender using the experiment's TF-IDF field setup.
content_function = r'''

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
'''

service += content_function

# Replace the recommendations API with a model-selectable endpoint.
new_api = '''from fastapi import APIRouter, Depends, HTTPException, Query

from app.api.auth import get_current_user
from app.services.recommendation_service import (
    get_content_recommendations,
    get_recommendations,
)

router = APIRouter()


@router.get("/me")
def read_my_recommendations(
    limit: int = Query(default=10, ge=1, le=50),
    model: str = Query(default="h2"),
    current_user: dict = Depends(get_current_user),
):
    """
    Return recommendations for the authenticated user.

    model=h2      -> existing H2 hybrid recommender (default)
    model=content -> live TF-IDF Content-Based recommender
    """

    selected_model = model.strip().lower()

    try:
        if selected_model == "h2":
            return get_recommendations(
                user_id=current_user["user_id"],
                limit=limit,
            )

        if selected_model == "content":
            return get_content_recommendations(
                user_id=current_user["user_id"],
                limit=limit,
            )

        raise HTTPException(
            status_code=400,
            detail="Unsupported model. Choose 'h2' or 'content'.",
        )

    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))
'''

# Frontend: selected model state.
app = replace_once(
    app,
    '  const [recommendations, setRecommendations] = useState([]);',
    '''  const [recommendations, setRecommendations] = useState([]);
  const [selectedAlgorithm, setSelectedAlgorithm] = useState("h2");''',
    "frontend algorithm state",
)

# Frontend: request the chosen algorithm.
app = replace_once(
    app,
    '''  const loadRecommendations = useCallback(async (authToken) => {
    const data = await request(
      `${API}/recommendations/me?limit=12`,
      {},
      authToken
    );
    setRecommendations(data.recommendations || []);
  }, []);''',
    '''  const loadRecommendations = useCallback(async (
    authToken,
    algorithm = selectedAlgorithm
  ) => {
    const query = new URLSearchParams({
      limit: "12",
      model: algorithm,
    });
    const data = await request(
      `${API}/recommendations/me?${query.toString()}`,
      {},
      authToken
    );
    setRecommendations(data.recommendations || []);
  }, [selectedAlgorithm]);''',
    "frontend recommendation loader",
)

# Refresh ratings and account using the selected algorithm.
app = replace_once(
    app,
    '''      await loadRecommendations(token);
    } catch (e) {
      notifyError(e);
    }
  }

  async function savePreferences(event)''',
    '''      await loadRecommendations(token, selectedAlgorithm);
    } catch (e) {
      notifyError(e);
    }
  }

  async function savePreferences(event)''',
    "rating refresh",
)

app = replace_once(
    app,
    '''      await loadRecommendations(token);
      setMessage("Preferences saved. Your recommendations are updated.");''',
    '''      await loadRecommendations(token, selectedAlgorithm);
      setMessage("Preferences saved. Your recommendations are updated.");''',
    "preferences refresh",
)

# Algorithm-specific score details on each card.
app = replace_once(
    app,
    '''          {recommended && item.component_scores && (
            <div className="score-breakdown">
              <div>
                <span>Item-CF</span>
                <b>{Number(item.component_scores.item_cf).toFixed(2)}</b>
              </div>
              <div>
                <span>Matrix Factorization</span>
                <b>{Number(item.component_scores.matrix_factorization).toFixed(2)}</b>
              </div>
              <div>
                <span>Knowledge-Based</span>
                <b>{Number(item.component_scores.knowledge_based).toFixed(2)}</b>
              </div>
            </div>
          )}''',
    '''          {recommended && item.component_scores && (
            <div className="score-breakdown">
              {selectedAlgorithm === "h2" ? (
                <>
                  <div><span>Item-Based CF</span><b>{Number(item.component_scores.item_cf ?? 0).toFixed(2)}</b></div>
                  <div><span>Matrix Factorization</span><b>{Number(item.component_scores.matrix_factorization ?? 0).toFixed(2)}</b></div>
                  <div><span>Knowledge-Based</span><b>{Number(item.component_scores.knowledge_based ?? 0).toFixed(2)}</b></div>
                </>
              ) : (
                <>
                  <div><span>TF-IDF Content Similarity</span><b>{Number(item.component_scores.content_similarity ?? 0).toFixed(2)}</b></div>
                  <div><span>Knowledge-Based</span><b>{Number(item.component_scores.knowledge_based ?? 0).toFixed(2)}</b></div>
                  <div className="algorithm-note">
                    {item.recommendation_mode === "cold_start_knowledge"
                      ? "Cold start: based on your saved preferences"
                      : "Ranked by similarity to your rated dishes"}
                  </div>
                </>
              )}
            </div>
          )}''',
    "algorithm-specific score display",
)

# Replace the recommendation page block.
start = '''          {page === "recommendations" && (
            <>
              <div className="section-heading">
                <div>
                  <span className="eyebrow">POWERED BY YOUR TASTE</span>
                  <h2>Picked just for you</h2>
                  <p>Your personalized H2 hybrid recommendations.</p>
                </div>
                <button className="outline-button" onClick={() => loadRecommendations(token).catch(notifyError)}>Refresh picks ↻</button>
              </div>
              <div className="model-banner">
                <div><b>Hybrid H2</b><span>Item-CF 20% · Matrix Factorization 20% · Knowledge-Based 60%</span></div>
                <span className="model-status">ACTIVE MODEL</span>
              </div>
              {recommendations.length ? (
                <div className="dish-grid">{recommendations.map((item) => dishCard(item, true))}</div>
              ) : (
                <div className="empty-state">
                  No recommendations are available yet. Update your preferences or explore the menu.
                </div>
              )}
            </>
          )}'''
replacement = '''          {page === "recommendations" && (
            <>
              <div className="section-heading">
                <div>
                  <span className="eyebrow">POWERED BY YOUR TASTE</span>
                  <h2>Picked just for you</h2>
                  <p>Compare live recommendation algorithms using your ratings and preferences.</p>
                </div>
                <button className="outline-button" onClick={() => loadRecommendations(token, selectedAlgorithm).catch(notifyError)}>Refresh picks ↻</button>
              </div>

              <div className="algorithm-selector">
                <label htmlFor="recommendation-model">Recommendation algorithm</label>
                <select
                  id="recommendation-model"
                  value={selectedAlgorithm}
                  onChange={(event) => {
                    const nextModel = event.target.value;
                    setSelectedAlgorithm(nextModel);
                    loadRecommendations(token, nextModel).catch(notifyError);
                  }}
                >
                  <option value="h2">Hybrid H2 (default)</option>
                  <option value="content">Content-Based (TF-IDF)</option>
                </select>
              </div>

              {selectedAlgorithm === "h2" ? (
                <div className="model-banner">
                  <div><b>Hybrid H2 — Active</b><span>Item-Based CF 20% · Matrix Factorization 20% · Knowledge-Based 60%</span></div>
                  <span className="model-status">LIVE MODEL</span>
                </div>
              ) : (
                <div className="model-banner content-model-banner">
                  <div><b>Content-Based — TF-IDF</b><span>English name 1.0 · Arabic name 1.0 · Category 1.5 · Description 0.7</span></div>
                  <span className="model-status">LIVE MODEL</span>
                </div>
              )}

              {recommendations.length ? (
                <div className="dish-grid">{recommendations.map((item) => dishCard(item, true))}</div>
              ) : (
                <div className="empty-state">
                  No recommendations are available yet. Update your preferences or rate some dishes.
                </div>
              )}
            </>
          )}'''
app = replace_once(app, start, replacement, "recommendation page")

css_addition = '''

/* Live recommendation algorithm selector */
.algorithm-selector {
  display: flex;
  align-items: center;
  gap: 14px;
  margin: 0 0 18px;
  padding: 15px 18px;
  background: #fff;
  border: 1px solid #eee9df;
  border-radius: 6px;
}
.algorithm-selector label {
  color: #5f6258;
  font-size: 12px;
  font-weight: 600;
}
.algorithm-selector select {
  min-width: 230px;
  border: 1px solid #ded8cc;
  border-radius: 5px;
  background: #fff;
  padding: 10px 12px;
  color: #344337;
}
.algorithm-note {
  color: #8a795e;
  font-size: 10px;
  line-height: 1.5;
  padding-top: 4px;
}
.content-model-banner {
  background: #f1eee7;
  border-color: #e6dfd1;
}
@media (max-width: 600px) {
  .algorithm-selector {
    align-items: stretch;
    flex-direction: column;
  }
  .algorithm-selector select {
    width: 100%;
  }
}
'''

css += css_addition

# Write only after all validation and transformations succeeded.
SERVICE.write_text(service, encoding="utf-8")
API.write_text(new_api, encoding="utf-8")
APP.write_text(app, encoding="utf-8")
CSS.write_text(css, encoding="utf-8")

print("\nSource files updated successfully.")

# Syntax validation before Docker build.
run(
    [
        "python3",
        "-m",
        "py_compile",
        str(SERVICE),
        str(API),
    ],
    "BACKEND PYTHON SYNTAX",
)

# Build and recreate only backend and frontend. Database is not stopped or removed.
run(
    [
        "docker",
        "compose",
        "up",
        "-d",
        "--build",
        "backend",
        "frontend",
    ],
    "BUILD AND START BACKEND + FRONTEND",
)

run(
    ["docker", "compose", "ps"],
    "DOCKER SERVICE STATUS",
)

print("\n========== HEALTH CHECK ==========")
health = subprocess.run(
    [
        "python3",
        "-c",
        "import urllib.request; print(urllib.request.urlopen('http://localhost:8081/health', timeout=15).read().decode())",
    ],
    cwd=ROOT,
)
if health.returncode:
    stop("Frontend health endpoint check failed. Inspect Docker logs; backups are available.")

print("\nSUCCESS: H2 and Content-Based selection have been installed.")
print("H2 remains the default. PostgreSQL data volume was not deleted.")
print(f"Backup: {BACKUP}")
print("Open: http://localhost:8081")
