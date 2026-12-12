#!/usr/bin/env bash
set -Eeuo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LOG="reports/demographic_completion.log"
mkdir -p reports backups

exec > >(tee "$LOG") 2>&1

echo "=================================================="
echo " GUSTEAUBOT - DEMOGRAPHIC COMPLETION"
echo "=================================================="

# --------------------------------------------------
# 1. Preflight checks
# --------------------------------------------------

for file in \
  backend/app/api/auth.py \
  backend/app/schemas/auth.py \
  backend/app/services/user_service.py \
  backend/app/api/recommendations.py \
  backend/app/services/recommendation_service.py \
  frontend/src/App.jsx
do
  test -f "$file" || {
    echo "ERROR: Missing required file: $file"
    exit 1
  }
done

docker compose ps

BACKUP="backups/demographic_$(date +%Y%m%d_%H%M%S)"
mkdir -p "$BACKUP"

cp backend/app/api/auth.py "$BACKUP/auth.py"
cp backend/app/schemas/auth.py "$BACKUP/auth_schema.py"
cp backend/app/services/user_service.py "$BACKUP/user_service.py"
cp backend/app/api/recommendations.py "$BACKUP/recommendations_api.py"
cp backend/app/services/recommendation_service.py "$BACKUP/recommendation_service.py"
cp frontend/src/App.jsx "$BACKUP/App.jsx"

if [ -f frontend/src/App.css ]; then
  cp frontend/src/App.css "$BACKUP/App.css"
fi

echo "Backup created: $BACKUP"

# --------------------------------------------------
# 2. Apply backend and frontend changes safely
# --------------------------------------------------

python3 - <<'PY'
from pathlib import Path
import sys

root = Path.cwd()

def read(path):
    return (root / path).read_text()

def write(path, content):
    (root / path).write_text(content)

def replace_once(content, old, new, label):
    count = content.count(old)
    if count != 1:
        raise RuntimeError(
            f"{label}: expected exactly one match, found {count}"
        )
    return content.replace(old, new, 1)

# ---------------- AUTH SCHEMAS ----------------

path = "backend/app/schemas/auth.py"
s = read(path)

s = replace_once(
    s,
    '    age_group: str | None = Field(default=None, max_length=30)\n',
    '    age_group: str | None = Field(default=None, max_length=30)\n'
    '    gender: str | None = Field(default=None, max_length=20)\n',
    "Registration gender field",
)

s = replace_once(
    s,
    '    age_group: str | None\n    is_active: bool\n',
    '    age_group: str | None\n'
    '    gender: str | None = None\n'
    '    is_active: bool\n',
    "User response gender field",
)

write(path, s)

# ---------------- USER SERVICE ----------------

path = "backend/app/services/user_service.py"
s = read(path)

s = replace_once(
    s,
    '    age_group,\n    is_active,\n',
    '    age_group,\n    gender,\n    is_active,\n',
    "User columns",
)

s = replace_once(
    s,
    'def create_user(username, email, password, age_group=None):',
    'def create_user(username, email, password, age_group=None, gender=None):',
    "Create user signature",
)

s = replace_once(
    s,
    '            age_group\n        )\n'
    '        VALUES (%s, %s, %s, %s)\n',
    '            age_group,\n'
    '            gender\n'
    '        )\n'
    '        VALUES (%s, %s, %s, %s, %s)\n',
    "Create user insert",
)

s = replace_once(
    s,
    '                    age_group,\n                ),\n',
    '                    age_group,\n'
    '                    gender,\n'
    '                ),\n',
    "Create user values",
)

write(path, s)

# ---------------- AUTH API ----------------

path = "backend/app/api/auth.py"
s = read(path)

s = replace_once(
    s,
    '            age_group=user_data.age_group,\n',
    '            age_group=user_data.age_group,\n'
    '            gender=user_data.gender,\n',
    "Register gender forwarding",
)

write(path, s)

# ---------------- RECOMMENDATION SERVICE ----------------

path = "backend/app/services/recommendation_service.py"
s = read(path)

if "def get_demographic_recommendations(" in s:
    raise RuntimeError(
        "Demographic recommender already exists. "
        "Stopping rather than duplicating it."
    )

addition = r'''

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

'''

write(
    path,
    s.rstrip() + "\n\n" + addition,
)

# ---------------- RECOMMENDATION API ----------------

path = "backend/app/api/recommendations.py"
s = read(path)

s = replace_once(
    s,
    '    get_content_recommendations,\n    get_recommendations,\n',
    '    get_content_recommendations,\n'
    '    get_demographic_recommendations,\n'
    '    get_recommendations,\n',
    "Demographic service import",
)

s = replace_once(
    s,
    '        if selected_model == "content":\n'
    '            return get_content_recommendations(\n'
    '                user_id=current_user["user_id"],\n'
    '                limit=limit,\n'
    '            )\n\n'
    '        raise HTTPException(\n'
    '            status_code=400,\n'
    '            detail="Unsupported model. Choose \'h2\' or \'content\'.",\n'
    '        )\n',
    '        if selected_model == "content":\n'
    '            return get_content_recommendations(\n'
    '                user_id=current_user["user_id"],\n'
    '                limit=limit,\n'
    '            )\n\n'
    '        if selected_model == "demographic":\n'
    '            return get_demographic_recommendations(\n'
    '                user_id=current_user["user_id"],\n'
    '                limit=limit,\n'
    '            )\n\n'
    '        raise HTTPException(\n'
    '            status_code=400,\n'
    '            detail="Unsupported model. Choose h2, content, or demographic.",\n'
    '        )\n',
    "Demographic API route",
)

write(path, s)

# ---------------- FRONTEND APP ----------------

path = "frontend/src/App.jsx"
s = read(path)

s = replace_once(
    s,
    '    age_group: "",\n',
    '    age_group: "",\n'
    '    gender: "",\n',
    "Registration state",
)

s = replace_once(
    s,
    '            age_group: form.age_group || null,\n',
    '            age_group: form.age_group || null,\n'
    '            gender: form.gender || null,\n',
    "Registration payload",
)

s = replace_once(
    s,
    '                  <label>Age group (optional)<input value={form.age_group} onChange={(e) => setForm({ ...form, age_group: e.target.value })} placeholder="e.g. 18-24" /></label>\n',
    '                  <label>Age group (optional)<input value={form.age_group} onChange={(e) => setForm({ ...form, age_group: e.target.value })} placeholder="e.g. 18-24" /></label>\n'
    '                  <label>Gender (optional)<select value={form.gender} onChange={(e) => setForm({ ...form, gender: e.target.value })}><option value="">Prefer not to say</option><option value="female">Female</option><option value="male">Male</option><option value="other">Other</option></select></label>\n',
    "Registration gender control",
)

s = replace_once(
    s,
    '                  <option value="content">Content-Based (TF-IDF)</option>\n',
    '                  <option value="content">Content-Based (TF-IDF)</option>\n'
    '                  <option value="demographic">Demographic (Age + Gender)</option>\n',
    "Demographic algorithm option",
)

old_banner = '''              ) : (
                <div className="model-banner content-model-banner">
                  <div><b>Content-Based — TF-IDF</b><span>English name 1.0 · Arabic name 1.0 · Category 1.5 · Description 0.7</span></div>
                  <span className="model-status">LIVE MODEL</span>
                </div>
              )}
'''

new_banner = '''              ) : selectedAlgorithm === "content" ? (
                <div className="model-banner content-model-banner">
                  <div><b>Content-Based — TF-IDF</b><span>English name 1.0 · Arabic name 1.0 · Category 1.5 · Description 0.7</span></div>
                  <span className="model-status">LIVE MODEL</span>
                </div>
              ) : (
                <div className="model-banner demographic-model-banner">
                  <div><b>Demographic Recommendation</b><span>Age Group + Gender · Smoothed group ratings · Item-average fallback</span></div>
                  <span className="model-status">LIVE MODEL</span>
                </div>
              )}
'''

s = replace_once(
    s,
    old_banner,
    new_banner,
    "Demographic model banner",
)

old_breakdown = '''              ) : (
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
'''

new_breakdown = '''              ) : selectedAlgorithm === "content" ? (
                <>
                  <div><span>TF-IDF Content Similarity</span><b>{Number(item.component_scores.content_similarity ?? 0).toFixed(2)}</b></div>
                  <div><span>Knowledge-Based</span><b>{Number(item.component_scores.knowledge_based ?? 0).toFixed(2)}</b></div>
                  <div className="algorithm-note">
                    {item.recommendation_mode === "cold_start_knowledge"
                      ? "Cold start: based on your saved preferences"
                      : "Ranked by similarity to your rated dishes"}
                  </div>
                </>
              ) : (
                <>
                  <div><span>Demographic Score</span><b>{Number(item.component_scores.demographic_score ?? 0).toFixed(2)}</b></div>
                  <div><span>Predicted Rating</span><b>{Number(item.component_scores.predicted_rating ?? 0).toFixed(2)} / 5</b></div>
                  <div className="algorithm-note">
                    Evidence: {item.demographic_source || "item_average"}
                  </div>
                </>
              )}
'''

s = replace_once(
    s,
    old_breakdown,
    new_breakdown,
    "Demographic score breakdown",
)

write(path, s)

# ---------------- CSS ----------------

css_path = root / "frontend/src/App.css"
if not css_path.exists():
    raise RuntimeError("frontend/src/App.css is missing.")

css = css_path.read_text()

marker = "/* DEMOGRAPHIC MODEL */"
if marker not in css:
    css += '''

/* DEMOGRAPHIC MODEL */
.demographic-model-banner {
  border-left: 4px solid #8b7355;
}
.demographic-model-banner .model-status {
  white-space: nowrap;
}
.algorithm-note {
  font-size: 0.82rem;
  opacity: 0.8;
  margin-top: 6px;
}
'''

css_path.write_text(css)

print("Backend and frontend changes applied.")
PY

# --------------------------------------------------
# 3. Add focused unit tests for demographic scoring
# --------------------------------------------------

cat > scripts/test_demographic_logic.py <<'PY'
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.recommendation_service import (
    _demographic_rating_score,
    _demographic_smoothed_score,
)


class DemographicLogicTests(unittest.TestCase):

    def test_smoothing(self):
        result = _demographic_smoothed_score(
            group_sum=10,
            group_count=2,
            prior=4,
            alpha=20,
        )
        self.assertAlmostEqual(result, 4.090909091, places=6)

    def test_age_gender_preferred_when_enough_users(self):
        result, source = _demographic_rating_score(
            item_id="dish1",
            age_group="18-24",
            gender="female",
            item_stats={
                "global": (12, 3),
                "overall_mean": 4.0,
            },
            age_stats={
                ("dish1", "18-24"): (8, 2, 2),
            },
            age_gender_stats={
                ("dish1", "18-24", "female"): (9, 2, 2),
            },
        )
        self.assertEqual(source, "age_gender")
        self.assertGreater(result, 4.0)

    def test_fallback_to_age_group(self):
        result, source = _demographic_rating_score(
            item_id="dish1",
            age_group="18-24",
            gender="female",
            item_stats={
                "global": (12, 3),
                "overall_mean": 4.0,
            },
            age_stats={
                ("dish1", "18-24"): (8, 2, 2),
            },
            age_gender_stats={},
        )
        self.assertEqual(source, "age_group")
        self.assertAlmostEqual(result, 4.0, places=6)

    def test_fallback_to_item_average(self):
        result, source = _demographic_rating_score(
            item_id="dish1",
            age_group="18-24",
            gender="female",
            item_stats={
                "global": (12, 3),
                "overall_mean": 3.5,
            },
            age_stats={},
            age_gender_stats={},
        )
        self.assertEqual(source, "item_average")
        self.assertEqual(result, 4.0)

    def test_empty_item_uses_overall_mean(self):
        result, source = _demographic_rating_score(
            item_id="new_dish",
            age_group=None,
            gender=None,
            item_stats={
                "global": (0, 0),
                "overall_mean": 3.5,
            },
            age_stats={},
            age_gender_stats={},
        )
        self.assertEqual(source, "item_average")
        self.assertEqual(result, 3.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
PY

# --------------------------------------------------
# 4. Static checks and unit tests
# --------------------------------------------------

echo
echo "========== PYTHON SYNTAX =========="

python3 -m py_compile \
  backend/app/api/auth.py \
  backend/app/schemas/auth.py \
  backend/app/services/user_service.py \
  backend/app/api/recommendations.py \
  backend/app/services/recommendation_service.py \
  scripts/test_demographic_logic.py

echo
echo "========== DEMOGRAPHIC UNIT TESTS =========="

if [ -x .venv/bin/python ]; then
  .venv/bin/python scripts/test_demographic_logic.py
else
  python3 scripts/test_demographic_logic.py
fi

echo
echo "========== FRONTEND BUILD =========="

cd frontend
npm run build
cd "$ROOT"

# --------------------------------------------------
# 5. Rebuild only backend and frontend
# --------------------------------------------------

echo
echo "========== DOCKER REBUILD =========="

docker compose up -d --build backend frontend

echo
echo "========== SERVICE STATUS =========="

docker compose ps

echo
echo "========== HEALTH CHECK =========="

for attempt in $(seq 1 30); do
  if curl -fsS http://localhost:8081/health; then
    echo
    echo "Frontend health endpoint passed."
    break
  fi

  if [ "$attempt" -eq 30 ]; then
    echo "ERROR: Health endpoint did not become ready."
    docker compose logs --tail=100 backend frontend
    exit 1
  fi

  sleep 2
done

# --------------------------------------------------
# 6. Final source verification
# --------------------------------------------------

echo
echo "========== DEMOGRAPHIC SOURCE VERIFICATION =========="

grep -n "get_demographic_recommendations" \
  backend/app/services/recommendation_service.py \
  backend/app/api/recommendations.py

grep -n "value=\"demographic\"" frontend/src/App.jsx

grep -n "gender" \
  backend/app/schemas/auth.py \
  backend/app/services/user_service.py \
  backend/app/api/auth.py \
  frontend/src/App.jsx

echo
echo "=================================================="
echo " DEMOGRAPHIC IMPLEMENTATION FINISHED"
echo "=================================================="
echo "Backup: $BACKUP"
echo "Log: $LOG"
echo "Unit tests: PASSED"
echo "Frontend build: PASSED"
echo "Docker health: PASSED"
