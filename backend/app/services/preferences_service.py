from psycopg.rows import dict_row

from app.database import get_db_connection


PREFERENCE_COLUMNS = """
    user_id,
    budget_min_egp,
    budget_max_egp,
    preferred_categories,
    dietary_preferences,
    preferred_language
"""


def get_user_preferences(user_id: int):
    query = f"""
        SELECT {PREFERENCE_COLUMNS}
        FROM user_preferences
        WHERE user_id = %s;
    """

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query, (user_id,))
            preferences = cursor.fetchone()

    if preferences is None:
        return {
            "user_id": user_id,
            "budget_min_egp": None,
            "budget_max_egp": None,
            "preferred_categories": [],
            "dietary_preferences": [],
            "preferred_language": "en",
        }

    return preferences


def save_user_preferences(user_id: int, preferences):
    data = preferences.model_dump()

    query = f"""
        INSERT INTO user_preferences (
            user_id,
            budget_min_egp,
            budget_max_egp,
            preferred_categories,
            dietary_preferences,
            preferred_language
        )
        VALUES (%s, %s, %s, %s, %s, %s)

        ON CONFLICT (user_id)
        DO UPDATE SET
            budget_min_egp = EXCLUDED.budget_min_egp,
            budget_max_egp = EXCLUDED.budget_max_egp,
            preferred_categories = EXCLUDED.preferred_categories,
            dietary_preferences = EXCLUDED.dietary_preferences,
            preferred_language = EXCLUDED.preferred_language,
            updated_at = NOW()

        RETURNING {PREFERENCE_COLUMNS};
    """

    values = (
        user_id,
        data["budget_min_egp"],
        data["budget_max_egp"],
        data["preferred_categories"],
        data["dietary_preferences"],
        data["preferred_language"],
    )

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query, values)
            return cursor.fetchone()
