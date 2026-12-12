from psycopg.rows import dict_row

from app.database import get_db_connection


RATING_COLUMNS = """
    user_id,
    item_id,
    rating,
    created_at,
    updated_at
"""


def save_rating(user_id: int, item_id: str, rating: int):
    query = f"""
        INSERT INTO ratings (
            user_id,
            item_id,
            rating
        )
        VALUES (%s, %s, %s)

        ON CONFLICT (user_id, item_id)
        DO UPDATE SET
            rating = EXCLUDED.rating,
            updated_at = NOW()

        RETURNING {RATING_COLUMNS};
    """

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                query,
                (user_id, item_id, rating),
            )
            return cursor.fetchone()


def get_user_ratings(user_id: int):
    query = f"""
        SELECT {RATING_COLUMNS}
        FROM ratings
        WHERE user_id = %s
        ORDER BY created_at DESC, item_id;
    """

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query, (user_id,))
            return cursor.fetchall()


def delete_rating(user_id: int, item_id: str):
    query = """
        DELETE FROM ratings
        WHERE user_id = %s
        AND LOWER(item_id) = LOWER(%s)
        RETURNING item_id;
    """

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query, (user_id, item_id))
            return cursor.fetchone()
