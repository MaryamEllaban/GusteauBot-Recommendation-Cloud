from psycopg.rows import dict_row

from app.database import get_db_connection
from app.services.security import hash_password


USER_COLUMNS = """
    user_id,
    username,
    email,
    age_group,
    gender,
    is_active,
    created_at
"""


def create_user(username, email, password, age_group=None, gender=None):
    query = f"""
        INSERT INTO users (
            username,
            email,
            password_hash,
            age_group,
            gender
        )
        VALUES (%s, %s, %s, %s, %s)
        RETURNING {USER_COLUMNS};
    """

    hashed_password = hash_password(password)

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(
                query,
                (
                    username.strip(),
                    email.strip().lower(),
                    hashed_password,
                    age_group,
                    gender,
                ),
            )
            return cursor.fetchone()


def get_user_by_email(email):
    query = f"""
        SELECT {USER_COLUMNS}, password_hash
        FROM users
        WHERE LOWER(email) = LOWER(%s);
    """

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query, (email.strip(),))
            return cursor.fetchone()


def get_user_by_id(user_id):
    query = f"""
        SELECT {USER_COLUMNS}
        FROM users
        WHERE user_id = %s;
    """

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query, (user_id,))
            return cursor.fetchone()
