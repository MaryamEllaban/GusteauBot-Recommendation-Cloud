from app.database import get_db_connection
from psycopg.rows import dict_row


MENU_COLUMNS = """
    item_id,
    name_en,
    name_ar,
    category,
    price_egp,
    description,
    source_page,
    notes
"""


def load_menu():
    query = f"""
        SELECT {MENU_COLUMNS}
        FROM menu_items
        ORDER BY item_id;
    """

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query)
            return cursor.fetchall()


def get_all_menu_items(category=None, search=None):
    query = f"SELECT {MENU_COLUMNS} FROM menu_items"
    conditions = []
    params = []

    if category:
        conditions.append("LOWER(category) = LOWER(%s)")
        params.append(category)

    if search is not None:
        search = search.strip()
        pattern = f"%{search}%"

        conditions.append("""
            (
                name_en ILIKE %s
                OR COALESCE(name_ar, '') ILIKE %s
                OR COALESCE(description, '') ILIKE %s
            )
        """)
        params.extend([pattern, pattern, pattern])

    if conditions:
        query += " WHERE " + " AND ".join(conditions)

    if search is not None:
        pattern = f"%{search}%"
        query += """
            ORDER BY
                CASE
                    WHEN name_en ILIKE %s
                    OR COALESCE(name_ar, '') ILIKE %s
                    THEN 0
                    ELSE 1
                END,
                item_id
        """
        params.extend([pattern, pattern])
    else:
        query += " ORDER BY item_id"

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query, params)
            return cursor.fetchall()


def get_menu_categories():
    query = """
        SELECT DISTINCT category
        FROM menu_items
        WHERE category IS NOT NULL AND category <> ''
        ORDER BY category;
    """

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(query)
            return [row[0] for row in cursor.fetchall()]


def get_menu_item_by_id(item_id):
    query = f"""
        SELECT {MENU_COLUMNS}
        FROM menu_items
        WHERE LOWER(item_id) = LOWER(%s);
    """

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            cursor.execute(query, (item_id,))
            return cursor.fetchone()
