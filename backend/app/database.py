import psycopg

from app.config import get_setting, get_required_setting


def get_db_connection():
    return psycopg.connect(
        host=get_setting("POSTGRES_HOST", "127.0.0.1"),
        port=int(get_setting("POSTGRES_PORT", "5433")),
        dbname=get_setting("POSTGRES_DB", "gusteau_db"),
        user=get_setting("POSTGRES_USER", "gusteau_user"),
        password=get_required_setting("POSTGRES_PASSWORD"),
    )
