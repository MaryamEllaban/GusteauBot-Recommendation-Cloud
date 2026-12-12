import argparse
import csv
import random
import re
import secrets
from collections import Counter, defaultdict
from decimal import Decimal
from pathlib import Path

from app.database import get_db_connection
from app.services.security import hash_password

from audit_rebuild_user_mapping import (
    SEED_100,
    SEED_900,
    read_csv,
    make_balanced_profiles,
    make_extension_profiles,
    assign_preferences,
    generate_ratings,
    signature,
)

ROOT = Path(__file__).resolve().parents[1]

RATINGS_FILE = ROOT / "datasets/processed/ratings.csv"
MENU_FILE = ROOT / "datasets/raw/menu_catalog.csv"
METADATA_FILE = ROOT / "datasets/processed/menu_metadata.csv"
MAPPING_FILE = ROOT / "reports/import_audit/csv_user_to_username.csv"


def parse_price(price):
    numbers = re.findall(r"\d+(?:\.\d+)?", str(price))
    if not numbers:
        raise ValueError(f"Cannot parse price: {price}")

    values = [Decimal(number) for number in numbers]

    if len(values) == 1:
        return values[0], values[0]

    return min(values), max(values)


def prepare_data():
    for path in (RATINGS_FILE, MENU_FILE, METADATA_FILE, MAPPING_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required file missing: {path}")

    menu_rows = read_csv(MENU_FILE)
    metadata_rows = read_csv(METADATA_FILE)
    csv_ratings = read_csv(RATINGS_FILE)
    mapping_rows = read_csv(MAPPING_FILE)

    if len(menu_rows) != 134:
        raise RuntimeError(f"Expected 134 menu items, got {len(menu_rows)}")

    if len(metadata_rows) != 134:
        raise RuntimeError("Expected exactly 134 metadata rows.")

    if len(csv_ratings) != 22490:
        raise RuntimeError(
            f"Expected 22,490 ratings, got {len(csv_ratings)}"
        )

    if len(mapping_rows) != 1000:
        raise RuntimeError(
            f"Expected 1,000 mapping rows, got {len(mapping_rows)}"
        )

    menu_items = sorted(
        [
            {
                "item_id": row["item_id"].strip(),
                "category": row["category"].strip(),
            }
            for row in menu_rows
        ],
        key=lambda item: item["item_id"],
    )

    metadata = {
        row["item_id"].strip(): row
        for row in metadata_rows
    }

    item_ids = {item["item_id"] for item in menu_items}

    if len(item_ids) != 134 or set(metadata) != item_ids:
        raise RuntimeError("Menu and metadata item IDs do not match.")

    categories = sorted({item["category"] for item in menu_items})

    # Reconstruct the original 100 users.
    rng100 = random.Random(SEED_100)
    profiles100 = make_balanced_profiles(rng100)

    for profile in profiles100:
        profile["preferences"] = assign_preferences(
            profile, categories, rng100
        )

    ratings100 = generate_ratings(
        profiles100, menu_items, metadata, rng100
    )

    # Reconstruct the additional 900 users.
    rng900 = random.Random(SEED_900)
    profiles900 = make_extension_profiles(rng900)

    for profile in profiles900:
        profile["preferences"] = assign_preferences(
            profile, categories, rng900
        )

    ratings900 = generate_ratings(
        profiles900, menu_items, metadata, rng900
    )

    profiles = profiles100 + profiles900
    generated_ratings = ratings100 + ratings900

    if len(profiles) != 1000 or len(generated_ratings) != 22490:
        raise RuntimeError("Reconstructed dataset totals are incorrect.")

    profiles_by_username = {
        profile["username"]: profile for profile in profiles
    }

    if len(profiles_by_username) != 1000:
        raise RuntimeError("Duplicate generated usernames.")

    generated_by_user = defaultdict(list)
    for row in generated_ratings:
        generated_by_user[row["username"]].append(row)

    signature_to_username = {}
    for username, rows in generated_by_user.items():
        sig = signature(rows)
        if sig in signature_to_username:
            raise RuntimeError("Duplicate generated user signatures.")
        signature_to_username[sig] = username

    csv_by_user = defaultdict(list)
    for row in csv_ratings:
        csv_by_user[row["user_id"]].append(row)

    if len(csv_by_user) != 1000:
        raise RuntimeError("CSV must contain exactly 1,000 users.")

    csv_id_to_username = {}
    username_to_csv_id = {}

    for row in mapping_rows:
        csv_id = row["csv_user_id"]
        username = row["username"]

        if csv_id in csv_id_to_username:
            raise RuntimeError(f"Duplicate CSV user ID: {csv_id}")

        if username in username_to_csv_id:
            raise RuntimeError(f"Duplicate mapped username: {username}")

        if username not in profiles_by_username:
            raise RuntimeError(f"Unknown mapped username: {username}")

        csv_id_to_username[csv_id] = username
        username_to_csv_id[username] = csv_id

        user_rows = csv_by_user.get(csv_id, [])

        if len(user_rows) != int(row["rating_count"]):
            raise RuntimeError(
                f"Rating count mismatch for CSV user {csv_id}"
            )

        if signature(user_rows) != signature(
            generated_by_user[username]
        ):
            raise RuntimeError(
                f"Rating signature mismatch for {username}"
            )

        if signature_to_username.get(signature(user_rows)) != username:
            raise RuntimeError(
                f"Mapping verification failed for {username}"
            )

    if len(csv_id_to_username) != 1000:
        raise RuntimeError("Incomplete CSV-to-username mapping.")

    if set(csv_by_user) != set(csv_id_to_username):
        raise RuntimeError("CSV user IDs and mapping IDs differ.")

    ratings_by_username = defaultdict(list)

    for row in csv_ratings:
        username = csv_id_to_username[row["user_id"]]
        item_id = row["item_id"].strip()
        rating = int(row["rating"])

        if item_id not in item_ids:
            raise RuntimeError(f"Unknown rated item: {item_id}")

        if rating < 1 or rating > 5:
            raise RuntimeError(f"Invalid rating: {rating}")

        ratings_by_username[username].append((item_id, rating))

    if sum(map(len, ratings_by_username.values())) != 22490:
        raise RuntimeError("Final mapped rating count is incorrect.")

    if set(ratings_by_username) != set(profiles_by_username):
        raise RuntimeError("Not all generated users have ratings.")

    # Prepare menu rows.
    prepared_menu = []

    for row in menu_rows:
        price = row["price_egp"].strip()
        price_min, price_max = parse_price(price)
        source_page = row["source_page"].strip()

        prepared_menu.append((
            row["item_id"].strip(),
            row["name_en"].strip(),
            row["name_ar"].strip() or None,
            row["category"].strip(),
            price,
            price_min,
            price_max,
            row["description"].strip() or None,
            int(source_page) if source_page else None,
            row["notes"].strip() or None,
        ))

    return (
        profiles_by_username,
        ratings_by_username,
        prepared_menu,
    )


def check_database(cursor):
    cursor.execute("SELECT COUNT(*) FROM users")
    users = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM menu_items")
    menu = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM user_preferences")
    preferences = cursor.fetchone()[0]

    cursor.execute("SELECT COUNT(*) FROM ratings")
    ratings = cursor.fetchone()[0]

    cursor.execute(
        "SELECT COUNT(*) FROM users WHERE is_synthetic = TRUE"
    )
    synthetic_users = cursor.fetchone()[0]

    cursor.execute(
        "SELECT COUNT(*) FROM users WHERE is_synthetic = FALSE"
    )
    real_users = cursor.fetchone()[0]

    actual = {
        "users": users,
        "real_users": real_users,
        "synthetic_users": synthetic_users,
        "menu_items": menu,
        "preferences": preferences,
        "ratings": ratings,
    }

    expected = {
        "users": 2,
        "real_users": 2,
        "synthetic_users": 0,
        "menu_items": 0,
        "preferences": 0,
        "ratings": 0,
    }

    if actual != expected:
        raise RuntimeError(
            "Production database is not in the expected empty state. "
            f"Expected {expected}; found {actual}. "
            "No data was imported."
        )

    cursor.execute(
        """
        SELECT username, is_synthetic, is_active
        FROM users
        ORDER BY username
        """
    )
    existing = cursor.fetchall()

    if len(existing) != 2 or any(
        row[1] is not False or row[2] is not True
        for row in existing
    ):
        raise RuntimeError(
            "Existing real accounts failed the safety check."
        )

    return actual


def apply_import(profiles, ratings_by_username, menu_rows):
    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                LOCK TABLE
                    users,
                    menu_items,
                    user_preferences,
                    ratings
                IN SHARE ROW EXCLUSIVE MODE
                """
            )

            before = check_database(cursor)
            print("Database safety check: PASS")

            cursor.executemany(
                """
                INSERT INTO menu_items (
                    item_id, name_en, name_ar, category,
                    price_egp, price_min_egp, price_max_egp,
                    description, source_page, notes
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                menu_rows,
            )

            print("Inserted menu items:", len(menu_rows))

            database_user_ids = {}

            for username in sorted(profiles):
                profile = profiles[username]
                temporary_password = secrets.token_urlsafe(32)

                try:
                    password_hash = hash_password(temporary_password)
                finally:
                    del temporary_password

                cursor.execute(
                    """
                    INSERT INTO users (
                        username,
                        email,
                        password_hash,
                        age_group,
                        gender,
                        is_synthetic,
                        is_active
                    )
                    VALUES (%s, %s, %s, %s, %s, TRUE, TRUE)
                    RETURNING user_id
                    """,
                    (
                        profile["username"],
                        profile["email"],
                        password_hash,
                        profile["age_group"],
                        profile["gender"],
                    ),
                )

                database_user_ids[username] = cursor.fetchone()[0]

            preference_rows = []

            for username, profile in profiles.items():
                pref = profile["preferences"]

                preference_rows.append((
                    database_user_ids[username],
                    pref["budget_min_egp"],
                    pref["budget_max_egp"],
                    pref["preferred_categories"],
                    pref["dietary_preferences"],
                    pref["preferred_language"],
                    pref["preferred_cuisines"],
                ))

            cursor.executemany(
                """
                INSERT INTO user_preferences (
                    user_id,
                    budget_min_egp,
                    budget_max_egp,
                    preferred_categories,
                    dietary_preferences,
                    preferred_language,
                    preferred_cuisines
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                """,
                preference_rows,
            )

            rating_rows = []

            for username, user_ratings in ratings_by_username.items():
                database_user_id = database_user_ids[username]

                for item_id, rating in user_ratings:
                    rating_rows.append((
                        database_user_id,
                        item_id,
                        rating,
                    ))

            cursor.executemany(
                """
                INSERT INTO ratings (user_id, item_id, rating)
                VALUES (%s, %s, %s)
                """,
                rating_rows,
            )

            cursor.execute("SELECT COUNT(*) FROM users")
            final_users = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM menu_items")
            final_menu = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM user_preferences")
            final_preferences = cursor.fetchone()[0]

            cursor.execute("SELECT COUNT(*) FROM ratings")
            final_ratings = cursor.fetchone()[0]

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM users
                WHERE is_synthetic = TRUE
                """
            )
            final_synthetic = cursor.fetchone()[0]

            expected_final = (1002, 134, 1000, 22490, 1000)
            actual_final = (
                final_users,
                final_menu,
                final_preferences,
                final_ratings,
                final_synthetic,
            )

            if actual_final != expected_final:
                raise RuntimeError(
                    "Post-import verification failed. "
                    f"Expected {expected_final}; got {actual_final}"
                )

            cursor.execute(
                """
                SELECT COUNT(*)
                FROM users
                WHERE is_synthetic = FALSE
                """
            )

            if cursor.fetchone()[0] != before["real_users"]:
                raise RuntimeError("Real account count changed!")

    print("\nIMPORT TRANSACTION COMMITTED")
    print("Users:", final_users)
    print("Synthetic users:", final_synthetic)
    print("Menu items:", final_menu)
    print("Preferences:", final_preferences)
    print("Ratings:", final_ratings)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Commit the production database import.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("GUSTEAUBOT PRODUCTION DATA IMPORT")
    print("=" * 60)

    profiles, ratings_by_username, menu_rows = prepare_data()

    print("Dataset reconstruction: PASS")
    print("Users verified:", len(profiles))
    print("Ratings verified:", sum(map(len, ratings_by_username.values())))
    print("Menu items verified:", len(menu_rows))
    print("User mappings verified: 1000 / 1000")
    print("Rating signatures verified: 1000 / 1000")

    if not args.apply:
        with get_db_connection() as connection:
            with connection.cursor() as cursor:
                current = check_database(cursor)

        print("\nDATABASE DRY RUN: PASS")
        print("Current database:", current)
        print("\nNo database changes were made.")
        print("To perform the import, use --apply after reviewing.")
        return

    print("\nAPPLY MODE: database will be modified.")
    apply_import(profiles, ratings_by_username, menu_rows)


if __name__ == "__main__":
    main()
