
import argparse
import random
import secrets
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from psycopg.rows import dict_row

from app.database import get_db_connection
from app.services.security import hash_password

from generate_synthetic_users import (
    assign_preferences,
    generate_ratings,
    load_metadata,
)


SEED = 20261211

FIRST_NEW_USER = 101
LAST_NEW_USER = 1000
NEW_USER_COUNT = 900

EXPECTED_OLD_USERS = 100
EXPECTED_OLD_RATINGS = 2283

AGE_QUOTAS = {
    "18-25": 180,
    "26-35": 180,
    "36-45": 180,
    "46-55": 180,
    "56+": 180,
}

GENDER_QUOTAS = {
    "Female": 432,
    "Male": 432,
    "Undisclosed": 36,
}

DIET_QUOTAS = {
    "Omnivore": 495,
    "Vegetarian": 180,
    "Vegan": 72,
    "Pescatarian": 108,
    "Flexible": 45,
}

BUDGET_QUOTAS = {
    "Budget": 270,
    "Medium": 450,
    "High": 180,
}

BUDGET_RANGES = {
    "Budget": (50, 150),
    "Medium": (100, 300),
    "High": (250, 800),
}


def make_extension_profiles(rng):
    age_groups = [
        value
        for value, count in AGE_QUOTAS.items()
        for _ in range(count)
    ]

    genders = [
        value
        for value, count in GENDER_QUOTAS.items()
        for _ in range(count)
    ]

    diets = [
        value
        for value, count in DIET_QUOTAS.items()
        for _ in range(count)
    ]

    budgets = [
        value
        for value, count in BUDGET_QUOTAS.items()
        for _ in range(count)
    ]

    for values in (age_groups, genders, diets, budgets):
        rng.shuffle(values)

    profiles = []

    for index in range(NEW_USER_COUNT):
        user_number = FIRST_NEW_USER + index

        profiles.append({
            "username": f"synthetic_user_{user_number:03d}",
            "email": (
                f"synthetic_user_{user_number:03d}"
                "@gusteaubot.test"
            ),
            "age_group": age_groups[index],
            "gender": genders[index],
            "diet": diets[index],
            "budget_level": budgets[index],
        })

    return profiles


def validate_old_dataset(cursor):
    print("\nChecking existing synthetic dataset...")

    cursor.execute(
        """
        SELECT
            user_id,
            username,
            email,
            age_group,
            gender,
            is_active
        FROM users
        WHERE is_synthetic = TRUE
        ORDER BY username;
        """
    )

    old_users = cursor.fetchall()

    expected_usernames = {
        f"synthetic_user_{i:03d}"
        for i in range(1, 101)
    }

    actual_usernames = {
        user["username"]
        for user in old_users
    }

    if len(old_users) != EXPECTED_OLD_USERS:
        raise RuntimeError(
            f"Safety stop: expected {EXPECTED_OLD_USERS} old "
            f"synthetic users, found {len(old_users)}."
        )

    if actual_usernames != expected_usernames:
        raise RuntimeError(
            "Safety stop: existing synthetic usernames do not "
            "match synthetic_user_001 through synthetic_user_100."
        )

    if any(user["is_active"] for user in old_users):
        raise RuntimeError(
            "Safety stop: an existing synthetic user is active."
        )

    age_counts = Counter(
        user["age_group"] for user in old_users
    )

    gender_counts = Counter(
        user["gender"] for user in old_users
    )

    expected_old_age = {
        "18-25": 20,
        "26-35": 20,
        "36-45": 20,
        "46-55": 20,
        "56+": 20,
    }

    expected_old_gender = {
        "Female": 48,
        "Male": 48,
        "Undisclosed": 4,
    }

    if dict(age_counts) != expected_old_age:
        raise RuntimeError(
            f"Safety stop: old age distribution changed: {age_counts}"
        )

    if dict(gender_counts) != expected_old_gender:
        raise RuntimeError(
            f"Safety stop: old gender distribution changed: {gender_counts}"
        )

    cursor.execute(
        """
        SELECT
            p.dietary_preferences,
            p.budget_min_egp,
            p.budget_max_egp
        FROM users u
        JOIN user_preferences p USING (user_id)
        WHERE u.is_synthetic = TRUE;
        """
    )

    preference_rows = cursor.fetchall()

    if len(preference_rows) != EXPECTED_OLD_USERS:
        raise RuntimeError(
            "Safety stop: not all old synthetic users have "
            "a preference profile."
        )

    diet_counts = Counter()
    budget_counts = Counter()

    for row in preference_rows:
        for diet in row["dietary_preferences"]:
            diet_counts[diet] += 1

        budget_key = (
            float(row["budget_min_egp"]),
            float(row["budget_max_egp"]),
        )

        budget_counts[budget_key] += 1

    expected_old_diets = {
        "Omnivore": 55,
        "Vegetarian": 20,
        "Vegan": 8,
        "Pescatarian": 12,
        "Flexible": 5,
    }

    expected_old_budgets = {
        (50.0, 150.0): 30,
        (100.0, 300.0): 50,
        (250.0, 800.0): 20,
    }

    if dict(diet_counts) != expected_old_diets:
        raise RuntimeError(
            f"Safety stop: old dietary distribution changed: {diet_counts}"
        )

    if dict(budget_counts) != expected_old_budgets:
        raise RuntimeError(
            f"Safety stop: old budget distribution changed: {budget_counts}"
        )

    cursor.execute(
        """
        SELECT
            COUNT(*) AS total_ratings,
            COUNT(DISTINCT user_id) AS users_with_ratings
        FROM ratings
        WHERE user_id IN (
            SELECT user_id
            FROM users
            WHERE is_synthetic = TRUE
        );
        """
    )

    rating_stats = cursor.fetchone()

    if rating_stats["total_ratings"] != EXPECTED_OLD_RATINGS:
        raise RuntimeError(
            "Safety stop: expected 2283 old ratings, found "
            f"{rating_stats['total_ratings']}."
        )

    if rating_stats["users_with_ratings"] != EXPECTED_OLD_USERS:
        raise RuntimeError(
            "Safety stop: old ratings are not distributed across "
            "all 100 existing synthetic users."
        )

    print("Existing 100 synthetic users: VERIFIED")
    print("Existing demographics: VERIFIED")
    print("Existing preferences: VERIFIED")
    print("Existing 2,283 ratings: VERIFIED")
    print("No existing user will be updated.")


def load_menu_items(cursor):
    cursor.execute(
        """
        SELECT item_id, category
        FROM menu_items
        ORDER BY item_id;
        """
    )

    return [
        {
            "item_id": row["item_id"],
            "category": row["category"],
        }
        for row in cursor.fetchall()
    ]


def validate_new_identities(cursor, profiles):
    usernames = [p["username"] for p in profiles]
    emails = [p["email"] for p in profiles]

    cursor.execute(
        """
        SELECT username, email, is_synthetic
        FROM users
        WHERE username = ANY(%s)
           OR email = ANY(%s);
        """,
        (usernames, emails),
    )

    conflicts = cursor.fetchall()

    if conflicts:
        examples = [
            f"{row['username']} / {row['email']}"
            for row in conflicts[:5]
        ]

        raise RuntimeError(
            "Safety stop: one or more new usernames or emails "
            "already exist. No records were inserted. "
            f"Examples: {examples}"
        )


def prepare_dataset():
    rng = random.Random(SEED)

    profiles = make_extension_profiles(rng)

    metadata = load_metadata()

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            validate_old_dataset(cursor)

            menu_items = load_menu_items(cursor)

            menu_ids = {
                item["item_id"]
                for item in menu_items
            }

            if menu_ids != set(metadata):
                raise RuntimeError(
                    "Menu item IDs in PostgreSQL do not match "
                    "the metadata CSV."
                )

            validate_new_identities(cursor, profiles)

    categories = sorted({
        item["category"]
        for item in menu_items
    })

    for profile in profiles:
        profile["preferences"] = assign_preferences(
            profile,
            categories,
            rng,
        )

    ratings = generate_ratings(
        profiles,
        menu_items,
        metadata,
        rng,
    )

    return profiles, ratings, menu_items


def print_preview(profiles, ratings, menu_items):
    print("\n" + "=" * 55)
    print("SYNTHETIC USER EXTENSION - PREVIEW")
    print("=" * 55)

    print(f"Random seed: {SEED}")
    print(f"New users: {len(profiles)}")
    print(f"Username range: synthetic_user_101 to synthetic_user_1000")
    print(f"Available menu items: {len(menu_items)}")
    print(f"New ratings: {len(ratings)}")

    print("\nNew age distribution:")
    print(dict(sorted(Counter(
        p["age_group"] for p in profiles
    ).items())))

    print("\nNew gender distribution:")
    print(dict(sorted(Counter(
        p["gender"] for p in profiles
    ).items())))

    print("\nNew dietary distribution:")
    print(dict(sorted(Counter(
        p["diet"] for p in profiles
    ).items())))

    print("\nNew budget distribution:")
    print(dict(sorted(Counter(
        p["budget_level"] for p in profiles
    ).items())))

    print("\nNew ratings distribution:")
    print(dict(sorted(Counter(
        r["rating"] for r in ratings
    ).items())))

    rating_counts = Counter(
        r["username"] for r in ratings
    )

    print("\nRatings per new user:")
    print(f"Minimum: {min(rating_counts.values())}")
    print(f"Maximum: {max(rating_counts.values())}")
    print(f"Users with ratings: {len(rating_counts)}")

    print("\nExpected final database totals:")
    print("Synthetic users: 1,000")
    print("Regular users: 4")
    print("Total users: 1,004")
    print(f"Total ratings: {EXPECTED_OLD_RATINGS + len(ratings)}")

    print("\nSafety:")
    print("- Existing users are insert-only protected.")
    print("- Existing preferences will not be updated.")
    print("- Existing ratings will not be updated.")
    print("- Regular accounts will not be modified.")


def save_new_users(profiles, ratings):
    print("\nStarting database transaction...")

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:

            # Recheck all safety conditions immediately before insertion.
            validate_old_dataset(cursor)
            validate_new_identities(cursor, profiles)

            user_ids = {}

            for profile in profiles:
                temporary_password = secrets.token_urlsafe(32)
                password_hash = hash_password(temporary_password)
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
                    VALUES (%s, %s, %s, %s, %s, TRUE, FALSE)
                    RETURNING user_id;
                    """,
                    (
                        profile["username"],
                        profile["email"],
                        password_hash,
                        profile["age_group"],
                        profile["gender"],
                    ),
                )

                user_ids[profile["username"]] = (
                    cursor.fetchone()["user_id"]
                )

            for profile in profiles:
                preferences = profile["preferences"]
                user_id = user_ids[profile["username"]]

                cursor.execute(
                    """
                    INSERT INTO user_preferences (
                        user_id,
                        budget_min_egp,
                        budget_max_egp,
                        preferred_categories,
                        dietary_preferences,
                        preferred_cuisines,
                        preferred_language
                    )
                    VALUES (%s, %s, %s, %s, %s, %s, %s);
                    """,
                    (
                        user_id,
                        preferences["budget_min_egp"],
                        preferences["budget_max_egp"],
                        preferences["preferred_categories"],
                        preferences["dietary_preferences"],
                        preferences["preferred_cuisines"],
                        preferences["preferred_language"],
                    ),
                )

            for rating in ratings:
                cursor.execute(
                    """
                    INSERT INTO ratings (
                        user_id,
                        item_id,
                        rating
                    )
                    VALUES (%s, %s, %s);
                    """,
                    (
                        user_ids[rating["username"]],
                        rating["item_id"],
                        rating["rating"],
                    ),
                )

    print("\nDatabase transaction committed successfully.")
    print("New synthetic users and ratings were inserted.")


def main():
    parser = argparse.ArgumentParser(
        description="Safely add synthetic users 101 through 1000."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Insert new users into PostgreSQL.",
    )

    args = parser.parse_args()

    profiles, ratings, menu_items = prepare_dataset()

    print_preview(profiles, ratings, menu_items)

    if args.apply:
        print("\nMODE: APPLY")
        save_new_users(profiles, ratings)
    else:
        print("\nMODE: DRY RUN")
        print("Database was not modified.")
        print("Review the preview before using --apply.")


if __name__ == "__main__":
    main()
