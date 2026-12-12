import argparse
import csv
import random
import secrets
import sys
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.database import get_db_connection
from app.services.security import hash_password


SEED = 20261210
TARGET_USERS = 100

METADATA_FILE = ROOT / "datasets/processed/menu_metadata.csv"


def make_balanced_profiles(rng):
    age_groups = (
        ["18-25"] * 20
        + ["26-35"] * 20
        + ["36-45"] * 20
        + ["46-55"] * 20
        + ["56+"] * 20
    )

    genders = (
        ["Female"] * 48
        + ["Male"] * 48
        + ["Undisclosed"] * 4
    )

    dietary_profiles = (
        ["Omnivore"] * 55
        + ["Vegetarian"] * 20
        + ["Vegan"] * 8
        + ["Pescatarian"] * 12
        + ["Flexible"] * 5
    )

    budget_levels = (
        ["Budget"] * 30
        + ["Medium"] * 50
        + ["High"] * 20
    )

    for values in (
        age_groups,
        genders,
        dietary_profiles,
        budget_levels,
    ):
        rng.shuffle(values)

    return [
        {
            "username": f"synthetic_user_{i:03d}",
            "email": f"synthetic_user_{i:03d}@gusteaubot.test",
            "age_group": age_groups[i - 1],
            "gender": genders[i - 1],
            "diet": dietary_profiles[i - 1],
            "budget_level": budget_levels[i - 1],
        }
        for i in range(1, TARGET_USERS + 1)
    ]


def assign_preferences(profile, categories, rng):
    cuisines = [
        "Egyptian",
        "Middle Eastern",
        "Italian",
        "Asian",
        "American",
        "Mediterranean",
        "Other",
    ]

    preferred_categories = rng.sample(
        categories,
        k=rng.randint(2, min(4, len(categories))),
    )

    preferred_cuisines = rng.sample(
        cuisines,
        k=rng.randint(1, 3),
    )

    budgets = {
        "Budget": (50, 150),
        "Medium": (100, 300),
        "High": (250, 800),
    }

    budget_min, budget_max = budgets[profile["budget_level"]]

    return {
        "budget_min_egp": budget_min,
        "budget_max_egp": budget_max,
        "preferred_categories": preferred_categories,
        "dietary_preferences": [profile["diet"]],
        "preferred_cuisines": preferred_cuisines,
        "preferred_language": rng.choices(
            ["en", "ar"],
            weights=[80, 20],
            k=1,
        )[0],
    }


def load_metadata():
    if not METADATA_FILE.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {METADATA_FILE}"
        )

    with METADATA_FILE.open(
        "r",
        encoding="utf-8-sig",
        newline="",
    ) as file:
        rows = list(csv.DictReader(file))

    metadata = {
        row["item_id"]: row
        for row in rows
    }

    if len(metadata) != len(rows):
        raise ValueError("Duplicate item IDs in menu metadata.")

    return metadata


def generate_ratings(profiles, menu_items, metadata, rng):
    ratings = []

    item_bias = {
        item["item_id"]: rng.uniform(-0.45, 0.45)
        for item in menu_items
    }

    for profile in profiles:
        count = rng.randint(15, 30)
        selected_items = rng.sample(menu_items, count)

        preferences = profile["preferences"]

        for item in selected_items:
            item_metadata = metadata[item["item_id"]]

            score = 3.2

            if item["category"] in preferences["preferred_categories"]:
                score += 0.65
            else:
                score -= 0.10

            cuisine = item_metadata.get("cuisine", "unknown")

            normalized_cuisine = {
                "Italian-style": "Italian",
            }.get(cuisine, cuisine)

            if (
                normalized_cuisine
                and normalized_cuisine != "unknown"
                and normalized_cuisine in preferences["preferred_cuisines"]
            ):
                score += 0.45

            score += item_bias[item["item_id"]]
            score += rng.gauss(0, 0.9)

            rating = max(1, min(5, round(score)))

            ratings.append({
                "username": profile["username"],
                "item_id": item["item_id"],
                "rating": rating,
            })

    return ratings


def validate_identity_conflicts(cursor, profiles):
    usernames = [p["username"] for p in profiles]
    emails = [p["email"] for p in profiles]

    cursor.execute(
        """
        SELECT user_id, username, email, is_synthetic
        FROM users
        WHERE username = ANY(%s)
           OR email = ANY(%s);
        """,
        (usernames, emails),
    )

    expected_emails = {
        p["username"]: p["email"]
        for p in profiles
    }

    expected_usernames = {
        p["email"]: p["username"]
        for p in profiles
    }

    for row in cursor.fetchall():
        if not row["is_synthetic"]:
            raise RuntimeError(
                "Safety stop: a generated username or email "
                "belongs to a non-synthetic account."
            )

        if (
            row["username"] not in expected_emails
            or expected_emails[row["username"]] != row["email"]
        ):
            raise RuntimeError(
                "Safety stop: an existing synthetic username "
                "has a different email."
            )

        if (
            row["email"] not in expected_usernames
            or expected_usernames[row["email"]] != row["username"]
        ):
            raise RuntimeError(
                "Safety stop: an existing synthetic email "
                "has a different username."
            )


def save_to_database(profiles, ratings):
    from psycopg.rows import dict_row

    with get_db_connection() as connection:
        with connection.cursor(row_factory=dict_row) as cursor:
            validate_identity_conflicts(cursor, profiles)

            user_ids = {}

            for profile in profiles:
                cursor.execute(
                    """
                    SELECT user_id
                    FROM users
                    WHERE username = %s
                      AND email = %s
                      AND is_synthetic = TRUE;
                    """,
                    (profile["username"], profile["email"]),
                )

                existing = cursor.fetchone()

                if existing:
                    user_id = existing["user_id"]

                    cursor.execute(
                        """
                        UPDATE users
                        SET age_group = %s,
                            gender = %s,
                            is_active = FALSE
                        WHERE user_id = %s
                          AND is_synthetic = TRUE;
                        """,
                        (
                            profile["age_group"],
                            profile["gender"],
                            user_id,
                        ),
                    )

                else:
                    temporary_password = secrets.token_urlsafe(32)
                    password_hash = hash_password(temporary_password)

                    # The plaintext password is never stored or displayed.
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

                    user_id = cursor.fetchone()["user_id"]

                user_ids[profile["username"]] = user_id

                preferences = profile["preferences"]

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
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (user_id)
                    DO UPDATE SET
                        budget_min_egp = EXCLUDED.budget_min_egp,
                        budget_max_egp = EXCLUDED.budget_max_egp,
                        preferred_categories = EXCLUDED.preferred_categories,
                        dietary_preferences = EXCLUDED.dietary_preferences,
                        preferred_cuisines = EXCLUDED.preferred_cuisines,
                        preferred_language = EXCLUDED.preferred_language,
                        updated_at = NOW();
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
                user_id = user_ids[rating["username"]]

                cursor.execute(
                    """
                    INSERT INTO ratings (
                        user_id,
                        item_id,
                        rating
                    )
                    VALUES (%s, %s, %s)
                    ON CONFLICT (user_id, item_id)
                    DO UPDATE SET
                        rating = EXCLUDED.rating,
                        updated_at = NOW();
                    """,
                    (
                        user_id,
                        rating["item_id"],
                        rating["rating"],
                    ),
                )

    print("\nDatabase transaction completed successfully.")


def main():
    parser = argparse.ArgumentParser(
        description="Generate reproducible synthetic recommendation data."
    )

    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write generated data to PostgreSQL. Without this flag, run a dry run.",
    )

    args = parser.parse_args()

    rng = random.Random(SEED)

    profiles = make_balanced_profiles(rng)

    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT item_id, category
                FROM menu_items
                ORDER BY item_id;
                """
            )

            menu_items = [
                {"item_id": row[0], "category": row[1]}
                for row in cursor.fetchall()
            ]

    metadata = load_metadata()

    menu_ids = {item["item_id"] for item in menu_items}

    if menu_ids != set(metadata):
        raise ValueError(
            "Menu item IDs in PostgreSQL do not match metadata CSV."
        )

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

    print("\nSynthetic Dataset Preview")
    print("-------------------------")
    print(f"Random seed: {SEED}")
    print(f"Users to generate: {len(profiles)}")
    print(f"Menu items available: {len(menu_items)}")
    print(f"Ratings to generate: {len(ratings)}")

    print("\nAge distribution:")
    print(dict(Counter(p["age_group"] for p in profiles)))

    print("\nGender distribution:")
    print(dict(Counter(p["gender"] for p in profiles)))

    print("\nDietary distribution:")
    print(dict(Counter(p["diet"] for p in profiles)))

    print("\nBudget distribution:")
    print(dict(Counter(p["budget_level"] for p in profiles)))

    print("\nRatings distribution:")
    print(dict(sorted(Counter(r["rating"] for r in ratings).items())))

    print("\nRatings per user:")
    rating_counts = Counter(r["username"] for r in ratings)
    print(
        f"Minimum: {min(rating_counts.values())}, "
        f"Maximum: {max(rating_counts.values())}"
    )

    print("\nMode:")
    if args.apply:
        print("APPLY: data will be written to PostgreSQL.")
        save_to_database(profiles, ratings)
    else:
        print("DRY RUN: database was not modified.")
        print("Use --apply only after reviewing this preview.")


if __name__ == "__main__":
    main()
