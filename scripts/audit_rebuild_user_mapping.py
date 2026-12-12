import csv
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

RATINGS_FILE = ROOT / "datasets/processed/ratings.csv"
MENU_FILE = ROOT / "datasets/raw/menu_catalog.csv"
METADATA_FILE = ROOT / "datasets/processed/menu_metadata.csv"

OUTPUT_DIR = ROOT / "reports/import_audit"
MAPPING_FILE = OUTPUT_DIR / "csv_user_to_username.csv"
REPORT_FILE = OUTPUT_DIR / "mapping_audit_report.json"

SEED_100 = 20261210
SEED_900 = 20261211


def read_csv(path):
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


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

    diets = (
        ["Omnivore"] * 55
        + ["Vegetarian"] * 20
        + ["Vegan"] * 8
        + ["Pescatarian"] * 12
        + ["Flexible"] * 5
    )

    budgets = (
        ["Budget"] * 30
        + ["Medium"] * 50
        + ["High"] * 20
    )

    for values in (age_groups, genders, diets, budgets):
        rng.shuffle(values)

    return [
        {
            "username": f"synthetic_user_{i:03d}",
            "email": f"synthetic_user_{i:03d}@gusteaubot.test",
            "age_group": age_groups[i - 1],
            "gender": genders[i - 1],
            "diet": diets[i - 1],
            "budget_level": budgets[i - 1],
        }
        for i in range(1, 101)
    ]


def make_extension_profiles(rng):
    quotas = [
        [("18-25", 180), ("26-35", 180), ("36-45", 180),
         ("46-55", 180), ("56+", 180)],
        [("Female", 432), ("Male", 432), ("Undisclosed", 36)],
        [("Omnivore", 495), ("Vegetarian", 180), ("Vegan", 72),
         ("Pescatarian", 108), ("Flexible", 45)],
        [("Budget", 270), ("Medium", 450), ("High", 180)],
    ]

    groups = []
    for quota in quotas:
        values = [
            value
            for value, count in quota
            for _ in range(count)
        ]
        rng.shuffle(values)
        groups.append(values)

    profiles = []
    for index in range(900):
        number = index + 101
        profiles.append({
            "username": f"synthetic_user_{number:03d}",
            "email": f"synthetic_user_{number:03d}@gusteaubot.test",
            "age_group": groups[0][index],
            "gender": groups[1][index],
            "diet": groups[2][index],
            "budget_level": groups[3][index],
        })

    return profiles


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
            ["en", "ar"], weights=[80, 20], k=1
        )[0],
    }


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


def signature(rows):
    return tuple(sorted(
        (row["item_id"], int(row["rating"]))
        for row in rows
    ))


def main():
    print("=" * 65)
    print("GUSTEAUBOT - USER MAPPING RECONSTRUCTION AUDIT")
    print("=" * 65)

    for path in (RATINGS_FILE, MENU_FILE, METADATA_FILE):
        if not path.is_file():
            raise FileNotFoundError(f"Required file missing: {path}")

    menu_rows = read_csv(MENU_FILE)
    metadata_rows = read_csv(METADATA_FILE)
    csv_rows = read_csv(RATINGS_FILE)

    menu_items = sorted(
        [
            {
                "item_id": row["item_id"],
                "category": row["category"],
            }
            for row in menu_rows
        ],
        key=lambda x: x["item_id"],
    )

    metadata = {
        row["item_id"]: row
        for row in metadata_rows
    }

    if len(menu_items) != 134 or len(metadata) != 134:
        raise RuntimeError("Menu/metadata must contain exactly 134 items.")

    if {x["item_id"] for x in menu_items} != set(metadata):
        raise RuntimeError("Menu IDs and metadata IDs do not match.")

    categories = sorted({item["category"] for item in menu_items})

    print(f"Menu items: {len(menu_items)}")
    print(f"Categories: {len(categories)}")
    print(f"CSV ratings: {len(csv_rows)}")

    # Reconstruct users 1-100 using the original generator seed.
    rng100 = random.Random(SEED_100)
    profiles100 = make_balanced_profiles(rng100)

    for profile in profiles100:
        profile["preferences"] = assign_preferences(
            profile, categories, rng100
        )

    ratings100 = generate_ratings(
        profiles100, menu_items, metadata, rng100
    )

    # Reconstruct users 101-1000 using the extension seed.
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

    print(f"Reconstructed users: {len(profiles)}")
    print(f"Reconstructed ratings: {len(generated_ratings)}")

    generated_by_user = defaultdict(list)
    for row in generated_ratings:
        generated_by_user[row["username"]].append(row)

    csv_by_user = defaultdict(list)
    for row in csv_rows:
        csv_by_user[row["user_id"]].append(row)

    if len(csv_rows) != 22490:
        raise RuntimeError("CSV does not contain exactly 22,490 ratings.")

    if len(csv_by_user) != 1000:
        raise RuntimeError("CSV does not contain exactly 1,000 users.")

    if len(generated_by_user) != 1000:
        raise RuntimeError("Reconstruction did not produce 1,000 users.")

    if sum(map(len, generated_by_user.values())) != 22490:
        raise RuntimeError("Reconstructed rating total is not 22,490.")

    # Ensure generated user signatures are unique.
    signature_to_username = {}
    duplicate_generated = []

    for username, rows in generated_by_user.items():
        sig = signature(rows)
        if sig in signature_to_username:
            duplicate_generated.append(username)
        else:
            signature_to_username[sig] = username

    if duplicate_generated:
        raise RuntimeError(
            f"Duplicate generated signatures: {duplicate_generated[:5]}"
        )

    mapping = []
    unmatched = []
    duplicate_csv_signatures = []

    seen_csv_signatures = set()

    for csv_user_id, rows in csv_by_user.items():
        sig = signature(rows)

        if sig in seen_csv_signatures:
            duplicate_csv_signatures.append(csv_user_id)
        seen_csv_signatures.add(sig)

        username = signature_to_username.get(sig)

        if username is None:
            unmatched.append(csv_user_id)
        else:
            mapping.append({
                "csv_user_id": csv_user_id,
                "username": username,
                "rating_count": len(rows),
            })

    if duplicate_csv_signatures:
        raise RuntimeError(
            "Duplicate CSV user signatures detected: "
            f"{duplicate_csv_signatures[:5]}"
        )

    if unmatched:
        raise RuntimeError(
            f"Unmatched CSV users: {len(unmatched)}; "
            f"examples: {unmatched[:10]}"
        )

    if len(mapping) != 1000:
        raise RuntimeError(f"Expected 1,000 mappings, got {len(mapping)}.")

    mapped_usernames = {row["username"] for row in mapping}
    if len(mapped_usernames) != 1000:
        raise RuntimeError("Mapping contains duplicate usernames.")

    # Confirm exact total and rating distribution.
    generated_distribution = Counter(
        row["rating"] for row in generated_ratings
    )
    csv_distribution = Counter(
        int(row["rating"]) for row in csv_rows
    )

    if generated_distribution != csv_distribution:
        raise RuntimeError("Rating distributions do not match.")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with MAPPING_FILE.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["csv_user_id", "username", "rating_count"],
        )
        writer.writeheader()
        writer.writerows(sorted(mapping, key=lambda x: int(x["csv_user_id"])))

    report = {
        "status": "PASS",
        "users_reconstructed": len(profiles),
        "ratings_reconstructed": len(generated_ratings),
        "csv_users": len(csv_by_user),
        "csv_ratings": len(csv_rows),
        "menu_items": len(menu_items),
        "mapping_count": len(mapping),
        "unmatched_users": 0,
        "duplicate_signatures": 0,
        "rating_distribution": dict(sorted(csv_distribution.items())),
        "seeds": {
            "users_001_100": SEED_100,
            "users_101_1000": SEED_900,
        },
        "database_modified": False,
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2),
        encoding="utf-8",
    )

    print("\n" + "=" * 65)
    print("RESULT: PASS")
    print("=" * 65)
    print("All 1,000 users matched uniquely.")
    print("All 22,490 ratings reproduced.")
    print("All 134 menu items verified.")
    print("No unmatched or duplicate user signatures.")
    print("\nFirst 5 mappings:")
    for row in sorted(mapping, key=lambda x: int(x["csv_user_id"]))[:5]:
        print(
            f"CSV ID {row['csv_user_id']:>4} -> "
            f"{row['username']} ({row['rating_count']} ratings)"
        )

    print(f"\nMapping saved: {MAPPING_FILE.relative_to(ROOT)}")
    print(f"Report saved:  {REPORT_FILE.relative_to(ROOT)}")
    print("\nDatabase modified: NO")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print("\n" + "=" * 65)
        print("RESULT: FAILED - NO MAPPING FILE SHOULD BE USED")
        print("=" * 65)
        print(f"{type(exc).__name__}: {exc}")
        raise SystemExit(1)
