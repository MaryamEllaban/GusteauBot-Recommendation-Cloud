import json
from pathlib import Path

import pandas as pd

from app.database import get_db_connection


OUTPUT_DIR = Path("datasets/processed")


def fetch_data():
    with get_db_connection() as connection:
        with connection.cursor() as cursor:
            cursor.execute(
                "SELECT user_id FROM users ORDER BY user_id;"
            )
            users = [row[0] for row in cursor.fetchall()]

            cursor.execute(
                "SELECT item_id FROM menu_items ORDER BY item_id;"
            )
            items = [row[0] for row in cursor.fetchall()]

            cursor.execute(
                """
                SELECT user_id, item_id, rating
                FROM ratings
                ORDER BY user_id, item_id;
                """
            )
            ratings = cursor.fetchall()

    ratings_df = pd.DataFrame(
        ratings,
        columns=["user_id", "item_id", "rating"],
    )

    return users, items, ratings_df


def analyze():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    users, items, ratings_df = fetch_data()

    if not users or not items:
        raise ValueError("Users or menu items table is empty.")

    if ratings_df.empty:
        raise ValueError("No ratings found in the database.")

    # Preserve missing ratings as NaN, not zero.
    matrix = ratings_df.pivot(
        index="user_id",
        columns="item_id",
        values="rating",
    )

    matrix = matrix.reindex(
        index=users,
        columns=items,
    )

    total_users = len(users)
    total_items = len(items)
    total_possible = total_users * total_items
    observed = int(matrix.notna().sum().sum())

    density = observed / total_possible
    sparsity = 1 - density

    # Rating distribution
    distribution = (
        ratings_df["rating"]
        .value_counts()
        .sort_index()
        .rename_axis("rating")
        .reset_index(name="count")
    )

    distribution["percentage"] = (
        distribution["count"] / observed * 100
    ).round(2)

    # Ratings per user and per item
    user_stats = (
        ratings_df.groupby("user_id")
        .size()
        .rename("rating_count")
        .reset_index()
    )

    item_stats = (
        ratings_df.groupby("item_id")
        .size()
        .rename("rating_count")
        .reset_index()
    )

    summary = {
        "total_users": total_users,
        "users_with_ratings": int(
            ratings_df["user_id"].nunique()
        ),
        "users_without_ratings": (
            total_users - ratings_df["user_id"].nunique()
        ),
        "total_items": total_items,
        "total_ratings": observed,
        "matrix_rows": total_users,
        "matrix_columns": total_items,
        "possible_ratings": total_possible,
        "missing_cells": total_possible - observed,
        "density_percentage": round(density * 100, 2),
        "sparsity_percentage": round(sparsity * 100, 2),
        "average_rating": round(
            float(ratings_df["rating"].mean()), 2
        ),
        "min_user_ratings": int(user_stats["rating_count"].min()),
        "max_user_ratings": int(user_stats["rating_count"].max()),
        "min_item_ratings": int(item_stats["rating_count"].min()),
        "max_item_ratings": int(item_stats["rating_count"].max()),
    }

    # Export analysis files
    ratings_df.to_csv(
        OUTPUT_DIR / "ratings.csv",
        index=False,
    )

    matrix.to_csv(
        OUTPUT_DIR / "user_item_matrix.csv",
        index_label="user_id",
    )

    distribution.to_csv(
        OUTPUT_DIR / "rating_distribution.csv",
        index=False,
    )

    user_stats.to_csv(
        OUTPUT_DIR / "user_rating_counts.csv",
        index=False,
    )

    item_stats.to_csv(
        OUTPUT_DIR / "item_rating_counts.csv",
        index=False,
    )

    with open(
        OUTPUT_DIR / "rating_analysis_summary.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=4)

    print("\n=== RATING DATA ANALYSIS ===")
    for key, value in summary.items():
        print(f"{key}: {value}")

    print("\n=== RATING DISTRIBUTION ===")
    print(distribution.to_string(index=False))

    print("\nGenerated files:")
    for path in sorted(OUTPUT_DIR.glob("*")):
        print(f"- {path}")


if __name__ == "__main__":
    analyze()
