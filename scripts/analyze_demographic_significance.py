from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import kruskal

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BACKEND_PATH = PROJECT_ROOT / "backend"
REPORT_DIR = PROJECT_ROOT / "reports" / "demographic"

sys.path.insert(0, str(BACKEND_PATH))

from app.database import get_db_connection


AGE_GROUPS = ["18-25", "26-35", "36-45", "46-55", "56+"]
MIN_RATINGS_PER_GROUP = 20
SIGNIFICANCE_LEVEL = 0.05


def load_ratings():
    query = """
    SELECT
        m.item_id,
        m.name_en,
        u.age_group,
        r.rating
    FROM users u
    JOIN ratings r ON r.user_id = u.user_id
    JOIN menu_items m ON m.item_id = r.item_id
    WHERE u.age_group IN ('18-25', '26-35', '36-45', '46-55', '56+')
    """

    with get_db_connection() as connection:
        return pd.read_sql_query(query, connection)


def apply_benjamini_hochberg(results):
    results = results.sort_values("p_value").reset_index(drop=True)

    number_of_tests = len(results)
    ranks = np.arange(1, number_of_tests + 1)

    adjusted = results["p_value"].to_numpy() * number_of_tests / ranks
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]

    results["adjusted_p_value"] = np.clip(adjusted, 0, 1)
    results["significant"] = (
        results["adjusted_p_value"] < SIGNIFICANCE_LEVEL
    )

    return results


def analyze(df):
    results = []

    for (item_id, item_name), item_data in df.groupby(
        ["item_id", "name_en"]
    ):
        groups = [
            item_data.loc[
                item_data["age_group"] == age,
                "rating"
            ].dropna()
            for age in AGE_GROUPS
        ]

        if not all(
            len(group) >= MIN_RATINGS_PER_GROUP
            for group in groups
        ):
            continue

        statistic, p_value = kruskal(*groups)

        results.append({
            "item_id": item_id,
            "name": item_name,
            "kruskal_statistic": statistic,
            "p_value": p_value,
            "min_group_ratings": min(len(group) for group in groups),
            "total_ratings": sum(len(group) for group in groups),
        })

    if not results:
        raise RuntimeError(
            "No menu items met the minimum rating requirement."
        )

    return apply_benjamini_hochberg(pd.DataFrame(results))


def save_reports(results):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    csv_path = REPORT_DIR / "demographic_significance_by_item.csv"
    summary_path = REPORT_DIR / "demographic_significance_summary.txt"

    results.to_csv(csv_path, index=False)

    tested = len(results)
    significant = int(results["significant"].sum())
    percentage = significant / tested * 100

    summary = [
        "DEMOGRAPHIC SIGNIFICANCE ANALYSIS",
        "=" * 40,
        f"Items tested: {tested}",
        f"Statistically significant items: {significant}",
        f"Significant percentage: {percentage:.2f}%",
        f"Minimum ratings per age group: {MIN_RATINGS_PER_GROUP}",
        f"Significance level: {SIGNIFICANCE_LEVEL}",
        "Statistical test: Kruskal-Wallis",
        "Multiple-testing correction: Benjamini-Hochberg",
        "",
        "TOP ITEMS BY ADJUSTED P-VALUE",
        "-" * 40,
    ]

    top_items = results.head(15)

    if significant:
        top_items = results[results["significant"]].head(15)
    else:
        summary.append("No statistically significant items were found.")

    for _, row in top_items.iterrows():
        summary.append(
            f"{row['name']}: "
            f"p={row['p_value']:.6g}, "
            f"adjusted_p={row['adjusted_p_value']:.6g}"
        )

    summary_path.write_text("\n".join(summary), encoding="utf-8")

    return csv_path, summary_path, tested, significant, percentage


def main():
    print("Loading ratings from PostgreSQL...")
    df = load_ratings()

    print(f"Loaded ratings: {len(df):,}")
    print("Running demographic significance analysis...")

    results = analyze(df)

    csv_path, summary_path, tested, significant, percentage = (
        save_reports(results)
    )

    print("\n========== RESULTS ==========")
    print(f"Items tested: {tested}")
    print(f"Significant items: {significant}")
    print(f"Significant percentage: {percentage:.2f}%")

    print("\n========== TOP RESULTS ==========")
    print(
        results.head(10)[
            ["name", "p_value", "adjusted_p_value", "significant"]
        ].to_string(index=False)
    )

    print("\n========== SAVED FILES ==========")
    print(csv_path.relative_to(PROJECT_ROOT))
    print(summary_path.relative_to(PROJECT_ROOT))
    print("\nAnalysis completed successfully.")


if __name__ == "__main__":
    main()
