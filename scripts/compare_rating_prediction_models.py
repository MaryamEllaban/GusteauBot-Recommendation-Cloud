from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
OUTPUT = REPORTS / "rating_prediction_models_comparison.csv"


def load_standard_summary(filename):
    path = REPORTS / filename
    if not path.exists():
        raise FileNotFoundError(f"Missing report: {path}")

    return pd.read_csv(path)


def main():
    rows = []

    # Baseline models
    baseline = load_standard_summary(
        "baseline_results_summary.csv"
    )

    for _, row in baseline.iterrows():
        rows.append({
            "model": row["model"],
            "mae": row["mean_mae"],
            "std_mae": row["std_mae"],
            "rmse": row["mean_rmse"],
            "std_rmse": row["std_rmse"],
            "test_ratings": int(row["total_test_ratings"]),
            "fallback_predictions": pd.NA,
        })

    # Item-Based Collaborative Filtering
    item_cf = load_standard_summary(
        "item_based_results_summary.csv"
    ).iloc[0]

    rows.append({
        "model": item_cf["model"],
        "mae": item_cf["mean_mae"],
        "std_mae": item_cf["std_mae"],
        "rmse": item_cf["mean_rmse"],
        "std_rmse": item_cf["std_rmse"],
        "test_ratings": int(item_cf["total_test_ratings"]),
        "fallback_predictions": int(
            item_cf["total_fallback_predictions"]
        ),
    })

    # Matrix Factorization
    mf = load_standard_summary(
        "matrix_factorization_results_summary.csv"
    ).iloc[0]

    rows.append({
        "model": mf["model"],
        "mae": mf["mean_mae"],
        "std_mae": mf["std_mae"],
        "rmse": mf["mean_rmse"],
        "std_rmse": mf["std_rmse"],
        "test_ratings": int(mf["total_test_ratings"]),
        "fallback_predictions": int(
            mf["total_fallback_predictions"]
        ),
    })

    # Content-Based: summary uses mean/std/sum rows.
    content = load_standard_summary(
        "content_based_results_summary.csv"
    )

    index_column = content.columns[0]
    content = content.set_index(index_column)

    mean = content.loc["mean"]
    totals = content.loc["sum"]
    std = content.loc["std"]

    rows.append({
        "model": "Content-Based TF-IDF",
        "mae": mean["mae"],
        "std_mae": std["mae"],
        "rmse": mean["rmse"],
        "std_rmse": std["rmse"],
        "test_ratings": int(totals["test_ratings"]),
        "fallback_predictions": int(
            totals["fallback_predictions"]
        ),
    })

    comparison = pd.DataFrame(rows)
    comparison = comparison.sort_values(
        "mae"
    ).reset_index(drop=True)

    comparison.insert(
        0,
        "mae_rank",
        range(1, len(comparison) + 1)
    )

    REPORTS.mkdir(parents=True, exist_ok=True)
    comparison.to_csv(OUTPUT, index=False)

    print("\n========== RATING PREDICTION COMPARISON ==========")
    print(
        comparison.to_string(
            index=False,
            float_format=lambda value: f"{value:.4f}"
        )
    )

    print("\nSaved:", OUTPUT.relative_to(ROOT))
    print(
        "\nNote: Hybrid ranking results are not included here "
        "because Precision, Recall and NDCG measure a different task."
    )


if __name__ == "__main__":
    main()
