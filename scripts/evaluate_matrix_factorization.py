
from pathlib import Path

import numpy as np
import pandas as pd


SPLITS_DIR = Path("datasets/splits")
OUTPUT_DIR = Path("reports")

FOLD_COUNT = 5

N_FACTORS = 20
EPOCHS = 50
LEARNING_RATE = 0.01
REGULARIZATION = 0.02
RANDOM_SEED = 20261210

REQUIRED_COLUMNS = {"user_id", "item_id", "rating"}


def validate_data(data, name, fold_number):
    if set(data.columns) != REQUIRED_COLUMNS:
        raise ValueError(
            f"Unexpected columns in fold {fold_number} {name}."
        )

    if data.empty:
        raise ValueError(
            f"Empty {name} data in fold {fold_number}."
        )

    if not data["rating"].between(1, 5).all():
        raise ValueError("Ratings must be between 1 and 5.")

    if data.duplicated(["user_id", "item_id"]).any():
        raise ValueError(
            f"Duplicate user-item pairs in fold {fold_number} {name}."
        )


def train_matrix_factorization(train, fold_number):
    """
    Train a biased FunkSVD-style matrix factorization model
    using observed training ratings only.

    Prediction:
        global_mean + user_bias + item_bias
        + dot(user_factors, item_factors)
    """

    users = sorted(train["user_id"].unique().tolist())
    items = sorted(train["item_id"].unique().tolist())

    user_index = {
        user_id: index
        for index, user_id in enumerate(users)
    }

    item_index = {
        item_id: index
        for index, item_id in enumerate(items)
    }

    user_count = len(users)
    item_count = len(items)

    global_mean = float(train["rating"].mean())

    rng = np.random.default_rng(
        RANDOM_SEED + fold_number
    )

    user_factors = rng.normal(
        0,
        0.1,
        size=(user_count, N_FACTORS),
    )

    item_factors = rng.normal(
        0,
        0.1,
        size=(item_count, N_FACTORS),
    )

    user_biases = np.zeros(user_count, dtype=float)
    item_biases = np.zeros(item_count, dtype=float)

    user_ids = train["user_id"].to_numpy()
    item_ids = train["item_id"].to_numpy()
    ratings = train["rating"].to_numpy(dtype=float)

    user_indices = np.array(
        [user_index[value] for value in user_ids]
    )

    item_indices = np.array(
        [item_index[value] for value in item_ids]
    )

    order = np.arange(len(train))

    for epoch in range(EPOCHS):
        rng.shuffle(order)

        for position in order:
            u = user_indices[position]
            i = item_indices[position]
            actual = ratings[position]

            prediction = (
                global_mean
                + user_biases[u]
                + item_biases[i]
                + np.dot(user_factors[u], item_factors[i])
            )

            error = actual - prediction

            old_user_factors = user_factors[u].copy()
            old_item_factors = item_factors[i].copy()

            user_biases[u] += LEARNING_RATE * (
                error - REGULARIZATION * user_biases[u]
            )

            item_biases[i] += LEARNING_RATE * (
                error - REGULARIZATION * item_biases[i]
            )

            user_factors[u] += LEARNING_RATE * (
                error * old_item_factors
                - REGULARIZATION * old_user_factors
            )

            item_factors[i] += LEARNING_RATE * (
                error * old_user_factors
                - REGULARIZATION * old_item_factors
            )

    return {
        "global_mean": global_mean,
        "user_index": user_index,
        "item_index": item_index,
        "user_biases": user_biases,
        "item_biases": item_biases,
        "user_factors": user_factors,
        "item_factors": item_factors,
    }


def predict_rating(model, user_id, item_id):
    user_index = model["user_index"]
    item_index = model["item_index"]

    # Cold-start fallback for unseen users or items.
    if user_id not in user_index or item_id not in item_index:
        return model["global_mean"], True

    u = user_index[user_id]
    i = item_index[item_id]

    prediction = (
        model["global_mean"]
        + model["user_biases"][u]
        + model["item_biases"][i]
        + np.dot(
            model["user_factors"][u],
            model["item_factors"][i],
        )
    )

    return float(np.clip(prediction, 1, 5)), False


def evaluate_fold(fold_number):
    fold_dir = SPLITS_DIR / f"fold_{fold_number}"

    train = pd.read_csv(fold_dir / "train.csv")
    test = pd.read_csv(fold_dir / "test.csv")

    validate_data(train, "train", fold_number)
    validate_data(test, "test", fold_number)

    train_pairs = set(
        zip(train["user_id"], train["item_id"])
    )

    test_pairs = set(
        zip(test["user_id"], test["item_id"])
    )

    if train_pairs.intersection(test_pairs):
        raise ValueError("Train/test leakage detected.")

    model = train_matrix_factorization(
        train,
        fold_number,
    )

    predictions = []
    actual = []
    fallback_count = 0

    for row in test.itertuples(index=False):
        prediction, used_fallback = predict_rating(
            model,
            row.user_id,
            row.item_id,
        )

        predictions.append(prediction)
        actual.append(float(row.rating))

        if used_fallback:
            fallback_count += 1

    errors = np.array(actual) - np.array(predictions)

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    return {
        "fold": fold_number,
        "model": "FunkSVD Matrix Factorization",
        "mae": mae,
        "rmse": rmse,
        "test_ratings": len(test),
        "global_mean": model["global_mean"],
        "fallback_predictions": fallback_count,
        "n_factors": N_FACTORS,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "regularization": REGULARIZATION,
    }


def main():
    print("Evaluating FunkSVD Matrix Factorization...")
    print(f"Latent factors: {N_FACTORS}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Regularization: {REGULARIZATION}")

    results = []

    for fold_number in range(1, FOLD_COUNT + 1):
        result = evaluate_fold(fold_number)
        results.append(result)

        print(
            f"\nFold {fold_number}: "
            f"MAE={result['mae']:.4f}, "
            f"RMSE={result['rmse']:.4f}, "
            f"Fallbacks={result['fallback_predictions']}"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    results_df = pd.DataFrame(results)

    per_fold_file = (
        OUTPUT_DIR / "matrix_factorization_results_per_fold.csv"
    )

    summary_file = (
        OUTPUT_DIR / "matrix_factorization_results_summary.csv"
    )

    results_df.to_csv(per_fold_file, index=False)

    summary = pd.DataFrame([{
        "model": "FunkSVD Matrix Factorization",
        "mean_mae": results_df["mae"].mean(),
        "std_mae": results_df["mae"].std(),
        "mean_rmse": results_df["rmse"].mean(),
        "std_rmse": results_df["rmse"].std(),
        "total_test_ratings": results_df["test_ratings"].sum(),
        "total_fallback_predictions": (
            results_df["fallback_predictions"].sum()
        ),
        "n_factors": N_FACTORS,
        "epochs": EPOCHS,
        "learning_rate": LEARNING_RATE,
        "regularization": REGULARIZATION,
    }])

    summary.to_csv(summary_file, index=False)

    print("\n" + "=" * 60)
    print("MATRIX FACTORIZATION CROSS-VALIDATION SUMMARY")
    print("=" * 60)

    print(
        summary.to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print("\nSaved files:")
    print(per_fold_file)
    print(summary_file)


if __name__ == "__main__":
    main()
