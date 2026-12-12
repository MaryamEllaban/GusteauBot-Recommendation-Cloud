from __future__ import annotations

import os
import pickle
import sys
import time
from pathlib import Path

from app.services import recommendation_service as service


OUTPUT = Path("/app/backend/app/models/production_model.pkl")
TEMP_OUTPUT = OUTPUT.with_suffix(".pkl.tmp")


def main() -> int:
    print("=" * 65, flush=True)
    print("GUSTEAUBOT PRODUCTION MODEL BUILDER", flush=True)
    print("=" * 65, flush=True)

    if OUTPUT.exists():
        print(f"ERROR: Model already exists: {OUTPUT}", flush=True)
        print("Refusing to overwrite an existing production model.", flush=True)
        return 2

    start = time.perf_counter()

    print("\n[1/4] Loading production database data...", flush=True)
    ratings, menu, preferences = service.load_recommendation_data()

    signature = (
        len(ratings),
        ratings["updated_at"].max(),
    )

    print(f"Ratings: {len(ratings):,}", flush=True)
    print(f"Users: {ratings['user_id'].nunique():,}", flush=True)
    print(f"Items rated: {ratings['item_id'].nunique():,}", flush=True)
    print(f"Menu items: {len(menu):,}", flush=True)
    print(f"Preference profiles: {len(preferences):,}", flush=True)

    print("\n[2/4] Calculating Item-Based CF model...", flush=True)
    stage_start = time.perf_counter()

    (
        user_means,
        similarities,
        item_index,
        user_histories,
    ) = service.calculate_item_similarities(ratings)

    print(
        f"Item-CF completed in {time.perf_counter() - stage_start:.2f}s",
        flush=True,
    )

    print("\n[3/4] Training Matrix Factorization model...", flush=True)
    print(
        f"Factors={service.N_FACTORS}, "
        f"Epochs={service.EPOCHS}, "
        f"Learning rate={service.LEARNING_RATE}, "
        f"Regularization={service.REGULARIZATION}, "
        f"Seed={service.RANDOM_SEED}",
        flush=True,
    )

    stage_start = time.perf_counter()
    mf_model = service.train_matrix_factorization(ratings)

    print(
        f"Matrix Factorization completed in "
        f"{time.perf_counter() - stage_start:.2f}s",
        flush=True,
    )

    print("\n[4/4] Saving production artifact...", flush=True)

    artifact = {
        "artifact_version": 1,
        "signature": signature,
        "global_mean": float(ratings["rating"].mean()),
        "user_means": user_means,
        "similarities": similarities,
        "item_index": item_index,
        "user_histories": user_histories,
        "mf_model": mf_model,
        "training_config": {
            "n_factors": service.N_FACTORS,
            "epochs": service.EPOCHS,
            "learning_rate": service.LEARNING_RATE,
            "regularization": service.REGULARIZATION,
            "random_seed": service.RANDOM_SEED,
            "item_cf_weight": service.ITEM_CF_WEIGHT,
            "mf_weight": service.MF_WEIGHT,
            "kb_weight": service.KB_WEIGHT,
        },
        "dataset": {
            "ratings": int(len(ratings)),
            "users": int(ratings["user_id"].nunique()),
            "rated_items": int(ratings["item_id"].nunique()),
            "menu_items": int(len(menu)),
            "preference_profiles": int(len(preferences)),
        },
    }

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)

    try:
        with TEMP_OUTPUT.open("xb") as file:
            pickle.dump(
                artifact,
                file,
                protocol=pickle.HIGHEST_PROTOCOL,
            )
            file.flush()
            os.fsync(file.fileno())

        os.chmod(TEMP_OUTPUT, 0o644)
        os.replace(TEMP_OUTPUT, OUTPUT)
        os.chmod(OUTPUT, 0o644)

    except Exception:
        if TEMP_OUTPUT.exists():
            TEMP_OUTPUT.unlink()
        raise

    print(f"Saved: {OUTPUT}", flush=True)
    print(f"File size: {OUTPUT.stat().st_size:,} bytes", flush=True)
    print(f"Total elapsed: {time.perf_counter() - start:.2f}s", flush=True)
    print("\nPRODUCTION MODEL BUILD: SUCCESS", flush=True)
    print("No database records were modified.", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
