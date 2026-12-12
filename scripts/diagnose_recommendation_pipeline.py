import sys
import time
import traceback

from app.services import recommendation_service as service


def report(stage, started, details):
    elapsed = time.perf_counter() - started
    print(f"\n{'=' * 60}", flush=True)
    print(f"{stage}: COMPLETE", flush=True)
    print(f"Elapsed: {elapsed:.2f} seconds", flush=True)
    print(details, flush=True)
    print(f"{'=' * 60}", flush=True)


def main():
    total_started = time.perf_counter()

    try:
        # STAGE 1: Load production data
        print("\n[STAGE 1/4] Loading production data...", flush=True)
        started = time.perf_counter()

        ratings, menu, preferences = (
            service.load_recommendation_data()
        )

        report(
            "STAGE 1 - DATA LOADING",
            started,
            (
                f"Ratings: {len(ratings):,}\n"
                f"Users: {ratings['user_id'].nunique():,}\n"
                f"Items in ratings: {ratings['item_id'].nunique():,}\n"
                f"Menu items: {len(menu):,}\n"
                f"Preference profiles: {len(preferences):,}"
            ),
        )

        # STAGE 2: Item-based collaborative filtering
        print(
            "\n[STAGE 2/4] Calculating item similarities...",
            flush=True,
        )
        started = time.perf_counter()

        (
            user_means,
            similarities,
            item_index,
            user_histories,
        ) = service.calculate_item_similarities(ratings)

        report(
            "STAGE 2 - ITEM CF",
            started,
            (
                f"Similarity matrix: {similarities.shape}\n"
                f"Indexed items: {len(item_index):,}\n"
                f"User histories: {len(user_histories):,}"
            ),
        )

        # STAGE 3: Matrix Factorization
        print(
            "\n[STAGE 3/4] Training Matrix Factorization "
            "on production data...",
            flush=True,
        )
        print(
            f"Factors: {service.N_FACTORS} | "
            f"Epochs: {service.EPOCHS} | "
            f"Ratings: {len(ratings):,}",
            flush=True,
        )
        started = time.perf_counter()

        mf_model = service.train_matrix_factorization(ratings)

        report(
            "STAGE 3 - MATRIX FACTORIZATION",
            started,
            (
                f"User factor matrix: "
                f"{mf_model['user_factors'].shape}\n"
                f"Item factor matrix: "
                f"{mf_model['item_factors'].shape}\n"
                f"Training configuration unchanged."
            ),
        )

        # Prepare in-memory cache for stage 4.
        # This cache exists only in this diagnostic process.
        signature = (
            len(ratings),
            ratings["updated_at"].max(),
        )

        service._MODEL_CACHE = {
            "signature": signature,
            "global_mean": float(ratings["rating"].mean()),
            "user_means": user_means,
            "similarities": similarities,
            "item_index": item_index,
            "user_histories": user_histories,
            "mf_model": mf_model,
        }

        # STAGE 4: Warm H2 recommendation request
        print(
            "\n[STAGE 4/4] Generating H2 recommendations "
            "with prepared cache...",
            flush=True,
        )

        user_id = int(
            ratings.groupby("user_id").size().idxmax()
        )

        print(
            f"Test user ID: {user_id}",
            flush=True,
        )

        started = time.perf_counter()

        result = service.get_recommendations(
            user_id=user_id,
            limit=12,
        )

        recommendations = result.get("recommendations", [])

        top_items = [
            item.get("name")
            for item in recommendations[:3]
        ]

        report(
            "STAGE 4 - H2 RECOMMENDATIONS",
            started,
            (
                f"Test user: {user_id}\n"
                f"Recommendations returned: "
                f"{len(recommendations)}\n"
                f"Top recommendations: {top_items}"
            ),
        )

        print(
            "\nPIPELINE DIAGNOSTIC: SUCCESS",
            flush=True,
        )
        print(
            f"TOTAL TIME: "
            f"{time.perf_counter() - total_started:.2f} seconds",
            flush=True,
        )
        print(
            "No database records were modified.",
            flush=True,
        )
        print(
            "The temporary model cache will disappear "
            "when this diagnostic process exits.",
            flush=True,
        )

    except Exception:
        print(
            "\nPIPELINE DIAGNOSTIC: FAILED",
            flush=True,
        )
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
