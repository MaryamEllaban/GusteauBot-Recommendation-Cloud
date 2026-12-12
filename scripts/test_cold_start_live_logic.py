from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services import recommendation_service as service


def build_test_data():
    ratings = pd.DataFrame(
        [
            (101, "ITEM-1", 5.0, pd.Timestamp("2026-12-01")),
            (101, "ITEM-2", 4.0, pd.Timestamp("2026-12-02")),
            (202, "ITEM-1", 4.0, pd.Timestamp("2026-12-03")),
            (202, "ITEM-3", 5.0, pd.Timestamp("2026-12-04")),
        ],
        columns=["user_id", "item_id", "rating", "updated_at"],
    )

    menu = pd.DataFrame(
        [
            {
                "item_id": "ITEM-1",
                "name_en": "Chocolate Cake",
                "name_ar": "كيكة شوكولاتة",
                "category": "Dessert",
                "price_egp": 100,
                "price_min_egp": 100,
                "price_max_egp": 100,
                "description": "Chocolate cake",
            },
            {
                "item_id": "ITEM-2",
                "name_en": "Vanilla Ice Cream",
                "name_ar": "آيس كريم فانيليا",
                "category": "Dessert",
                "price_egp": 80,
                "price_min_egp": 80,
                "price_max_egp": 80,
                "description": "Vanilla ice cream",
            },
            {
                "item_id": "ITEM-3",
                "name_en": "Grilled Chicken",
                "name_ar": "فراخ مشوية",
                "category": "Main Course",
                "price_egp": 180,
                "price_min_egp": 180,
                "price_max_egp": 180,
                "description": "Grilled chicken",
            },
            {
                "item_id": "NEW-ITEM",
                "name_en": "New Strawberry Dessert",
                "name_ar": "حلوى فراولة جديدة",
                "category": "Dessert",
                "price_egp": 90,
                "price_min_egp": 90,
                "price_max_egp": 90,
                "description": "New dessert with strawberry",
            },
        ]
    )

    preferences = {
        101: {
            "budget_min_egp": 50,
            "budget_max_egp": 120,
            "preferred_categories": ["Dessert"],
            "dietary_preferences": [],
            "preferred_language": "en",
        },
        202: {
            "budget_min_egp": 100,
            "budget_max_egp": 250,
            "preferred_categories": ["Main Course"],
            "dietary_preferences": [],
            "preferred_language": "en",
        },
        999: {
            "budget_min_egp": 50,
            "budget_max_egp": 120,
            "preferred_categories": ["Dessert"],
            "dietary_preferences": [],
            "preferred_language": "en",
        },
    }

    return ratings, menu, preferences


def main():
    ratings, menu, preferences = build_test_data()

    # Replace only the database-loading boundary.
    # The real recommendation functions and model training remain active.
    service.load_recommendation_data = lambda: (
        ratings.copy(),
        menu.copy(),
        preferences.copy(),
    )

    service._MODEL_CACHE = None

    print("=" * 65)
    print("GUSTEAUBOT LIVE LOGIC - COLD START TEST")
    print("=" * 65)

    # Test 1: Existing user, completely unrated new item.
    result_existing = service.get_recommendations(101, limit=50)
    existing_items = result_existing["recommendations"]

    new_item = next(
        (x for x in existing_items if x["item_id"] == "NEW-ITEM"),
        None,
    )

    assert new_item is not None, (
        "FAIL: New unrated item was not recommended to existing user."
    )

    assert "item_cf" in new_item["component_scores"]
    assert "matrix_factorization" in new_item["component_scores"]
    assert "knowledge_based" in new_item["component_scores"]

    assert all(
        1 <= float(value) <= 5
        for value in [
            new_item["component_scores"]["item_cf"],
            new_item["component_scores"]["matrix_factorization"],
        ]
    )

    assert "ITEM-1" not in {
        x["item_id"] for x in existing_items
    }
    assert "ITEM-2" not in {
        x["item_id"] for x in existing_items
    }

    print("\nPASS 1: New unrated item is eligible for recommendation.")
    print("New item:", new_item["name"])
    print("Component scores:", new_item["component_scores"])

    # Test 2: Completely new user with preferences but no rating history.
    result_new_user = service.get_recommendations(999, limit=50)
    new_user_items = result_new_user["recommendations"]

    assert result_new_user["model"] == "H2_ItemCF_MF_KB"
    assert len(new_user_items) > 0

    assert all(
        set(x["component_scores"]) == {
            "item_cf",
            "matrix_factorization",
            "knowledge_based",
        }
        for x in new_user_items
    )

    assert any(
        x["item_id"] == "NEW-ITEM"
        for x in new_user_items
    )

    print("\nPASS 2: New user receives recommendations without ratings.")
    print("Recommendation count:", len(new_user_items))
    print("Model:", result_new_user["model"])
    print("Weights:", result_new_user["weights"])

    # Test 3: Knowledge-based preference scoring for the new item.
    new_item_record = menu.loc[
        menu["item_id"] == "NEW-ITEM"
    ].iloc[0].to_dict()

    score = service.calculate_knowledge_score(
        new_item_record,
        preferences[999],
    )

    assert score == 1.0, (
        f"Expected perfect category/budget match, got {score}"
    )

    print("\nPASS 3: New item is scored using category and budget.")
    print("Knowledge score:", score)

    print("\n" + "=" * 65)
    print("ALL COLD START TESTS PASSED")
    print("No production database records were changed.")
    print("=" * 65)


if __name__ == "__main__":
    main()
