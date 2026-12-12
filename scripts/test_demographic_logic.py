import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.recommendation_service import (
    _demographic_rating_score,
    _demographic_smoothed_score,
)


class DemographicLogicTests(unittest.TestCase):

    def test_smoothing(self):
        result = _demographic_smoothed_score(
            group_sum=10,
            group_count=2,
            prior=4,
            alpha=20,
        )
        self.assertAlmostEqual(result, 4.090909091, places=6)

    def test_age_gender_preferred_when_enough_users(self):
        result, source = _demographic_rating_score(
            item_id="dish1",
            age_group="18-24",
            gender="female",
            item_stats={
                "global": (12, 3),
                "overall_mean": 4.0,
            },
            age_stats={
                ("dish1", "18-24"): (8, 2, 2),
            },
            age_gender_stats={
                ("dish1", "18-24", "female"): (9, 2, 2),
            },
        )
        self.assertEqual(source, "age_gender")
        self.assertAlmostEqual(result, 4.045454545, places=6)

    def test_fallback_to_age_group(self):
        result, source = _demographic_rating_score(
            item_id="dish1",
            age_group="18-24",
            gender="female",
            item_stats={
                "global": (12, 3),
                "overall_mean": 4.0,
            },
            age_stats={
                ("dish1", "18-24"): (8, 2, 2),
            },
            age_gender_stats={},
        )
        self.assertEqual(source, "age_group")
        self.assertAlmostEqual(result, 4.0, places=6)

    def test_fallback_to_item_average(self):
        result, source = _demographic_rating_score(
            item_id="dish1",
            age_group="18-24",
            gender="female",
            item_stats={
                "global": (12, 3),
                "overall_mean": 3.5,
            },
            age_stats={},
            age_gender_stats={},
        )
        self.assertEqual(source, "item_average")
        self.assertEqual(result, 4.0)

    def test_empty_item_uses_overall_mean(self):
        result, source = _demographic_rating_score(
            item_id="new_dish",
            age_group=None,
            gender=None,
            item_stats={
                "global": (0, 0),
                "overall_mean": 3.5,
            },
            age_stats={},
            age_gender_stats={},
        )
        self.assertEqual(source, "item_average")
        self.assertEqual(result, 3.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
