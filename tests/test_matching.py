"""Deterministic examples for matching profiles and measuring accuracy."""
import unittest
from pathlib import Path

import numpy as np

from scpertecho import match_profiles, score_profiles
from scpertecho.matching import match_files


class PairMatching(unittest.TestCase):
    def setUp(self):
        self.demo = Path(__file__).resolve().parents[1] / "examples" / "matching"

    def test_file_alignment(self):
        files = ("forecasts.csv", "observations.csv", "panel.csv", "screen_targets.csv")
        result = match_files(*(self.demo / name for name in files))
        self.assertEqual(result["genes_used"], 3)
        self.assertEqual(result["genes_excluded"], 1)
        self.assertEqual(result["direct_cost"], 16)
        self.assertEqual(result["swapped_cost"], 0)
        self.assertEqual(result["assignment"], {"candidate-A": "sample-2", "candidate-B": "sample-1"})

    def test_tie(self):
        result = match_profiles([[1], [1]], [[2], [3]], ["a", "b"], ["x", "y"], ["g"], [])
        self.assertTrue(result["tie"])
        self.assertIsNone(result["assignment"])

    def test_empty_duplicate_and_nonfinite_inputs(self):
        for v, ids, exclude in [
            ([1, 2], ["x", "x"], []),
            ([np.nan, 2], ["x", "y"], []),
            ([1, 2], ["x", "y"], ["g"]),
        ]:
            with self.assertRaises(ValueError):
                match_profiles(np.array(v)[:, None], [[2], [3]], ["a", "b"], ids, ["g"], exclude)


class SummaryStatistics(unittest.TestCase):
    def test_eight(self):
        x = np.eye(8)
        result = score_profiles(x, x)
        for key, value in {
            "pair_accuracy_pct": 100.0,
            "eight_way_accuracy_pct": 100.0,
            "pearson": 1.0,
            "mse": 0.0,
        }.items():
            self.assertAlmostEqual(result[key], value)

    def test_eight_all_tied(self):
        x = np.tile([1.0, 2.0, 3.0], (8, 1))
        scores = score_profiles(x, x)
        self.assertEqual(scores["pair_accuracy_pct"], 50.0)
        self.assertEqual(scores["eight_way_accuracy_pct"], 12.5)

    def test_expression_and_cosine(self):
        rng = np.random.default_rng(42)
        x, y = rng.normal(size=(2, 8, 16))
        scores = score_profiles(x, y)
        corr = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(x, y)])
        self.assertAlmostEqual(scores["pearson"], corr)
        self.assertAlmostEqual(scores["mse"], np.mean((x - y)**2))
        x -= x.mean(axis=0)
        y -= y.mean(axis=0)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        y /= np.linalg.norm(y, axis=1, keepdims=True)
        assignments = np.argmax(x @ y.T, axis=0)
        self.assertAlmostEqual(scores["eight_way_accuracy_pct"], 100 * np.mean(assignments == np.arange(8)))

    def test_undefined_pearson_and_invalid_dimensions(self):
        for v in [np.ones((8, 2)), np.eye(7), np.full((8, 4), np.inf)]:
            with self.assertRaises(ValueError):
                score_profiles(v, v)
