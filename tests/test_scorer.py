"""Small, deterministic examples for matching and benchmark reproduction."""

import csv
import tempfile
import unittest
from pathlib import Path

import numpy as np

from scpertecho import match_profiles, reproduce, score_profiles
from scpertecho.matching import match_files
from scpertecho.sensitivity import _retention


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

    def test_fractional_cutoff(self):
        weights, _, _, _ = _retention(np.array([1, 2, 2, 3]), 0.5)
        np.testing.assert_allclose(weights, [0, 0.5, 0.5, 1])


class Benchmark(unittest.TestCase):
    def test_diagnostics(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "diagnostics"
            files = reproduce(folder, analysis="diagnostics")
            self.assertEqual([p.name for p in files], ["diagnostic_states.csv", "diagnostic_summary.csv"])
            with files[0].open(encoding="utf-8") as stream:
                states = list(csv.DictReader(stream))
            self.assertEqual(len(states), 140)
            focal = [row for row in states if row["Method"] == "scPertEcho"]
            self.assertEqual(sum(int(r["Covered targets"]) for r in focal), 205)
            self.assertEqual(sum(int(r["Fully covered panels"]) for r in focal), 16080)
            for row in states:
                self.assertAlmostEqual(
                    float(row["Pearson"]), float(row["Shared_term"]) + float(row["Target_term"])
                )
            with files[1].open(encoding="utf-8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual(len(rows), 160)
            scores = {(r["Measure"], r["Method"]): float(r["Estimate"]) for r in rows}
            self.assertAlmostEqual(scores["All", "scPertEcho"], 30.43857142857143)
            self.assertAlmostEqual(scores["True target covered", "scPertEcho"], 33.48039414279385)
            self.assertAlmostEqual(scores["True target not covered", "scPertEcho"], 15.099913319858794)
            self.assertAlmostEqual(scores["Pearson", "scPertEcho"], 0.11890287231385818)
            for row in rows:
                delta = scores[row["Measure"], "scPertEcho"] - float(row["Estimate"])
                self.assertAlmostEqual(float(row["Difference"]), delta)
                self.assertLessEqual(float(row["Difference_lower"]), float(row["Difference_upper"]))

    def test_replay(self):
        with tempfile.TemporaryDirectory() as root:
            folder = Path(root) / "out"
            tables = reproduce(folder)
            self.assertEqual(len(tables), 9)
            with (folder / "estimates.csv").open(encoding="utf-8") as inp:
                values = list(csv.DictReader(inp))
            self.assertEqual(len(values), 20)
            self.assertAlmostEqual(float(values[0]["Eight-way (%)"]), 30.43857142857143)
            with (folder / "Label_summary.csv").open(encoding="utf-8") as inp:
                row = next(csv.DictReader(inp))
            self.assertEqual(row["Pairs"], "532")
            self.assertEqual(row["Relabellings at or above observed"], "1")
            with (folder / "Selective_pair_accuracy.csv").open(encoding="utf-8") as inp:
                own = list(csv.DictReader(inp))
            self.assertEqual(len(own), 80)
            self.assertAlmostEqual(float(own[1]["Pair accuracy (%)"]), 76.96456463576354)
            with self.assertRaises(FileExistsError):
                reproduce(folder)

if __name__ == "__main__":
    unittest.main()
