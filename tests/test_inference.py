"""Examples of inference, selection, and invalid input handling."""
from pathlib import Path
import tempfile
import unittest

import numpy as np

from scpertecho import contexts, load_model, predict_context, predict, select_panel
from scpertecho.predict import ROOT


class Inference(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.network = load_model()

    def test_panel(self):
        self.assertEqual(len(contexts()), 10)
        out = predict_context("iPSC", self.network)
        self.assertEqual(out["response"].shape, (20, 5647))
        self.assertEqual(out["target_names"][:3].tolist(), ["FECH", "RAB7A", "SQLE"])
        self.assertEqual(len(np.intersect1d(out["target_ids"], out["gene_names"])), 0)
        self.assertEqual(len(np.unique(select_panel(out["response"], out["target_ids"]))), 8)

    def test_custom_panel(self):
        with np.load(ROOT / "inputs/iPSC.npz", allow_pickle=False) as records:
            fields = {"target_ids", "target_names", "q_sources", "q_prior", "q_target", "q_basal"}
            data = {key: records[key][:2] if key in fields else records[key] for key in records}
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "panel.npz"
            np.savez(path, **data)
            result = predict(self.network, path)
            whole = predict_context("iPSC", self.network)
            np.testing.assert_allclose(result["response"], whole["response"][:2], atol=3e-6)
            data["q_sources"][0, :] = -1
            np.savez(path, **data)
            result = predict(self.network, path)
            self.assertEqual(result["source_count"][0], 0)
            data["q_sources"][0, 0] = -2
            np.savez(path, **data)
            with self.assertRaises(ValueError):
                predict(self.network, path)

    def test_unknown(self):
        with self.assertRaises(ValueError):
            predict_context("other", self.network)


class Selection(unittest.TestCase):
    def test_order_and_ties(self):
        x = np.array([[10], [0], [9], [5]], float)
        names = np.array(["b", "a", "d", "c"])
        np.testing.assert_array_equal(select_panel(x, names, 3), [1, 0, 3])
        np.testing.assert_array_equal(select_panel(x * 0, names, 4), [1, 0, 3, 2])

    def test_invalid(self):
        with self.assertRaises(ValueError):
            select_panel([[1], [0]], ["a", "a"], 2)
        with self.assertRaises(ValueError):
            select_panel([[1], [0]], ["a", "b"], 3)
