"""Check inference on artificial encoded tensors, with and without source measurements."""

import unittest
from importlib.util import find_spec


@unittest.skipUnless(find_spec("torch"), "Install the inference extra to run this test")
class TestNetwork(unittest.TestCase):
    def test_missing_sources_and_gene_order(self):
        import torch
        from scpertecho.network import ScPertEcho

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = ScPertEcho(15).eval()
            bank = model.encode_sources(
                torch.randn(15, 128),
                torch.randn(15, 134),
                torch.tensor([0, 1, 0]),
                torch.randn(3, 15),
                torch.zeros(3, 15),
                torch.zeros(2, 15),
                torch.ones(2, 15),
                torch.randn(2, 15),
                torch.zeros(3, 6),
                torch.tensor([True, False]),
                [torch.arange(15)] * 2,
            )
            q = dict(
                prior=torch.zeros(2, 134),
                target=torch.randn(2, 128),
                basal=torch.randn(2, 3),
                context=torch.randn(3, 514),
                control_features=torch.randn(15, 2),
                sources=torch.tensor([[0, 1], [-1, -1]]),
                distance=torch.zeros(2),
                ranks=torch.zeros(2),
                prior_logit=torch.zeros(15),
                prior_sd=torch.ones(15),
                baseline=torch.zeros(15),
            )
            genes = torch.arange(15)
            p = model.predict(bank, genes, q)
            self.assertEqual(p.shape, (2, 15))
            prior = model.predict(bank, genes, q, retrieve=False)
            torch.testing.assert_close(p[1], prior[1])
            self.assertFalse(torch.allclose(p[0], prior[0]))
            selected = torch.tensor([9, 2, 4])
            torch.testing.assert_close(
                p[:, selected], model.predict(bank, selected, q), rtol=1e-5, atol=1e-6
            )
            for bad in [[1, 1], [-1], [15]]:
                with self.assertRaises(ValueError):
                    model.predict(bank, torch.tensor(bad), q)
            with self.assertRaises(ValueError):
                model.predict(bank, genes, {**q, "sources": torch.tensor([[3], [0]])})
            with self.assertRaises(RuntimeError):
                model.train().predict(bank, genes, q)
