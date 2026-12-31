"""Offline inference on prepared perturbation and reference inputs."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json

import numpy as np
import torch

from .model import ScPertEcho

ROOT = Path(__file__).resolve().parent


def digest(f):
    h = hashlib.sha256()
    with open(f, "rb") as input_file:
        for chunk in iter(lambda: input_file.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def metadata():
    return json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))


def verify_files():
    for name, expected in metadata()["files"].items():
        if digest(ROOT / name) != expected:
            raise ValueError("File integrity check failed for " + name)


def load_model():
    weights = ROOT / "scPertEcho.pt"
    spec = metadata()
    if digest(weights) != spec["files"][weights.name]:
        raise ValueError("Weights differ from the model manifest")
    state = torch.load(weights, map_location="cpu", weights_only=True)
    network = ScPertEcho(state["prior.id_code.weight"].shape[0])
    network.load_state_dict(state, strict=True)
    if sum(p.numel() for p in network.parameters()) != spec["parameters"]:
        raise ValueError("Unexpected parameter count")
    return network.eval().requires_grad_(False)


@torch.inference_mode()
def predict(network, panel, features=None):
    """Predict one context from prepared arrays, returning aligned IDs and changes."""
    features = features or ROOT / "inputs" / "features.npz"
    with np.load(panel, allow_pickle=False) as records:
        bank = SimpleNamespace(**{k[2:]: torch.from_numpy(records[k])
                                  for k in records if k.startswith("b_")})
        query = {k[2:]: torch.from_numpy(records[k]) for k in records if k.startswith("q_")}
        if not all(torch.isfinite(x).all() for x in list(query.values())+list(vars(bank).values())):
            raise ValueError("Features must be finite")
        gene_ids = records["gene_ids"]
        axes = {k: records[k] for k in ["target_ids", "target_names", "gene_names"]}
    n, m = len(axes["target_ids"]), len(gene_ids)
    if n < 1 or m < 1 or len(axes["gene_names"]) != m or len(axes["target_names"]) != n:
        raise ValueError("Mismatched input dimensions")
    if (len(np.unique(gene_ids)) != m or len(np.unique(axes["target_ids"])) != n
            or len(np.unique(axes["gene_names"])) != m):
        raise ValueError("Duplicate targets or genes")
    if len(np.intersect1d(axes["target_ids"], axes["gene_names"])):
        raise ValueError("Remove target genes from the scored gene axis")
    if (gene_ids < 0).any() or gene_ids.max() >= network.prior.id_code.num_embeddings:
        raise ValueError("Gene index outside the embedding vocabulary")
    with np.load(features, allow_pickle=False) as dictionary:
        order = dictionary["gene_ids"]
        if order.ndim != 1 or not np.all(order[1:] > order[:-1]):
            raise ValueError("Feature dictionary indices must be sorted and unique")
        positions = np.searchsorted(order, gene_ids)
        if np.any(positions >= len(order)) or not np.array_equal(order[positions], gene_ids):
            raise ValueError("Gene index missing from the feature table")
        bank.gsem = torch.from_numpy(dictionary["gsem"][positions])
        bank.gene_prior = torch.from_numpy(dictionary["gene_prior"][positions])
    if not torch.isfinite(bank.gsem).all() or not torch.isfinite(bank.gene_prior).all():
        raise ValueError("Gene features must be finite")
    bank.gene_ids = torch.from_numpy(gene_ids).long()
    bank.out_basis = network.recovery.decoder(network.recovery.dictionary(
        torch.cat((bank.gsem, bank.gene_prior), dim=1)))
    source = query["sources"]
    if (source.ndim != 2 or len(source) != n or source.shape[1] < 1 or
        source.min() < -1 or source.max() >= len(bank.context_ids) or
        not len(bank.context_ids)):
        raise ValueError("Reference record indices must be valid, with -1 for padding")
    if bank.context_ids.min() < 0 or bank.context_ids.max() >= len(query["context"])-1:
        raise ValueError("Reference context outside the source context table")
    if torch.any(query["prior_sd"] <= 0) or torch.any(bank.sd <= 0):
        raise ValueError("Source scales must be positive")
    per_target = {"prior", "basal", "target", "sources"}
    g = torch.arange(m)
    result = []
    for start in range(0, n, 24):
        subset = {k: v[start:start+24] if k in per_target else v for k, v in query.items()}
        result.append(network(bank, g, subset).numpy())
    response = np.concatenate(result)
    if response.shape != (n, m) or not np.isfinite(response).all():
        raise ValueError("Invalid response matrix")
    return {**axes, "response": response, "source_count": (source >= 0).sum(1).numpy(),
            "source_reference": query["baseline"].numpy()}


def contexts():
    """Return the target and readout dimensions of every prepared panel."""
    return {name: (row["targets"], row["genes"]) for name, row in metadata()["contexts"].items()}


def predict_context(name, network=None):
    """Run an included panel, optionally reusing a loaded model across panels."""
    spec = metadata()
    if name not in spec["contexts"]:
        raise ValueError(f"Unknown context {name!r}. Choose from {', '.join(contexts())}")
    item = spec["contexts"][name]
    for path in [item["input"], "inputs/features.npz"]:
        if digest(ROOT / path) != spec["files"][path]:
            raise ValueError(f"Invalid input file {path}")
    output = predict(network if network is not None else load_model(), ROOT / item["input"])
    if output["response"].shape != (item["targets"], item["genes"]):
        raise ValueError("Unexpected response shape for " + name)
    return output


def verify():
    """Verify packaged files and compare predictions with stored numerical checks."""
    verify_files()
    network = load_model()
    results = {}
    for name, row in metadata()["contexts"].items():
        response = predict_context(name, network)["response"]
        np.testing.assert_allclose(response[np.array(row["rows"]), np.array(row["columns"])],
                                   row["check_values"], rtol=2e-5, atol=3e-6)
        results[name] = response.shape
    return results
