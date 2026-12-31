"""Benchmark scPertEcho on seven human cell states.

Install the package and run python examples/benchmark.py --check.
The bundled measurements.npz contains mean perturbation effects on the
log1p counts per 10,000 scale. Each state has an ordered list of Ensembl
target IDs and a measured response matrix. Columns index the common gene_ids.
The five public data sources are identified by GEO accession in STUDIES.
Panel gain averages seven state-specific decisions. Matching, Pearson and
MSE average states within each study and then average the five studies.
"""

import argparse
from pathlib import Path

import numpy as np

from scpertecho import load_model, predict_context


STUDIES = {
    "GSM2406681": ("K562",),
    "GSE92872": ("jurkat",),
    "GSE303158": ("primed", "naive"),
    "GSE124703": ("iPSC", "day7neuron"),
    "GSE127199": ("H1_definitive_endoderm",),
}


def order(actual, expected):
    """Return the unique permutation from incoming to expected identifiers."""
    index = {key: i for i, key in enumerate(actual)}
    if len(index) != len(actual) or len(set(expected)) != len(expected) or set(index) != set(expected):
        raise ValueError("Duplicate or mismatched identifiers")
    return [index[key] for key in expected]


def distances(x, y):
    """Return Euclidean distances between rows."""
    return np.array([np.linalg.norm(y - row, axis=1) for row in x])


def select_eight(x):
    """Begin with the most distant pair, then maximize distance to the nearest selection."""
    d = distances(x, x)
    i, j = np.triu_indices(len(x), 1)
    first = d[i, j].argmax()
    chosen = [i[first], j[first]]
    while len(chosen) < 8:
        nearest = d[chosen].min(axis=0)
        nearest[chosen] = -np.inf
        chosen.append(nearest.argmax())
    return chosen


def evaluate(name, network, data):
    prediction = predict_context(name, network)
    rows = order(prediction["target_ids"], data[name + "_targets"])
    cols = order(prediction["gene_names"], data["gene_ids"])
    x = prediction["response"][np.ix_(rows, cols)].astype(float)
    chosen = select_eight(x)
    y = data[name + "_measured"].astype(float)
    if y.shape != x.shape or not np.isfinite(y).all() or x.shape[1] != 5647:
        raise ValueError(f"Invalid data for {name}")

    # Compare the costs of the two possible assignments. A tie earns half credit.
    i, j = np.triu_indices(len(x), 1)
    d = distances(x, y) ** 2
    right, swapped = d[i, i] + d[j, j], d[i, j] + d[j, i]
    accuracy = 100 * np.mean((right < swapped) + 0.5 * (right == swapped))

    # A uniform random panel has the same expected mean distance as all target pairs.
    measured = distances(y, y)
    subset = measured[np.ix_(chosen, chosen)]
    gain = 100 * (subset[np.triu_indices(8, 1)].mean() / measured[i, j].mean() - 1)
    pearson = np.mean([np.corrcoef(a, b)[0, 1] for a, b in zip(x, y)])
    mse = np.mean((x - y) ** 2)
    return len(x), len(i), [accuracy, gain, pearson, mse]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Check the published aggregate scores")
    args = parser.parse_args()
    network = load_model()
    total, pairs, studies, gains = 0, 0, [], []

    def report(name, n, m, scores):
        print(f"{name:24} {n:5} {m:6} {scores[0]:9.3f} {scores[1]:10.3f} "
              f"{scores[2]:9.6f} {scores[3]:10.7f}")

    print(f"{'State':24} {'N':>5} {'Pairs':>6} {'Match %':>9} {'Gain %':>10} "
          f"{'Pearson':>9} {'MSE':>10}")
    with np.load(Path(__file__).with_name("measurements.npz"), allow_pickle=False) as data:
        for states in STUDIES.values():
            scores = []
            for name in states:
                n, m, result = evaluate(name, network, data)
                report(name, n, m, result)
                scores.append(result)
                gains.append(result[1])
                total += n
                pairs += m
            studies.append(np.mean(scores, axis=0))
    overall = np.mean(studies, axis=0)
    overall[1] = np.mean(gains)
    report("Aggregate", total, pairs, overall)
    print("Gain averages states. Matching, Pearson and MSE average studies.")
    if args.check:
        if (total, pairs) != (242, 4685):
            raise ValueError("Unexpected number of profiles or pairs")
        np.testing.assert_allclose(overall, [71.08189415, 18.92739087, 0.11931880, 0.003013815],
                                   rtol=1e-5, atol=1e-7)
        print("All four aggregate scores match.")


if __name__ == "__main__":
    main()
