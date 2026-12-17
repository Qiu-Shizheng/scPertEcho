"""Two checks of target assignment on fixed benchmark predictions."""

import csv
from collections import defaultdict

import numpy as np

from .metrics import _pair_scores
from .reproduce import DATA, STATES, _write

N_SHUFFLES = 4999


def _groups():
    """Synchronize one reassignment of each target over states and predictors."""
    rng = np.random.default_rng(42)
    groups = defaultdict(list)
    with (DATA / "Blocks.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            groups[row["Block"]].append(row["Ensembl"])
    table = {}
    for block, members in sorted(groups.items()):
        width = len(members)
        draws = np.argsort(rng.random((N_SHUFFLES, width)), axis=1)
        permutations = np.vstack((np.arange(width), draws))
        for i, target in enumerate(members):
            if target in table:
                raise ValueError("Each target must belong to exactly one reassignment group")
            table[target] = block, members, permutations[:, i]
    if len(groups) != 25 or len(table) != 129:
        raise ValueError("Expected 129 genes in 25 groups")
    return table, len(groups)


def label_check(states, out):
    """Compute matched-group label randomizations using the frozen responses."""
    groups, block_count = _groups()
    studies = defaultdict(list)
    total_pairs = 0
    names = states[0]["methods"]
    for s in states:
        targets = s["targets"]
        index = {target: k for k, target in enumerate(targets)}
        i, j = np.triu_indices(len(targets), 1)
        eligible = np.array([
            a in groups and b in groups and groups[a][0] == groups[b][0]
            for a, b in zip(targets[i], targets[j])
        ])
        i, j = i[eligible], j[eligible]
        total_pairs += len(i)
        order = np.tile(np.arange(len(targets)), (N_SHUFFLES + 1, 1))
        for target, k in index.items():
            if target in groups:
                _, members, choices = groups[target]
                order[:, k] = np.array([index[u] for u in members])[choices]
        estimates = []
        row = np.arange(len(i))
        for k, xy in enumerate(s["xy"]):
            diff = xy[i] - xy[j]
            margins = diff[row, order[:, i]] - diff[row, order[:, j]]
            hits = _pair_scores(margins)
            # The first row is the observed assignment, before shuffling.
            np.testing.assert_array_equal(hits[0], _pair_scores(s["pair_contrasts"][k, eligible]))
            estimates.append(100 * hits.mean(axis=1))
        studies[str(s["experiment"])].append(np.stack(estimates))
    if total_pairs != 532 or len(studies) != 5:
        raise ValueError("Unexpected coverage for the matched-pair analysis")
    rates = np.mean([np.mean(a, axis=0) for a in studies.values()], axis=0)
    summary = []
    for name, rate in zip(names, rates):
        observed, null = rate[0], rate[1:]
        lo, med, hi = np.quantile(null, [0.025, 0.5, 0.975])
        summary.append([
            name, len(groups), block_count, total_pairs, observed, med, lo, hi,
            int(np.sum(null >= observed)), N_SHUFFLES,
        ])
    _write(out, "Label_summary.csv", [
        "Predictor", "Targets", "Blocks", "Pairs", "Observed (%)", "Median (%)",
        "Lower 2.5%", "Upper 97.5%", "Relabellings at or above observed", "Relabellings",
    ], summary)
    _write(out, "Label_distribution.csv", ["Relabelling", *names],
           ([i, *v] for i, v in enumerate(rates[:, 1:].T, 1)))


def _retention(distances, fraction):
    """Give tied pairs the same fractional weight at the selection boundary."""
    mass = len(distances) * fraction
    cutoff = np.sort(distances)[::-1][int(np.ceil(mass)) - 1]
    above = distances > cutoff
    tied = distances == cutoff
    share = (mass - above.sum()) / tied.sum()
    weights = above.astype(float) + share * tied
    if not 0 < share <= 1 or not np.isclose(weights.sum(), mass):
        raise ValueError("The retained weights do not sum to the requested fraction")
    return weights, cutoff, tied.sum(), share


def selective(states, out):
    """Score each predictor on its own retained pairs and on those retained by others."""
    by_state = []
    common = defaultdict(lambda: defaultdict(list))
    names = states[0]["methods"]
    n_pairs = 0
    for s in states:
        study = str(s["experiment"])
        population = STATES[str(s["state"])]
        pair = np.triu_indices(len(s["targets"]), 1)
        n_pairs += len(pair[0])
        scores = _pair_scores(s["pair_contrasts"])
        for k, selector in enumerate(names):
            distances = s["predicted_distances"][k][pair]
            for percentage in (25, 50, 75, 100):
                weights, cutoff, ties, share = _retention(distances, percentage / 100)
                rates = [100 * float(weights @ x / weights.sum()) for x in scores]
                by_state.append([
                    selector, population, percentage, len(distances), weights.sum(),
                    cutoff, ties, share, rates[k],
                ])
                for reader, rate in zip(names, rates):
                    common[selector, reader, percentage][study].append(rate)
    if n_pairs != 4685:
        raise ValueError("Expected 4,685 within-state target pairs")
    combined, comparison = [], []
    for key, by_study in common.items():
        selector, reader, percentage = key
        accuracy = np.mean([np.mean(a) for a in by_study.values()])
        comparison.append([selector, reader, percentage, accuracy])
        if selector == reader:
            combined.append([selector, percentage, n_pairs * percentage / 100, accuracy])
    _write(out, "Selective_pair_accuracy_by_state.csv", [
        "Predictor", "Cell population", "Pairs retained (%)", "Eligible pairs",
        "Effective pairs retained", "Predicted distance threshold", "Pairs tied at threshold",
        "Weight at threshold", "Accuracy (%)",
    ], by_state)
    _write(out, "Selective_pair_accuracy.csv", [
        "Predictor", "Pairs retained (%)", "Effective pairs retained", "Pair accuracy (%)",
    ], combined)
    _write(out, "Shared_pair_subsets.csv", [
        "Pair selector", "Predictor", "Pairs retained (%)", "Pair accuracy (%)",
    ], comparison)
