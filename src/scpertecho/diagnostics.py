"""Coverage and Pearson decomposition for the seven-state comparison."""

import csv
from itertools import product

import numpy as np

from .metrics import _eight_credit
from .reproduce import DATA, _write

MEASURES = [
    "All", "All eight covered", "Mixed panel",
    "True target covered", "True target not covered",
    "Pearson", "Shared_term", "Target_term",
]


def _correlations(xx, yy, xy, sx, sy, n):
    """Decompose the diagonal mean of the cross-target correlation matrix."""
    vx = np.diag(xx) - sx * sx / n
    vy = np.diag(yy) - sy * sy / n
    if (vx <= 0).any() or (vy <= 0).any():
        raise ValueError("Pearson correlation is undefined for a constant profile")
    corr = (xy - np.outer(sx, sy) / n) / np.outer(np.sqrt(vx), np.sqrt(vy))
    same = np.diag(corr).mean()
    shared = corr.mean()
    return same, shared, same - shared


def _coverage(states):
    expected = {
        (str(s["state"]), row + 1)
        for s in states for row in range(len(s["targets"]))
    }
    flags = {}
    with (DATA / "coverage_index.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            key = row["State"], int(row["Row"])
            value = int(row["Earlier measurement"])
            if key in flags or value not in (0, 1):
                raise ValueError("Invalid coverage row")
            flags[key] = value
    if flags.keys() != expected or sum(flags.values()) != 205:
        raise ValueError("Coverage index does not match the target profiles")
    return flags


def _summary(studies, scores, names):
    """Enumerate all 3,125 ordered resamples of five studies, retaining related states."""
    unique, index = np.unique(studies, return_inverse=True)
    n = len(unique)
    if len(studies) != 7 or n != 5 or names[0] != "scPertEcho":
        raise ValueError("Inconsistent study count or method order")
    draws = product(range(n), repeat=n)
    counts = np.array([[draw.count(j) for j in range(n)] for draw in draws])
    for j, measure in enumerate(MEASURES):
        values = scores[:, :, j]
        if j >= 5:
            # Correlations give each study equal weight.
            values = np.array([values[index == k].mean(axis=0) for k in range(n)])
            weights = counts / n
        else:
            # Accuracy gives each retained state equal weight.
            weights = counts[:, index]
            weights = weights / weights.sum(axis=1, keepdims=True)
        point = values.mean(axis=0)
        bootstrap = weights @ values
        differences = bootstrap[:, [0]] - bootstrap
        lower, upper = np.quantile(bootstrap, [0.025, 0.975], axis=0)
        dlo, dhi = np.quantile(differences, [0.025, 0.975], axis=0)
        for i, name in enumerate(names):
            yield [
                measure, name, point[i], lower[i], upper[i],
                point[0] - point[i], dlo[i], dhi[i],
            ]


def diagnostics(states, out):
    """Write by-state and aggregate results for prior coverage and Pearson terms."""
    flags = _coverage(states)
    names = states[0]["methods"]
    studies, detail, scores = [], [], []
    for s in states:
        state = str(s["state"])
        studies.append(str(s["experiment"]))
        panels = s["panels"]
        covered = np.array([flags[state, i + 1] for i in range(len(s["targets"]))], dtype=bool)
        positions = covered[panels]
        full = positions.all(axis=1)
        if not (full.any() and (~full).any() and positions.any(axis=1).all()):
            raise ValueError("Each state must contain both fully covered and mixed panels")
        values = []
        for k, method in enumerate(names):
            xx, yy, xy = s["xx"][k], s["yy"], s["xy"][k]
            credit = 100 * _eight_credit(xx, yy, xy, panels)
            corr = _correlations(xx, yy, xy, s["sums"][k + 1], s["sums"][0], int(s["genes"]))
            row = [
                credit.mean(), credit[full].mean(), credit[~full].mean(),
                credit[positions].mean(), credit[~positions].mean(), *corr,
            ]
            values.append(row)
            detail.append([state, method, len(covered), covered.sum(), full.sum(), *row])
        scores.append(values)
    _write(out, "diagnostic_states.csv", [
        "State", "Method", "Targets", "Covered targets", "Fully covered panels", *MEASURES,
    ], detail)
    _write(out, "diagnostic_summary.csv", [
        "Measure", "Method", "Estimate", "Lower", "Upper",
        "Difference", "Difference_lower", "Difference_upper",
    ], _summary(studies, np.array(scores), names))
