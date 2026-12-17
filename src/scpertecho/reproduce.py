"""Reproduce the published comparison from bundled aggregate statistics."""

import csv
import hashlib
import tempfile
from pathlib import Path

import numpy as np

from .metrics import _eight_way, _expression, _pair_scores

DATA = Path(__file__).with_name("benchmark")
STATES = {
    "Adamson_K562": "K562 leukaemia",
    "jurkat": "Jurkat T leukaemia",
    "primed": "Primed hPES10",
    "naive": "Naive hPES10",
    "iPSC": "iPS cells",
    "day7neuron": "Day-7 neurons",
    "H1_definitive_endoderm": "H1 endoderm",
}
HEADERS = [
    "Method", "Pair matching (%)", "Eight-way (%)", "Distance ratio",
    "Pearson correlation", "Mean squared error",
]


def _verify():
    expected = {"Blocks.csv", "expected.csv", "coverage_index.csv"} | {f"state{i}.npz" for i in range(1, 8)}
    for line in (DATA / "SHA256SUMS").read_text(encoding="ascii").splitlines():
        digest, name = line.split()
        if name not in expected or hashlib.sha256((DATA / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Data integrity check failed for {name}")
        expected.remove(name)
    if expected:
        raise ValueError("The input manifest is incomplete")


def _states():
    """Load numeric and string arrays without accepting pickled objects."""
    states = []
    for i, state_id in enumerate(STATES, start=1):
        with np.load(DATA / f"state{i}.npz", allow_pickle=False) as archive:
            state = dict(archive)
        if str(state["state"]) != state_id or int(state["genes"]) != 5647:
            raise ValueError(f"Unexpected metadata for {state_id}")
        if states and not np.array_equal(states[0]["methods"], state["methods"]):
            raise ValueError("Prediction order differs across states")
        states.append(state)
    return states


def _write(folder, filename, headers, rows):
    with (folder / filename).open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        writer.writerows(rows)


def _distance_ratio(predicted, measured):
    """Recalculate the panel statistic for the archived distance matrices."""
    i, j = np.triu_indices(len(predicted), 1)
    start = np.argmax(predicted[i, j])
    panel = [i[start], j[start]]
    while len(panel) < 8:
        minima = predicted[panel].min(axis=0)
        minima[panel] = -np.inf
        panel.append(np.argmax(minima))
    actual = measured[np.ix_(panel, panel)][np.triu_indices(8, 1)]
    return float(actual.mean() / measured[i, j].mean())


def _score(states, out):
    names = states[0]["methods"]
    by_state = []
    values = []
    studies = []
    for s in states:
        study = str(s["experiment"])
        studies.append(study)
        rows = []
        for k, name in enumerate(names):
            xx, yy, xy = s["xx"][k], s["yy"], s["xy"][k]
            pair = 100 * _pair_scores(s["pair_contrasts"][k]).mean()
            top1 = 100 * _eight_way(xx, yy, xy, s["panels"])
            ratio = _distance_ratio(s["predicted_distances"][k], s["measured_distances"])
            corr, mse = _expression(xx, yy, xy, s["sums"][k + 1], s["sums"][0], int(s["genes"]))
            values_k = [pair, top1, ratio, corr, mse]
            rows.append(values_k)
            by_state.append([str(s["state"]), name, *values_k])
        values.append(rows)

    matrix = np.stack(values)
    study_means = [matrix[np.array(studies) == study].mean(0) for study in sorted(set(studies))]
    estimate = np.mean(study_means, axis=0)
    estimate[:, 1:3] = matrix[:, :, 1:3].mean(axis=0)
    with (DATA / "expected.csv").open(encoding="utf-8") as stream:
        reference = csv.reader(stream)
        if next(reference) != HEADERS:
            raise ValueError("Unexpected reference table columns")
        expected = {name: row for name, *row in reference}
    if set(expected) != set(names) or estimate.shape != (20, 5):
        raise ValueError("Unexpected number or identity of benchmark methods")
    np.testing.assert_allclose(
        estimate, np.array([expected[m] for m in names], float),
        atol=1e-9, rtol=0, equal_nan=False,
    )
    _write(out, "estimates.csv", HEADERS, ([m, *row] for m, row in zip(names, estimate)))
    _write(out, "by_state.csv", ["State", *HEADERS], by_state)


def reproduce(output, analysis="all"):
    """Write verified CSVs into a new directory and return their paths.

    Accepted analyses are 'score', 'labels', 'selective', 'diagnostics' and 'all'.
    """
    from .diagnostics import diagnostics
    from .sensitivity import label_check, selective

    actions = {
        "score": _score,
        "labels": label_check,
        "selective": selective,
        "diagnostics": diagnostics,
    }
    if analysis not in (*actions, "all"):
        raise ValueError("Choose score, labels, selective, diagnostics or all")
    dest = Path(output)
    if dest.exists() or dest.is_symlink():
        raise FileExistsError(f"Choose a new output directory. {dest} already exists.")
    _verify()
    states = _states()
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as staging:
        path = Path(staging)
        for key, action in actions.items():
            if analysis in (key, "all"):
                action(states, path)
        files = sorted(path.glob("*.csv"))
        dest.mkdir()
        for f in files:
            f.replace(dest / f.name)
        return [dest / f.name for f in files]
