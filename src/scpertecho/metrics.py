"""Metrics for aligned response profiles and their cross-products."""

import numpy as np


def _pair_scores(margins):
    return (margins > 0).astype(float) + 0.5 * (margins == 0)


def _eight_credit(xx, yy, xy, panels):
    """Rank-one credit per observation. Rows of xy index forecasts, columns index observations."""
    def center(matrix):
        sub = matrix[panels[:, :, None], panels[:, None, :]]
        sub -= sub.mean(axis=2, keepdims=True)
        sub -= sub.mean(axis=1, keepdims=True)
        return sub

    def norms(matrix):
        squared = np.diagonal(center(matrix), axis1=1, axis2=2)
        floor = max(1e-24, np.diag(matrix).max() * 1e-12)
        return np.sqrt(np.where(squared < floor, 0.0, squared))

    denom = norms(xx)[:, :, None] * norms(yy)[:, None, :]
    sims = np.divide(center(xy), denom, out=np.zeros_like(denom), where=denom > 0)
    winners = np.isclose(sims, sims.max(axis=1, keepdims=True), atol=1e-10, rtol=0.0)
    correct = np.diagonal(winners, axis1=1, axis2=2)
    return correct / winners.sum(axis=1)


def _eight_way(xx, yy, xy, panels):
    return float(_eight_credit(xx, yy, xy, panels).mean())


def _expression(xx, yy, xy, x_sums, y_sums, n_genes):
    """Mean per-profile Pearson correlation and mean squared error."""
    vx = np.diag(xx) - x_sums**2 / n_genes
    vy = np.diag(yy) - y_sums**2 / n_genes
    numerator = np.diag(xy) - x_sums * y_sums / n_genes
    if (vx <= 0).any() or (vy <= 0).any():
        raise ValueError("Pearson correlation requires variation across genes in each profile")
    corr = numerator / np.sqrt(vx * vy)
    mse = np.diag(xx + yy - 2 * xy) / n_genes
    return float(corr.mean()), float(mse.mean())


def score_profiles(forecasts, observed):
    """Score one group of eight matched profiles after gene exclusion.

    Each row represents one target. Align both target and gene orders in advance.
    The two accuracy fields are percentages. Pearson and MSE use the original
    expression-change units. Values are equally weighted within this group.
    """
    x, y = (np.asarray(a, dtype=float) for a in (forecasts, observed))
    if x.ndim != 2 or x.shape != y.shape or x.shape[0] != 8 or x.shape[1] < 2:
        raise ValueError("Each matrix must have eight targets and at least two downstream genes")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Every profile entry must be finite")
    if np.any(np.ptp(x, axis=1) == 0) or np.any(np.ptp(y, axis=1) == 0):
        raise ValueError("Pearson correlation is undefined for a constant profile")

    i, j = np.triu_indices(8, 1)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        margins = np.einsum("ij,ij->i", x[i] - x[j], y[i] - y[j])
        xx, yy, xy = x @ x.T, y @ y.T, x @ y.T
        top = _eight_way(xx, yy, xy, np.arange(8)[None, :])
        # Direct centering avoids cancellation when profiles have large means.
        a, b = x - x.mean(1, keepdims=True), y - y.mean(1, keepdims=True)
        corr = np.sum(a * b, axis=1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
        return {
            "pair_accuracy_pct": float(100 * _pair_scores(margins).mean()),
            "eight_way_accuracy_pct": 100 * top,
            "pearson": float(corr.mean()),
            "mse": float(np.mean((x - y)**2)),
        }
