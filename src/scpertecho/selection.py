"""Choose a panel using predicted expression changes alone."""

import numpy as np


def select_panel(response, target_ids, budget=8):
    """Return input row indices in selection order, using Euclidean distance.

    Begin with the most distant pair. Add the point with greatest distance
    to its nearest selected neighbour. Resolve ties by ascending target ID.
    """
    x = np.asarray(response, dtype=np.float64)
    ids = np.asarray(target_ids)
    if x.ndim != 2 or not x.shape[1] or not np.isfinite(x).all():
        raise ValueError("Expected a finite target-by-gene response matrix")
    if ids.shape != (len(x),) or len(np.unique(ids)) != len(x):
        raise ValueError("Provide one unique identifier per prediction")
    if not isinstance(budget, (int, np.integer)) or not 2 <= budget <= len(x):
        raise ValueError("Budget must be an integer between two and the number of targets")
    order = np.argsort(ids, kind="stable")
    x = x[order]
    # One row of distances at a time bounds memory for large gene panels.
    def distances(index):
        delta = x - x[index]
        return np.einsum("ij,ij->i", delta, delta)

    maximum = -1.0
    for left in range(len(x) - 1):
        row = distances(left)[left + 1:]
        right = int(np.argmax(row))
        if row[right] > maximum:
            maximum = row[right]
            selected = [left, left + 1 + right]
    nearest = np.minimum(distances(selected[0]), distances(selected[1]))
    while len(selected) < budget:
        nearest[selected] = -np.inf
        index = int(np.argmax(nearest))
        selected.append(index)
        nearest = np.minimum(nearest, distances(index))
    return order[selected]
