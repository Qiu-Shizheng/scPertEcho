"""Assign two response profiles on a shared set of genes."""

import csv
from pathlib import Path

import numpy as np


def _unique(items, label, allow_empty=False):
    if isinstance(items, (str, bytes)):
        raise ValueError(f"Provide a sequence of {label}")
    values = list(items)
    if (
        (not values and not allow_empty)
        or any(not isinstance(x, str) or not x or x.strip() != x for x in values)
        or len(values) != len(set(values))
    ):
        raise ValueError(f"Expected unique, nonempty {label}")
    return values


def match_profiles(forecasts, observed, forecast_ids, observed_ids, genes, exclude):
    """Return the lower-cost assignment of two forecasts to two measured profiles.

    Both matrices have two rows and the same gene order. Each entry is a change
    from a control group. Genes in exclude are removed before computing costs.
    An exact tie has no preferred assignment.
    """
    genes = _unique(genes, "gene identifiers")
    forecast_ids = _unique(forecast_ids, "candidate identifiers")
    observed_ids = _unique(observed_ids, "sample identifiers")
    if len(forecast_ids) != 2 or len(observed_ids) != 2:
        raise ValueError("Provide exactly two forecasts and two measurements")
    f, o = (np.asarray(x, dtype=float) for x in (forecasts, observed))
    if f.shape != (2, len(genes)) or o.shape != f.shape:
        raise ValueError("Each matrix needs two rows and one column per named gene")

    excluded = set(_unique(exclude, "excluded genes", allow_empty=True))
    keep = np.array([g not in excluded for g in genes])
    a, b = f[:, keep], o[:, keep]
    if not keep.any() or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError("Provide at least one retained gene and finite entries for all retained genes")
    with np.errstate(over="raise", invalid="raise"):
        direct = float(np.square(a - b).sum())
        swapped = float(np.square(a - b[::-1]).sum())
        # Evaluate half the difference in costs without subtracting two large sums.
        margin = float(np.sum((a[0] - a[1]) * (b[0] - b[1])))
    order = observed_ids if margin > 0 else observed_ids[::-1]
    return {
        "genes_used": int(keep.sum()),
        "genes_excluded": int((~keep).sum()),
        "direct_cost": direct,
        "swapped_cost": swapped,
        "tie": margin == 0,
        "assignment": None if margin == 0 else dict(zip(forecast_ids, order)),
    }


def _rows(path, required, single_column=False):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = _unique(reader.fieldnames or [], "column names")
        if not set(required) <= set(fields) or (single_column and fields != required):
            raise ValueError(f"{path} must contain {', '.join(required)}")
        rows = list(reader)
    if any(None in row or None in row.values() for row in rows):
        raise ValueError(f"Expected rectangular CSV data in {path}")
    return rows


def match_files(forecasts, observed, panel, exclude):
    """Read profile CSVs, aligning gene columns by identifier."""
    def identifiers(path, allow_empty):
        rows = _rows(path, ["canonical_gene"], single_column=True)
        return _unique([r["canonical_gene"] for r in rows], "gene identifiers", allow_empty)

    genes = identifiers(panel, False)
    excluded = set(identifiers(exclude, True))
    if "sample_id" in genes:
        raise ValueError("sample_id is reserved for the row identifier")
    keep = [g for g in genes if g not in excluded]
    ids, values = [], []
    for path in (forecasts, observed):
        rows = _rows(path, ["sample_id", *keep])
        ids.append([r["sample_id"] for r in rows])
        values.append([[0.0 if g in excluded else float(r[g]) for g in genes] for r in rows])
    return match_profiles(*values, *ids, genes, excluded)
