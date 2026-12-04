"""Inter-rater reliability statistics for ordinal 1-5 ratings."""
from __future__ import annotations

import itertools
from typing import List, Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score


def icc(matrix: Sequence[Sequence[int]]) -> dict:
    """Two-way random-effects, absolute-agreement ICC(2,1) and ICC(2,k)."""
    x = np.asarray(matrix, dtype=float)
    n, k = x.shape
    grand = x.mean()
    row = x.mean(axis=1)
    col = x.mean(axis=0)
    sst = ((x - grand) ** 2).sum()
    ssb = k * ((row - grand) ** 2).sum()
    ssc = n * ((col - grand) ** 2).sum()
    sse = sst - ssb - ssc
    msb = ssb / (n - 1)
    msc = ssc / (k - 1)
    mse = sse / ((n - 1) * (k - 1))
    icc21 = (msb - mse) / (msb + (k - 1) * mse + k * (msc - mse) / n)
    icc2k = (msb - mse) / (msb + (msc - mse) / n)
    return {"icc21": float(icc21), "icc2k": float(icc2k)}


def mean_pairwise_qwk(matrix: Sequence[Sequence[int]]) -> float:
    x = np.asarray(matrix, dtype=int)
    scores = []
    for a, b in itertools.combinations(range(x.shape[1]), 2):
        scores.append(cohen_kappa_score(x[:, a], x[:, b], weights="quadratic"))
    return float(np.mean(scores))


def krippendorff_alpha_ordinal(matrix: Sequence[Sequence[int]]) -> float:
    x = np.asarray(matrix, dtype=int)
    n, k = x.shape
    values = sorted(set(x.flatten()))
    index = {v: i for i, v in enumerate(values)}
    m = len(values)
    observed = np.zeros((m, m))
    for row in x:
        for a, b in itertools.permutations(range(k), 2):
            observed[index[row[a]], index[row[b]]] += 1
    n_c = observed.sum(axis=1)
    total = observed.sum()
    expected = np.outer(n_c, n_c) / (total - 1)
    np.fill_diagonal(expected, n_c * (n_c - 1) / (total - 1))

    def delta(c: int, j: int) -> float:
        lo, hi = min(c, j), max(c, j)
        return (n_c[lo:hi + 1].sum() - (n_c[lo] + n_c[hi]) / 2) ** 2

    do = sum(observed[c, j] * delta(c, j) for c in range(m) for j in range(m))
    de = sum(expected[c, j] * delta(c, j) for c in range(m) for j in range(m))
    return float(1 - do / de)


def summarize(matrix: Sequence[Sequence[int]]) -> dict:
    x = np.asarray(matrix, dtype=int)
    spread = x.max(axis=1) - x.min(axis=1)
    return {
        **icc(x),
        "qwk": mean_pairwise_qwk(x),
        "alpha": krippendorff_alpha_ordinal(x),
        "exact_agreement": float((spread == 0).mean()),
        "within_one": float((spread <= 1).mean()),
        "range_ge2": float((spread >= 2).mean()),
    }
