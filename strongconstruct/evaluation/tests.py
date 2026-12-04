"""Hypothesis tests, effect sizes, and resampling utilities."""
from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
from scipy import stats


def bootstrap_ci(values: Sequence[float], stat: Callable = np.mean, n_boot: int = 10000,
                 alpha: float = 0.05, seed: int = 42) -> list:
    rng = np.random.default_rng(seed)
    x = np.asarray(values, dtype=float)
    draws = [stat(rng.choice(x, len(x), replace=True)) for _ in range(n_boot)]
    return [float(np.percentile(draws, 100 * alpha / 2)), float(np.percentile(draws, 100 * (1 - alpha / 2)))]


def cliffs_delta(a: Sequence[float], b: Sequence[float]) -> float:
    """Positive values indicate that group b tends to be higher."""
    x = np.asarray(a, dtype=float)[:, None]
    y = np.asarray(b, dtype=float)[None, :]
    gt = (x > y).sum()
    lt = (x < y).sum()
    return float((lt - gt) / (len(a) * len(b)))


def paired_wilcoxon(a: Sequence[float], b: Sequence[float]) -> dict:
    result = stats.wilcoxon(a, b)
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    diff = diff[diff != 0]
    ranks = stats.rankdata(np.abs(diff)) if len(diff) else np.array([])
    r = float((ranks[diff > 0].sum() - ranks[diff < 0].sum()) / ranks.sum()) if len(diff) else 0.0
    return {"statistic": float(result.statistic), "p": float(result.pvalue), "r": r}


def independent_mann_whitney(a: Sequence[float], b: Sequence[float]) -> dict:
    result = stats.mannwhitneyu(a, b, alternative="two-sided")
    return {"statistic": float(result.statistic), "p": float(result.pvalue), "cliffs_delta": cliffs_delta(a, b)}


def holm(pvalues: Sequence[float]) -> list:
    order = np.argsort(pvalues)
    m = len(pvalues)
    adjusted = [0.0] * m
    running = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * pvalues[idx])
        running = max(running, value)
        adjusted[idx] = running
    return adjusted


def fisher_ci(rho: float, n: int, alpha: float = 0.05) -> list:
    z = np.arctanh(rho)
    se = 1 / np.sqrt(n - 3)
    critical = stats.norm.ppf(1 - alpha / 2)
    return [float(np.tanh(z - critical * se)), float(np.tanh(z + critical * se))]
