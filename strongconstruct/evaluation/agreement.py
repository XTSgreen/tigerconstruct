"""Agreement between an automated judge and an expert panel."""
from __future__ import annotations

from typing import Sequence

import numpy as np
from sklearn.metrics import cohen_kappa_score

from .reliability import icc


def bland_altman(judge: Sequence[float], expert: Sequence[float]) -> dict:
    a = np.asarray(judge, dtype=float)
    b = np.asarray(expert, dtype=float)
    diff = a - b
    bias = float(diff.mean())
    sd = float(diff.std(ddof=1))
    return {"bias": bias, "sd": sd, "loa_low": bias - 1.96 * sd, "loa_high": bias + 1.96 * sd,
            "mae": float(np.abs(diff).mean())}


def threshold_metrics(judge: Sequence[float], expert: Sequence[float], cut: int = 4) -> dict:
    a = np.asarray(judge) >= cut
    b = np.asarray(expert) >= cut
    tp = int((a & b).sum())
    fp = int((a & ~b).sum())
    fn = int((~a & b).sum())
    tn = int((~a & ~b).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    specificity = tn / (tn + fp) if tn + fp else 0.0
    return {
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "precision": float(precision), "recall": float(recall),
        "specificity": float(specificity), "accuracy": float((tp + tn) / len(a)),
        "kappa": float(cohen_kappa_score(a.astype(int), b.astype(int))),
    }


def summarize(judge: Sequence[float], expert: Sequence[float]) -> dict:
    i = icc(np.column_stack([judge, expert]))
    return {**bland_altman(judge, expert), **threshold_metrics(judge, expert), "icc21": i["icc21"]}
