"""Daily monitor statistics.

Each monitor reduces one day's deployment batch to a single scalar. Label-free
monitors are available immediately; label-based monitors (AUROC, sensitivity)
assume labels arrive with a delay (handled by the evaluation loop). The alarm
logic in :mod:`drift_monitor.alarms` is applied identically to every monitor,
so they are compared fairly.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.stats import ks_2samp, wasserstein_distance
from sklearn.metrics import roc_auc_score

# Monitor name -> whether it needs labels. Order is the display order.
MONITOR_INFO: dict[str, dict[str, bool]] = {
    "mean_prob": {"label_based": False},
    "pos_rate": {"label_based": False},
    "mean_confidence": {"label_based": False},
    "mean_entropy": {"label_based": False},
    "ks_score": {"label_based": False},
    "intensity_shift": {"label_based": False},
    "sharpness": {"label_based": False},
    "embedding_maha": {"label_based": False},
    "auroc": {"label_based": True},
    "sensitivity": {"label_based": True},
}

LABEL_FREE = [m for m, v in MONITOR_INFO.items() if not v["label_based"]]
LABEL_BASED = [m for m, v in MONITOR_INFO.items() if v["label_based"]]


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #
def _entropy(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(p * np.log(p) + (1 - p) * np.log(1 - p))


def laplacian_variance(images: np.ndarray) -> np.ndarray:
    """Per-image variance of the discrete Laplacian (a sharpness proxy; lower
    means blurrier). ``images`` is ``uint8`` ``(N, H, W)``."""
    x = images.astype(np.float32)
    lap = (
        -4 * x[:, 1:-1, 1:-1]
        + x[:, :-2, 1:-1] + x[:, 2:, 1:-1]
        + x[:, 1:-1, :-2] + x[:, 1:-1, 2:]
    )
    return lap.reshape(len(x), -1).var(axis=1)


def prepare_reference(reference: dict[str, np.ndarray]) -> dict[str, Any]:
    """Augment the saved reference stats with values reused every day
    (the inverse embedding covariance for the Mahalanobis monitor)."""
    ref = dict(reference)
    ref["emb_inv_cov"] = np.linalg.inv(reference["emb_cov"])
    return ref


# --------------------------------------------------------------------------- #
# Monitors
# --------------------------------------------------------------------------- #
def compute_day_monitors(
    probs: np.ndarray,
    embeddings: np.ndarray,
    images: np.ndarray,
    labels: np.ndarray,
    reference: dict[str, Any],
    threshold: float,
) -> dict[str, float]:
    """All monitor statistics for one day. Label-based entries are ``nan`` if the
    day has a single class (AUROC undefined)."""
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    intensity = images.reshape(len(images), -1).mean(axis=1) / 255.0

    diff = embeddings - reference["emb_mean"]
    maha = np.sqrt(np.einsum("ij,jk,ik->i", diff, reference["emb_inv_cov"], diff))

    out = {
        "mean_prob": float(p.mean()),
        "pos_rate": float((probs >= threshold).mean()),
        "mean_confidence": float(np.maximum(p, 1 - p).mean()),
        "mean_entropy": float(_entropy(p).mean()),
        "ks_score": float(ks_2samp(p, reference["scores"]).statistic),
        "intensity_shift": float(wasserstein_distance(intensity, reference["intensity"])),
        "sharpness": float(laplacian_variance(images).mean()),
        "embedding_maha": float(maha.mean()),
    }

    if len(np.unique(labels)) > 1:
        pred = (probs >= threshold).astype(int)
        tp = int(((pred == 1) & (labels == 1)).sum())
        fn = int(((pred == 0) & (labels == 1)).sum())
        out["auroc"] = float(roc_auc_score(labels, probs))
        out["sensitivity"] = tp / (tp + fn) if (tp + fn) else float("nan")
    else:
        out["auroc"] = float("nan")
        out["sensitivity"] = float("nan")
    return out


def bootstrap_ci(
    labels: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    metric: str = "auroc",
    n: int = 500,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Point estimate and (2.5%, 97.5%) bootstrap CI for a label-based metric."""
    rng = np.random.default_rng(seed)
    idx_all = np.arange(len(labels))

    def _metric(idx: np.ndarray) -> float:
        y, pr = labels[idx], probs[idx]
        if len(np.unique(y)) < 2:
            return float("nan")
        if metric == "auroc":
            return float(roc_auc_score(y, pr))
        pred = (pr >= threshold).astype(int)
        tp = int(((pred == 1) & (y == 1)).sum())
        fn = int(((pred == 0) & (y == 1)).sum())
        return tp / (tp + fn) if (tp + fn) else float("nan")

    point = _metric(idx_all)
    samples = [_metric(rng.integers(0, len(labels), len(labels))) for _ in range(n)]
    samples = np.array([s for s in samples if not np.isnan(s)])
    if samples.size == 0:
        return point, float("nan"), float("nan")
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return point, float(lo), float(hi)
