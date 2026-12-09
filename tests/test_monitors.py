"""Tests for monitor statistics."""

import numpy as np

from drift_monitor.monitors import (
    LABEL_BASED,
    LABEL_FREE,
    bootstrap_ci,
    compute_day_monitors,
    laplacian_variance,
    prepare_reference,
)


def _reference(d=16, n=200, seed=0):
    rng = np.random.default_rng(seed)
    return prepare_reference({
        "scores": rng.uniform(0, 1, n).astype(np.float32),
        "intensity": rng.uniform(0.3, 0.6, n).astype(np.float32),
        "emb_mean": np.zeros(d, np.float32),
        "emb_cov": np.eye(d, dtype=np.float32),
    })


def test_laplacian_variance_detects_blur():
    rng = np.random.default_rng(0)
    sharp = rng.integers(0, 256, size=(4, 32, 32), dtype=np.uint8)
    blurry = np.full((4, 32, 32), 128, dtype=np.uint8)
    assert laplacian_variance(sharp).mean() > laplacian_variance(blurry).mean()


def test_compute_day_monitors_has_all_keys():
    rng = np.random.default_rng(1)
    ref = _reference()
    n, d = 200, 16
    out = compute_day_monitors(
        probs=rng.uniform(0, 1, n),
        embeddings=rng.normal(size=(n, d)),
        images=rng.integers(0, 256, size=(n, 32, 32)).astype(np.uint8),
        labels=rng.integers(0, 2, n),
        reference=ref,
        threshold=0.5,
    )
    for name in LABEL_FREE + LABEL_BASED:
        assert name in out
    assert 0.0 <= out["pos_rate"] <= 1.0
    assert out["mean_confidence"] >= 0.5


def test_auroc_nan_when_single_class():
    rng = np.random.default_rng(2)
    ref = _reference()
    n, d = 50, 16
    out = compute_day_monitors(
        probs=rng.uniform(0, 1, n),
        embeddings=rng.normal(size=(n, d)),
        images=rng.integers(0, 256, size=(n, 32, 32)).astype(np.uint8),
        labels=np.ones(n, dtype=int),  # single class
        reference=ref,
        threshold=0.5,
    )
    assert np.isnan(out["auroc"])


def test_bootstrap_ci_brackets_point():
    labels = np.array([0] * 100 + [1] * 100)
    probs = np.concatenate([np.linspace(0, 0.5, 100), np.linspace(0.5, 1, 100)])
    point, lo, hi = bootstrap_ci(labels, probs, threshold=0.5, metric="auroc", n=200)
    assert lo <= point <= hi
    assert point > 0.9
