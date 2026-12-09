"""Tests for threshold selection, metrics, and reference-stat extraction."""

import numpy as np

from drift_monitor.model import binary_metrics, compute_reference_stats, select_threshold


def test_select_threshold_meets_sensitivity_floor():
    rng = np.random.default_rng(0)
    labels = np.array([0] * 100 + [1] * 100)
    # Well-separated scores so a sensible threshold exists.
    probs = np.concatenate([rng.uniform(0.0, 0.5, 100), rng.uniform(0.5, 1.0, 100)])
    thr = select_threshold(labels, probs, target_sensitivity=0.90)
    sens = (probs[labels == 1] >= thr).mean()
    assert sens >= 0.90


def test_binary_metrics_perfect_separation():
    labels = np.array([0, 0, 1, 1])
    probs = np.array([0.1, 0.2, 0.8, 0.9])
    m = binary_metrics(labels, probs, threshold=0.5)
    assert m["auroc"] == 1.0
    assert m["sensitivity"] == 1.0
    assert m["specificity"] == 1.0


def test_compute_reference_stats_keys_and_shapes():
    rng = np.random.default_rng(0)
    n, d = 50, 16
    ref = compute_reference_stats(
        probs=rng.uniform(0, 1, n),
        embeddings=rng.normal(size=(n, d)),
        images=rng.integers(0, 256, size=(n, 8, 8)).astype(np.uint8),
    )
    assert ref["scores"].shape == (n,)
    assert ref["emb_mean"].shape == (d,)
    assert ref["emb_cov"].shape == (d, d)
    assert np.all(ref["confidence"] >= 0.5)
