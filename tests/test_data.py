"""Tests for tensor conversion and daily-stream sampling."""

import numpy as np

from drift_monitor.data import sample_day_indices, to_model_tensor


def test_to_model_tensor_shape_and_range():
    imgs = np.random.randint(0, 256, size=(5, 128, 128), dtype=np.uint8)
    x = to_model_tensor(imgs)
    assert x.shape == (5, 1, 128, 128)
    assert x.dtype.is_floating_point
    # 0..255 -> (0..1 - 0.5)/0.5 -> [-1, 1]
    assert float(x.min()) >= -1.001 and float(x.max()) <= 1.001


def test_to_model_tensor_single_image():
    assert to_model_tensor(np.zeros((128, 128), dtype=np.uint8)).shape == (1, 1, 128, 128)


def test_sample_day_indices_uniform():
    labels = np.array([0, 1] * 50)
    idx = sample_day_indices(labels, n=200, rng=np.random.default_rng(0))
    assert idx.shape == (200,)
    assert idx.min() >= 0 and idx.max() < len(labels)


def test_sample_day_indices_prevalence():
    labels = np.array([0] * 100 + [1] * 100)
    rng = np.random.default_rng(0)
    idx = sample_day_indices(labels, n=400, rng=rng, prevalence=0.25)
    pos_share = labels[idx].mean()
    assert abs(pos_share - 0.25) < 0.03
