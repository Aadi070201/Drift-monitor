"""Tests for drift schedules, scenario transforms, and the daily stream."""

import numpy as np
import pytest

from drift_monitor.data import Split
from drift_monitor.drift import (
    SCENARIOS,
    apply_scenario,
    day_prevalence,
    iter_stream,
    strength_schedule,
)

CFG = {
    "stream": {
        "n_days": 60,
        "images_per_day": 200,
        "drift_start_day": 20,
        "gradual_ramp_days": 10,
    }
}


def _fake_test(n=400, h=32, w=32, seed=0):
    rng = np.random.default_rng(seed)
    images = rng.integers(0, 256, size=(n, h, w), dtype=np.uint8)
    labels = np.array([0, 1] * (n // 2))
    return Split(images=images, labels=labels)


def test_schedule_zero_before_drift():
    sched = strength_schedule(CFG, "high", "abrupt")
    assert np.all(sched[:20] == 0.0)
    assert np.all(sched[20:] == 1.0)


def test_schedule_gradual_ramps():
    sched = strength_schedule(CFG, "high", "gradual")
    assert sched[19] == 0.0
    assert 0.0 < sched[20] < sched[25] <= 1.0
    assert np.all(sched[29:] == 1.0)  # full severity after a 10-day ramp


def test_schedule_severity_scaling():
    assert strength_schedule(CFG, "low", "abrupt")[30] == pytest.approx(0.34)
    assert strength_schedule(CFG, "medium", "abrupt")[30] == pytest.approx(0.67)
    assert strength_schedule(CFG, "high", "abrupt")[30] == pytest.approx(1.0)


@pytest.mark.parametrize("scenario", ["contrast_shift", "noise", "blur_resolution", "compression"])
def test_image_scenarios_preserve_shape_and_dtype(scenario):
    imgs = _fake_test().images[:10]
    rng = np.random.default_rng(1)
    out = apply_scenario(imgs, scenario, strength=1.0, rng=rng)
    assert out.shape == imgs.shape
    assert out.dtype == np.uint8
    # Strong drift should actually change the images.
    assert np.abs(out.astype(int) - imgs.astype(int)).mean() > 0


def test_none_and_prevalence_leave_images_unchanged():
    imgs = _fake_test().images[:10]
    rng = np.random.default_rng(1)
    for scenario in ("none", "prevalence_shift"):
        out = apply_scenario(imgs, scenario, strength=1.0, rng=rng)
        assert np.array_equal(out, imgs)


def test_noise_strength_is_monotonic():
    imgs = _fake_test().images[:20]
    diffs = []
    for s in (0.2, 0.5, 1.0):
        out = apply_scenario(imgs, "noise", s, np.random.default_rng(0))
        diffs.append(np.abs(out.astype(int) - imgs.astype(int)).mean())
    assert diffs[0] < diffs[1] < diffs[2]


def test_day_prevalence():
    assert day_prevalence("noise", 1.0, baseline=0.6) is None
    # prevalence_shift moves from baseline toward the target as strength rises
    assert day_prevalence("prevalence_shift", 0.0, 0.6) == pytest.approx(0.6)
    assert day_prevalence("prevalence_shift", 1.0, 0.6) == pytest.approx(0.20)


def test_prevalence_shift_changes_sampled_mix():
    test = _fake_test(n=400)
    days = list(iter_stream(test, CFG, "prevalence_shift", "high", "abrupt", seed=0))
    before = days[10].labels.mean()   # pre-drift, natural mix (~0.5)
    after = days[59].labels.mean()    # full drift, pushed toward 0.20
    assert after < before - 0.1


def test_stream_shape_and_determinism():
    test = _fake_test()
    days1 = list(iter_stream(test, CFG, "noise", "medium", "gradual", seed=7))
    days2 = list(iter_stream(test, CFG, "noise", "medium", "gradual", seed=7))
    assert len(days1) == 60
    assert days1[0].images.shape == (200, 32, 32)
    assert np.array_equal(days1[30].images, days2[30].images)  # reproducible


def test_scenarios_constant_matches():
    assert set(SCENARIOS) == {
        "contrast_shift", "noise", "blur_resolution",
        "compression", "prevalence_shift", "none",
    }
