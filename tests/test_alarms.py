"""Tests for the CUSUM alarm logic and calibration."""

import numpy as np

from drift_monitor.alarms import (
    CusumCalibration,
    calibrate,
    cusum_alarms,
    false_alarms_per_60d,
    first_alarm,
)


def _nodrift(n_runs=40, n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(0.0, 1.0, size=(n_runs, n_days))


def test_calibration_hits_false_alarm_budget():
    nodrift = _nodrift()
    cal = calibrate(nodrift, k=0.5, target_per_60d=1.0, n_days=60)
    assert false_alarms_per_60d(nodrift, cal, n_days=60) <= 1.0


def test_cusum_detects_step_change():
    nodrift = _nodrift()
    cal = calibrate(nodrift, k=0.5, target_per_60d=1.0, n_days=60)
    rng = np.random.default_rng(99)
    run = rng.normal(0.0, 1.0, 60)
    run[20:] += 3.0  # strong mean shift from day 20
    day = first_alarm(run, cal)
    assert day is not None and 20 <= day <= 30


def test_no_alarm_on_flat_at_mean():
    cal = CusumCalibration(mu=0.0, sigma=1.0, k=0.5, h=5.0)
    assert first_alarm(np.zeros(60), cal) is None


def test_nans_are_skipped():
    cal = CusumCalibration(mu=0.0, sigma=1.0, k=0.5, h=3.0)
    stats = np.full(60, np.nan)
    stats[40:] = 5.0
    alarms = cusum_alarms(stats, cal)
    assert all(a >= 40 for a in alarms)
