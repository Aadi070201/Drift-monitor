"""Alarm logic: one two-sided CUSUM, applied identically to every monitor.

A monitor's daily statistics are standardized using the no-drift mean/std, then
run through a two-sided CUSUM. The threshold ``h`` is calibrated on the no-drift
runs so the false-alarm rate is about one per 60 days, which makes detection
delays across very different monitors directly comparable.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CusumCalibration:
    """Per-monitor calibrated CUSUM parameters."""

    mu: float       # no-drift mean of the daily statistic
    sigma: float    # no-drift std
    k: float        # slack, in std units
    h: float        # alarm threshold


def _standardize(stats: np.ndarray, cal: CusumCalibration) -> np.ndarray:
    return (np.asarray(stats, dtype=float) - cal.mu) / cal.sigma


def cusum_alarms(stats: np.ndarray, cal: CusumCalibration) -> list[int]:
    """Day indices where a two-sided CUSUM fires. The accumulators reset after
    each alarm, so a run can raise more than one over its length."""
    z = _standardize(stats, cal)
    s_hi = s_lo = 0.0
    alarms: list[int] = []
    for t, zt in enumerate(z):
        if np.isnan(zt):
            continue
        s_hi = max(0.0, s_hi + zt - cal.k)
        s_lo = max(0.0, s_lo - zt - cal.k)
        if s_hi > cal.h or s_lo > cal.h:
            alarms.append(t)
            s_hi = s_lo = 0.0
    return alarms


def first_alarm(stats: np.ndarray, cal: CusumCalibration) -> int | None:
    """Index of the first alarm day, or None if the monitor never fires."""
    alarms = cusum_alarms(stats, cal)
    return alarms[0] if alarms else None


def false_alarms_per_60d(nodrift: np.ndarray, cal: CusumCalibration, n_days: int) -> float:
    """Mean number of alarms per 60 days across no-drift runs. ``nodrift`` is
    shape ``(n_runs, n_days)``."""
    total = sum(len(cusum_alarms(run, cal)) for run in nodrift)
    run_days = nodrift.shape[0] * n_days
    return total / run_days * 60.0


def calibrate(
    nodrift: np.ndarray,
    k: float = 0.5,
    target_per_60d: float = 1.0,
    n_days: int = 60,
) -> CusumCalibration:
    """Calibrate a monitor's CUSUM on its no-drift daily statistics.

    ``nodrift`` is shape ``(n_runs, n_days)``. Estimates the no-drift mean/std,
    then searches ``h`` for the smallest threshold whose false-alarm rate is at
    or below ``target_per_60d``.
    """
    flat = nodrift[~np.isnan(nodrift)]
    mu = float(flat.mean())
    sigma = float(flat.std()) or 1.0

    best = CusumCalibration(mu=mu, sigma=sigma, k=k, h=float(np.nanmax(np.abs(
        _standardize(nodrift, CusumCalibration(mu, sigma, k, 0.0)))) + 1.0))
    for h in np.arange(0.5, 15.0, 0.25):
        cal = CusumCalibration(mu=mu, sigma=sigma, k=k, h=float(h))
        if false_alarms_per_60d(nodrift, cal, n_days) <= target_per_60d:
            best = cal
            break
    return best
