"""Drift scenarios and the daily deployment-stream sampler.

Each scenario is a pure function of the images (or, for ``prevalence_shift``, of
the sampling). A deployment timeline runs for ``n_days`` with ``images_per_day``
images sampled from the test split; drift begins at ``drift_start_day`` and is
either ``abrupt`` (full severity at once) or ``gradual`` (linear ramp over
``gradual_ramp_days``). Severity scales the effect low / medium / high.
"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
from PIL import Image

from .data import Split, sample_day_indices

SCENARIOS = ["contrast_shift", "noise", "blur_resolution", "compression",
             "prevalence_shift", "none"]

# Fraction of a scenario's full effect at each severity level.
SEVERITY_FRACTION = {"low": 0.34, "medium": 0.67, "high": 1.0}

# prevalence_shift drives the positive-class share from the natural test mix
# toward this target at full strength (a markedly different patient mix).
PREVALENCE_TARGET = 0.20


# --------------------------------------------------------------------------- #
# Schedules
# --------------------------------------------------------------------------- #
def onset_fraction(day: int, cfg: dict[str, Any], onset: str) -> float:
    """Fraction in [0, 1] of the target severity active on ``day`` (0-indexed)."""
    start = cfg["stream"]["drift_start_day"]
    if day < start:
        return 0.0
    if onset == "abrupt":
        return 1.0
    if onset == "gradual":
        ramp = cfg["stream"]["gradual_ramp_days"]
        return float(min(1.0, (day - start + 1) / ramp))
    raise ValueError(f"unknown onset: {onset}")


def strength_schedule(cfg: dict[str, Any], severity: str, onset: str) -> np.ndarray:
    """Per-day drift strength in [0, 1] = severity fraction x onset fraction."""
    n_days = cfg["stream"]["n_days"]
    frac = SEVERITY_FRACTION[severity]
    return np.array([frac * onset_fraction(d, cfg, onset) for d in range(n_days)])


# --------------------------------------------------------------------------- #
# Image scenarios: each maps uint8 (N, H, W) + strength in [0, 1] -> uint8
# --------------------------------------------------------------------------- #
def _contrast_shift(images: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    """Gamma + contrast change (new scanner / protocol)."""
    x = images.astype(np.float32) / 255.0
    gamma = 1.0 + 1.5 * s
    x = np.power(x, gamma)
    contrast = 1.0 - 0.5 * s
    x = (x - 0.5) * contrast + 0.5
    return np.clip(x * 255.0, 0, 255).astype(np.uint8)


def _noise(images: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    """Additive Gaussian noise (low-dose acquisition)."""
    sigma = 0.25 * s * 255.0
    noisy = images.astype(np.float32) + rng.normal(0.0, sigma, size=images.shape)
    return np.clip(noisy, 0, 255).astype(np.uint8)


def _blur_resolution(images: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    """Downsample then upsample to lose spatial resolution (different detector)."""
    if s <= 0:
        return images.copy()
    h, w = images.shape[1:]
    factor = 1.0 + 3.0 * s
    small = (max(4, int(round(w / factor))), max(4, int(round(h / factor))))
    out = np.empty_like(images)
    for i, img in enumerate(images):
        pil = Image.fromarray(img, mode="L")
        down = pil.resize(small, Image.BILINEAR)
        out[i] = np.asarray(down.resize((w, h), Image.BILINEAR))
    return out


def _compression(images: np.ndarray, s: float, rng: np.random.Generator) -> np.ndarray:
    """JPEG compression artefacts."""
    if s <= 0:
        return images.copy()
    quality = int(round(95 - 90 * s))  # 95 (mild) -> 5 (severe)
    out = np.empty_like(images)
    for i, img in enumerate(images):
        buf = io.BytesIO()
        Image.fromarray(img, mode="L").save(buf, format="JPEG", quality=max(1, quality))
        buf.seek(0)
        out[i] = np.asarray(Image.open(buf))
    return out


_IMAGE_SCENARIOS = {
    "contrast_shift": _contrast_shift,
    "noise": _noise,
    "blur_resolution": _blur_resolution,
    "compression": _compression,
}


def apply_scenario(
    images: np.ndarray, scenario: str, strength: float, rng: np.random.Generator
) -> np.ndarray:
    """Apply an image-level scenario. ``prevalence_shift`` and ``none`` leave
    images unchanged (prevalence is handled at the sampling stage)."""
    if scenario in ("none", "prevalence_shift") or strength <= 0:
        return images.copy()
    return _IMAGE_SCENARIOS[scenario](images, strength, rng)


def day_prevalence(scenario: str, strength: float, baseline: float) -> float | None:
    """Positive-class share to sample at for a given day, or None for the
    natural test mix (all scenarios except ``prevalence_shift``)."""
    if scenario != "prevalence_shift":
        return None
    return float(baseline + strength * (PREVALENCE_TARGET - baseline))


# --------------------------------------------------------------------------- #
# Daily stream
# --------------------------------------------------------------------------- #
@dataclass
class Day:
    """One deployment day: drifted images, their true labels, and metadata."""

    index: int
    images: np.ndarray  # uint8 (images_per_day, H, W), post-drift
    labels: np.ndarray  # int (images_per_day,)
    strength: float
    sampled: np.ndarray  # int indices into the test split (for cached scores)


def iter_stream(
    test: Split, cfg: dict[str, Any], scenario: str, severity: str, onset: str, seed: int
) -> Iterator[Day]:
    """Yield the 60-day deployment stream for one experiment configuration.

    Sampling and noise are driven by a single seeded generator, so a given
    (scenario, severity, onset, seed) is fully reproducible.
    """
    rng = np.random.default_rng(seed)
    schedule = strength_schedule(cfg, severity, onset)
    baseline = float(test.labels.mean())
    per_day = cfg["stream"]["images_per_day"]

    for day, strength in enumerate(schedule):
        prevalence = day_prevalence(scenario, float(strength), baseline)
        idx = sample_day_indices(test.labels, per_day, rng, prevalence=prevalence)
        images = apply_scenario(test.images[idx], scenario, float(strength), rng)
        yield Day(index=day, images=images, labels=test.labels[idx],
                  strength=float(strength), sampled=idx)
