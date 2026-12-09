"""Data loading, official splits, and daily-stream sampling for PneumoniaMNIST.

All downloads (the MedMNIST ``.npz`` file and, elsewhere, pretrained weights) are
kept inside the project folder via the ``paths`` section of the config.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

# Dataset-level normalization. PneumoniaMNIST is single-channel; we map pixel
# intensities to roughly [-1, 1] which is adequate for a fine-tuned ResNet.
_PIXEL_MEAN = 0.5
_PIXEL_STD = 0.5


def load_config(path: str | Path = "configs/default.yaml") -> dict[str, Any]:
    """Load the YAML config (the single source of truth)."""
    return yaml.safe_load(Path(path).read_text())


def setup_paths(cfg: dict[str, Any]) -> dict[str, Path]:
    """Create the project-local directories and point caches inside the project.

    Returns the resolved paths and sets ``TORCH_HOME`` so torchvision stores
    pretrained weights under the project instead of the user home cache.
    """
    paths = {k: Path(v) for k, v in cfg["paths"].items()}
    for p in paths.values():
        p.mkdir(parents=True, exist_ok=True)
    os.environ["TORCH_HOME"] = str(paths["torch_home"].resolve())
    return paths


@dataclass
class Split:
    """Raw images and labels for one official split.

    ``images`` is ``uint8`` of shape ``(N, H, W)`` in ``[0, 255]`` (drift
    scenarios operate on these). ``labels`` is ``int`` of shape ``(N,)``.
    """

    images: np.ndarray
    labels: np.ndarray

    def __len__(self) -> int:
        return len(self.labels)


def _dataset_class(name: str):
    import medmnist
    from medmnist import INFO

    return getattr(medmnist, INFO[name]["python_class"])


def load_split(cfg: dict[str, Any], split: str) -> Split:
    """Load one official split ('train' | 'val' | 'test') as raw arrays."""
    paths = setup_paths(cfg)
    data_cfg = cfg["data"]
    cls = _dataset_class(data_cfg["dataset"])
    ds = cls(
        split=split,
        download=data_cfg.get("download", True),
        size=data_cfg["size"],
        root=str(paths["data_dir"].resolve()),
    )
    images = np.asarray(ds.imgs)  # (N, H, W) uint8 for grayscale datasets
    labels = np.asarray(ds.labels).reshape(-1).astype(np.int64)
    return Split(images=images, labels=labels)


def to_model_tensor(images: np.ndarray) -> torch.Tensor:
    """Convert raw ``uint8`` images ``(N, H, W)`` to a normalized ``(N, 1, H, W)``
    float tensor ready for the model."""
    if images.ndim == 2:  # single image
        images = images[None, ...]
    x = torch.from_numpy(images.astype(np.float32) / 255.0)
    x = (x - _PIXEL_MEAN) / _PIXEL_STD
    return x.unsqueeze(1)  # add channel dim -> (N, 1, H, W)


def sample_day_indices(
    labels: np.ndarray,
    n: int,
    rng: np.random.Generator,
    prevalence: float | None = None,
) -> np.ndarray:
    """Sample ``n`` indices for one deployment "day" from a pool.

    If ``prevalence`` is None, sample uniformly with replacement (the natural
    test-set class mix). Otherwise sample so the positive-class share is
    approximately ``prevalence`` (used by the prevalence-shift scenario).
    """
    if prevalence is None:
        return rng.integers(0, len(labels), size=n)

    pos_idx = np.flatnonzero(labels == 1)
    neg_idx = np.flatnonzero(labels == 0)
    n_pos = int(round(n * prevalence))
    n_neg = n - n_pos
    pos = rng.choice(pos_idx, size=n_pos, replace=True) if n_pos else np.empty(0, int)
    neg = rng.choice(neg_idx, size=n_neg, replace=True) if n_neg else np.empty(0, int)
    out = np.concatenate([pos, neg])
    rng.shuffle(out)
    return out
