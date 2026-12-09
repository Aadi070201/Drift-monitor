"""ResNet-18 classifier for PneumoniaMNIST plus training, threshold selection,
and reference-statistic extraction.

The model takes a single-channel image and emits one logit. Running
``python -m drift_monitor.model --config configs/default.yaml`` trains on the
train split, selects a decision threshold on val, reports clean-test metrics,
and saves the checkpoint and reference statistics under ``models/``.
"""

from __future__ import annotations

import argparse
import json
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, roc_curve
from torch.utils.data import DataLoader, TensorDataset

from .data import Split, load_config, load_split, setup_paths, to_model_tensor

DEVICE = torch.device("cpu")


class DriftModel(nn.Module):
    """ResNet-18 adapted to 1-channel input with a single-logit head.

    ``forward`` returns logits; ``features`` returns the 512-d penultimate
    embedding (post global-average-pool, pre-classifier)."""

    def __init__(self, pretrained: bool = True) -> None:
        super().__init__()
        from torchvision.models import ResNet18_Weights, resnet18

        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        net = resnet18(weights=weights)

        # Adapt the first conv to a single channel by averaging the pretrained
        # RGB filters, so ImageNet features transfer to grayscale X-rays.
        old = net.conv1
        new_conv = nn.Conv2d(1, old.out_channels, kernel_size=old.kernel_size,
                             stride=old.stride, padding=old.padding, bias=False)
        with torch.no_grad():
            if weights is not None:
                new_conv.weight.copy_(old.weight.mean(dim=1, keepdim=True))
        net.conv1 = new_conv

        self.embed_dim = net.fc.in_features
        net.fc = nn.Identity()  # expose embeddings; classify separately
        self.backbone = net
        self.classifier = nn.Linear(self.embed_dim, 1)

    def features(self, x: torch.Tensor) -> torch.Tensor:
        return self.backbone(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x)).squeeze(1)


def build_model(cfg: dict[str, Any]) -> DriftModel:
    torch.manual_seed(cfg["model"].get("seed", 0))
    return DriftModel(pretrained=cfg["model"].get("pretrained", True)).to(DEVICE)


def load_model(cfg: dict[str, Any]) -> tuple[DriftModel, float, dict[str, np.ndarray]]:
    """Load the trained checkpoint, decision threshold, and reference stats."""
    paths = setup_paths(cfg)
    model = DriftModel(pretrained=False)
    model.load_state_dict(torch.load(paths["models_dir"] / "model.pt", map_location=DEVICE))
    model.to(DEVICE).eval()
    meta = json.loads((paths["models_dir"] / "model_meta.json").read_text())
    reference = dict(np.load(paths["models_dir"] / "reference_stats.npz"))
    return model, float(meta["threshold"]), reference


@torch.no_grad()
def predict(
    model: DriftModel, images: np.ndarray, batch_size: int = 256
) -> tuple[np.ndarray, np.ndarray]:
    """Return (probabilities, embeddings) for raw ``uint8`` images.

    probabilities: ``(N,)`` in [0, 1]; embeddings: ``(N, embed_dim)``.
    """
    model.eval()
    x = to_model_tensor(images)
    probs, embs = [], []
    for i in range(0, len(x), batch_size):
        batch = x[i : i + batch_size].to(DEVICE)
        feat = model.features(batch)
        logit = model.classifier(feat).squeeze(1)
        probs.append(torch.sigmoid(logit).cpu().numpy())
        embs.append(feat.cpu().numpy())
    return np.concatenate(probs), np.concatenate(embs)


def binary_metrics(labels: np.ndarray, probs: np.ndarray, threshold: float) -> dict[str, float]:
    """AUROC plus sensitivity/specificity at a fixed decision threshold."""
    pred = (probs >= threshold).astype(int)
    tp = int(((pred == 1) & (labels == 1)).sum())
    fn = int(((pred == 0) & (labels == 1)).sum())
    tn = int(((pred == 0) & (labels == 0)).sum())
    fp = int(((pred == 1) & (labels == 0)).sum())
    sensitivity = tp / (tp + fn) if (tp + fn) else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) else float("nan")
    auroc = roc_auc_score(labels, probs) if len(np.unique(labels)) > 1 else float("nan")
    return {"auroc": float(auroc), "sensitivity": sensitivity, "specificity": specificity}


def select_threshold(labels: np.ndarray, probs: np.ndarray, target_sensitivity: float) -> float:
    """Highest threshold whose sensitivity on val is >= target (max specificity
    subject to the sensitivity floor)."""
    fpr, tpr, thr = roc_curve(labels, probs)
    ok = tpr >= target_sensitivity
    if not ok.any():
        return float(thr[np.argmax(tpr)])
    # roc_curve thresholds are descending; the largest threshold meeting the
    # floor has the lowest false-positive rate.
    return float(thr[ok].max())


def train_model(cfg: dict[str, Any], train: Split, val: Split) -> DriftModel:
    """Fine-tune the model on the train split."""
    model = build_model(cfg)
    tcfg = cfg["train"]
    x = to_model_tensor(train.images)
    y = torch.from_numpy(train.labels.astype(np.float32))
    loader = DataLoader(
        TensorDataset(x, y),
        batch_size=tcfg["batch_size"],
        shuffle=True,
        num_workers=tcfg.get("num_workers", 0),
    )
    opt = torch.optim.Adam(model.parameters(), lr=tcfg["lr"], weight_decay=tcfg["weight_decay"])

    # Class imbalance: weight the positive class by its inverse frequency.
    pos_frac = float(train.labels.mean())
    pos_weight = torch.tensor([(1 - pos_frac) / max(pos_frac, 1e-6)])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    for epoch in range(tcfg["epochs"]):
        model.train()
        running = 0.0
        for xb, yb in loader:
            opt.zero_grad()
            loss = loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE))
            loss.backward()
            opt.step()
            running += loss.item() * len(xb)
        vp, _ = predict(model, val.images)
        v_auroc = roc_auc_score(val.labels, vp) if len(np.unique(val.labels)) > 1 else float("nan")
        print(f"epoch {epoch + 1:2d}/{tcfg['epochs']}  "
              f"train_loss={running / len(x):.4f}  val_auroc={v_auroc:.4f}")
    return model


def compute_reference_stats(
    probs: np.ndarray, embeddings: np.ndarray, images: np.ndarray
) -> dict[str, np.ndarray]:
    """Reference distributions from the val set that monitors compare against:
    scores, confidence, predictive entropy, per-image intensity, and the
    penultimate embedding mean/covariance (for embedding-drift monitors)."""
    p = np.clip(probs, 1e-6, 1 - 1e-6)
    confidence = np.maximum(p, 1 - p)
    entropy = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    intensity = images.reshape(len(images), -1).mean(axis=1) / 255.0
    mu = embeddings.mean(axis=0)
    cov = np.cov(embeddings, rowvar=False) + 1e-3 * np.eye(embeddings.shape[1])
    return {
        "scores": p.astype(np.float32),
        "confidence": confidence.astype(np.float32),
        "entropy": entropy.astype(np.float32),
        "intensity": intensity.astype(np.float32),
        "emb_mean": mu.astype(np.float32),
        "emb_cov": cov.astype(np.float32),
        "emb_sample": embeddings[:256].astype(np.float32),  # for MMD
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train the classifier and save reference stats.")
    ap.add_argument("--config", default="configs/default.yaml")
    args = ap.parse_args()

    cfg = load_config(args.config)
    paths = setup_paths(cfg)
    train = load_split(cfg, "train")
    val = load_split(cfg, "val")
    test = load_split(cfg, "test")
    print(f"splits: train={len(train)} val={len(val)} test={len(test)} "
          f"(train pos_frac={train.labels.mean():.3f})")

    model = train_model(cfg, train, val)

    val_probs, val_embs = predict(model, val.images)
    threshold = select_threshold(val.labels, val_probs, cfg["train"]["target_sensitivity"])

    test_probs, _ = predict(model, test.images)
    metrics = binary_metrics(test.labels, test_probs, threshold)
    print(f"\nthreshold={threshold:.4f}")
    print(f"CLEAN TEST  auroc={metrics['auroc']:.4f}  "
          f"sensitivity={metrics['sensitivity']:.4f}  specificity={metrics['specificity']:.4f}")

    ref = compute_reference_stats(val_probs, val_embs, val.images)
    models_dir = paths["models_dir"]
    torch.save(model.state_dict(), models_dir / "model.pt")
    np.savez(models_dir / "reference_stats.npz", **ref)
    (models_dir / "model_meta.json").write_text(json.dumps(
        {"threshold": threshold, "size": cfg["data"]["size"],
         "clean_test": metrics}, indent=2))
    print(f"saved model, reference stats, and meta to {models_dir}/")


if __name__ == "__main__":
    main()
