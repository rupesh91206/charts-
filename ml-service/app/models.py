from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset
from torchvision import models

from .preprocessing import detect_chart_region, load_image_bgr, normalize_chart_image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def preprocess_for_tensor(image_path: str, size: int = 224) -> np.ndarray:
    """Returns CHW float32 normalized tensor array (3, size, size)."""
    raw = load_image_bgr(image_path)
    chart, _ = detect_chart_region(raw)
    rgb = normalize_chart_image(chart, size=size)
    norm = (rgb - IMAGENET_MEAN) / IMAGENET_STD
    return np.transpose(norm, (2, 0, 1)).astype(np.float32)


def augment_chart_tensor(chw: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Chart-safe augmentations: slight brightness/contrast & horizontal shift (no vertical flip)."""
    out = chw.copy()
    # Brightness/contrast jitter
    alpha = float(rng.uniform(0.9, 1.1))
    beta = float(rng.uniform(-0.08, 0.08))
    out = out * alpha + beta

    # Small horizontal shift (-8 to +8 px)
    shift_x = int(rng.integers(-8, 9))
    if shift_x != 0:
        out = np.roll(out, shift=shift_x, axis=2)
    return out.astype(np.float32)


class CustomChartCNN(nn.Module):
    def __init__(self, emb_dim: int = 128):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.proj = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, emb_dim),
            nn.ReLU(inplace=True),
        )
        self.classifier = nn.Linear(emb_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        h = self.features(x)
        emb = self.proj(h)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        logits = self.classifier(emb).squeeze(-1)
        return logits, emb


class TransferBackboneNet(nn.Module):
    def __init__(self, arch: str = "RESNET18", emb_dim: int = 128):
        super().__init__()
        self.arch = arch
        if arch == "EFFICIENTNET_B0":
            try:
                backbone = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)
            except Exception:
                backbone = models.efficientnet_b0(weights=None)
            in_feats = backbone.classifier[1].in_features
            backbone.classifier = nn.Identity()
        else:
            try:
                backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
            except Exception:
                backbone = models.resnet18(weights=None)
            in_feats = backbone.fc.in_features
            backbone.fc = nn.Identity()

        self.backbone = backbone
        # Freeze early layers for sample-efficient transfer learning
        params = list(self.backbone.parameters())
        freeze_until = int(len(params) * 0.6)
        for p in params[:freeze_until]:
            p.requires_grad = False

        self.proj = nn.Sequential(
            nn.Linear(in_feats, emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
        )
        self.classifier = nn.Linear(emb_dim, 1)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        emb = self.proj(feats)
        return F.normalize(emb, p=2, dim=1)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        emb = self.encode(x)
        logits = self.classifier(emb).squeeze(-1)
        return logits, emb


class SiamesePatternNet(nn.Module):
    def __init__(self, emb_dim: int = 128):
        super().__init__()
        self.encoder = CustomChartCNN(emb_dim=emb_dim)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder.encode(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.encoder(x)


def build_model(architecture: str, emb_dim: int = 128) -> nn.Module:
    arch = architecture.upper()
    if arch in ("RESNET18", "EFFICIENTNET_B0"):
        return TransferBackboneNet(arch=arch, emb_dim=emb_dim)
    if arch == "SIAMESE":
        return SiamesePatternNet(emb_dim=emb_dim)
    return CustomChartCNN(emb_dim=emb_dim)


def train_pattern_model(
    pattern_id: str,
    version_tag: str,
    architecture: str,
    positive_paths: List[str],
    negative_paths: List[str],
    artifacts_dir: str,
    epochs: int = 15,
    learning_rate: float = 5e-4,
    device_str: str = "cpu",
    val_positive_paths: List[str] | None = None,
    val_negative_paths: List[str] | None = None,
) -> Dict[str, Any]:
    if len(positive_paths) < 2:
        raise ValueError("At least 2 positive reference images are required for training.")
    if len(negative_paths) < 1:
        raise ValueError("At least 1 negative reference image is required for validation and calibration.")

    device = torch.device(device_str)
    rng = np.random.default_rng(42)

    pos_tensors = [preprocess_for_tensor(p) for p in positive_paths]
    neg_tensors = [preprocess_for_tensor(p) for p in negative_paths]

    if val_positive_paths is not None and val_negative_paths is not None:
        pos_train = pos_tensors
        neg_train = neg_tensors
        pos_val = [preprocess_for_tensor(p) for p in val_positive_paths]
        neg_val = [preprocess_for_tensor(p) for p in val_negative_paths]
    else:
        # Fallback split when caller does not supply explicit symbol/date holdout
        def split_class(arr: List[np.ndarray]) -> Tuple[List[np.ndarray], List[np.ndarray]]:
            idx = np.arange(len(arr))
            rng.shuffle(idx)
            n_val = max(1, int(round(len(arr) * 0.2))) if len(arr) >= 2 else 0
            val_idx = set(idx[:n_val].tolist())
            train = [arr[i] for i in range(len(arr)) if i not in val_idx]
            val = [arr[i] for i in range(len(arr)) if i in val_idx]
            if not train:
                train = val[:]
            return train, val

        pos_train, pos_val = split_class(pos_tensors)
        neg_train, neg_val = split_class(neg_tensors)

    # Augment training set so small datasets (e.g. 10-20 images) train stably
    aug_x, aug_y = [], []
    aug_factor = max(2, min(8, 32 // max(1, len(pos_train) + len(neg_train))))
    for t in pos_train:
        aug_x.append(t)
        aug_y.append(1.0)
        for _ in range(aug_factor):
            aug_x.append(augment_chart_tensor(t, rng))
            aug_y.append(1.0)
    for t in neg_train:
        aug_x.append(t)
        aug_y.append(0.0)
        for _ in range(aug_factor):
            aug_x.append(augment_chart_tensor(t, rng))
            aug_y.append(0.0)

    x_train_t = torch.tensor(np.stack(aug_x), dtype=torch.float32)
    y_train_t = torch.tensor(aug_y, dtype=torch.float32)

    val_x = pos_val + neg_val
    val_y = [1] * len(pos_val) + [0] * len(neg_val)
    x_val_t = torch.tensor(np.stack(val_x), dtype=torch.float32).to(device)

    model = build_model(architecture).to(device)
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=learning_rate, weight_decay=1e-4)

    # Handle class imbalance
    pos_weight = torch.tensor([max(1.0, len(neg_train) / max(1, len(pos_train)))], dtype=torch.float32, device=device)
    bce_loss = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    loader = DataLoader(TensorDataset(x_train_t, y_train_t), batch_size=min(16, len(x_train_t)), shuffle=True)

    history = []
    model.train()
    for epoch in range(epochs):
        epoch_loss = 0.0
        for bx, by in loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits, emb = model(bx)
            loss = bce_loss(logits, by)

            # For Siamese / metric learning, add pairwise cosine alignment loss
            if architecture.upper() == "SIAMESE" and len(bx) > 1:
                sim_matrix = torch.matmul(emb, emb.T)
                same_label = (by.unsqueeze(1) == by.unsqueeze(0)).float()
                target_sim = same_label * 2.0 - 1.0  # +1 for same, -1 for opposite
                loss = loss + 0.35 * F.mse_loss(sim_matrix, target_sim)

            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item()) * len(bx)
        history.append({"epoch": epoch + 1, "loss": round(epoch_loss / len(x_train_t), 4)})

    # Evaluation & calibration on validation set
    model.eval()
    with torch.no_grad():
        all_pos_t = torch.tensor(np.stack(pos_tensors), dtype=torch.float32).to(device)
        _, pos_embs = model(all_pos_t)
        centroid = F.normalize(pos_embs.mean(dim=0, keepdim=True), p=2, dim=1)

        val_logits, val_embs = model(x_val_t)
        val_probs = torch.sigmoid(val_logits).cpu().numpy()
        val_cos = torch.matmul(val_embs, centroid.T).squeeze(-1).cpu().numpy()

    # Combine cosine similarity + classifier probability for calibrated score
    raw_val_scores = 0.6 * ((val_cos + 1.0) / 2.0) + 0.4 * val_probs
    preds = (raw_val_scores >= 0.5).astype(int)

    acc = float(accuracy_score(val_y, preds))
    f1 = float(f1_score(val_y, preds, zero_division=0))
    try:
        auc = float(roc_auc_score(val_y, raw_val_scores)) if len(set(val_y)) > 1 else 0.5
    except Exception:
        auc = 0.5

    neg_scores = [float(s) for s, y in zip(raw_val_scores, val_y) if y == 0]
    pos_scores = [float(s) for s, y in zip(raw_val_scores, val_y) if y == 1]
    fp_rate = float(np.mean([s >= 0.70 for s in neg_scores])) if neg_scores else 0.0

    # Precision@10 (or Precision@min(10, len(val_y))) on held-out set
    top_k = min(10, len(raw_val_scores))
    top_idx = np.argsort(raw_val_scores)[::-1][:top_k]
    precision_at_10 = float(np.mean([val_y[i] for i in top_idx])) if top_k > 0 else 0.0

    calibration = {
        "pos_mean": round(float(np.mean(pos_scores)) if pos_scores else 0.8, 4),
        "neg_mean": round(float(np.mean(neg_scores)) if neg_scores else 0.35, 4),
        "scale_min": round(float(min(neg_scores) if neg_scores else 0.25), 4),
        "scale_max": round(float(max(pos_scores) if pos_scores else 0.95), 4),
    }

    Path(artifacts_dir).mkdir(parents=True, exist_ok=True)
    artifact_path = os.path.join(artifacts_dir, f"{pattern_id}_{version_tag}_{architecture.lower()}.pt")
    torch.save(
        {
            "architecture": architecture.upper(),
            "state_dict": model.state_dict(),
            "centroid": centroid.cpu(),
            "calibration": calibration,
        },
        artifact_path,
    )

    return {
        "artifact_path": artifact_path,
        "centroid_embedding": centroid.squeeze(0).cpu().tolist(),
        "calibration_params": calibration,
        "validation_accuracy": round(acc, 4),
        "validation_f1": round(f1, 4),
        "validation_auc": round(auc, 4),
        "precision_at_10": round(precision_at_10, 4),
        "false_positive_rate": round(fp_rate, 4),
        "training_history": history,
    }


def load_trained_model(artifact_path: str, device_str: str = "cpu") -> Tuple[nn.Module, torch.Tensor, Dict[str, Any]]:
    checkpoint = torch.load(artifact_path, map_location=device_str, weights_only=True)
    model = build_model(checkpoint["architecture"])
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    centroid = checkpoint["centroid"].to(device_str)
    calibration = checkpoint["calibration"]
    return model, centroid, calibration
