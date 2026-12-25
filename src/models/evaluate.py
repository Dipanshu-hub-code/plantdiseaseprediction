"""Evaluate trained MobileNetV2 checkpoint on the held-out test split."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.models.model import build_mobilenet_v2
from src.utils.config import get_eval_transforms, load_config, resolve_path


def evaluate_model(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Run evaluation on dataset/test and save confusion matrix, report, and metrics JSON."""
    cfg = config or load_config()
    test_dir = resolve_path(cfg["data"]["test_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    with open(resolve_path(cfg["paths"]["class_names"]), "r", encoding="utf-8") as f:
        class_names: List[str] = json.load(f)

    ckpt = torch.load(resolve_path(cfg["paths"]["best_model"]), map_location="cpu", weights_only=True)
    img_size = int(ckpt.get("img_size", cfg["data"]["img_size"]))

    test_ds = ImageFolder(test_dir, transform=get_eval_transforms(img_size))
    test_loader = DataLoader(test_ds, batch_size=int(cfg["data"]["batch_size"]), shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = build_mobilenet_v2(num_classes=len(class_names), pretrained=False, freeze_backbone=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(device)
    model.eval()

    y_true: List[int] = []
    y_pred: List[int] = []
    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images.to(device))
            preds = outputs.argmax(dim=1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(labels.tolist())

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    report_str = classification_report(y_true, y_pred, target_names=class_names, zero_division=0)
    with open(reports_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_str)

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(max(7, len(class_names) * 0.7), max(6, len(class_names) * 0.6)))
    im = ax.imshow(cm, cmap="Greens")
    ax.set_xticks(range(len(class_names)), labels=[c.replace("___", "\n") for c in class_names], rotation=45, ha="right", fontsize=8)
    ax.set_yticks(range(len(class_names)), labels=[c.replace("___", " ") for c in class_names], fontsize=8)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Test Confusion Matrix (Accuracy = {acc:.2%})")
    for i in range(len(class_names)):
        for j in range(len(class_names)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=8)
    fig.colorbar(im, ax=ax)
    plt.tight_layout()
    fig.savefig(reports_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    metrics = {
        "architecture": "MobileNetV2 (ImageNet Transfer Learning)",
        "num_classes": len(class_names),
        "test_samples": len(y_true),
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_weighted": round(f1, 4),
        "confusion_matrix": cm.tolist(),
        "class_names": class_names,
    }
    with open(resolve_path(cfg["paths"]["model_metrics"]), "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    print(f"Test Evaluation | Acc={acc:.4f} | Prec={prec:.4f} | Rec={rec:.4f} | F1={f1:.4f}")
    return metrics


if __name__ == "__main__":
    evaluate_model()
