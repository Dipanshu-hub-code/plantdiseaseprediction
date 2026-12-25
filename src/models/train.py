"""Two-stage MobileNetV2 transfer learning training script for PlantGuard AI."""

from __future__ import annotations

import copy
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision.datasets import ImageFolder

from src.data.prepare_dataset import prepare_splits
from src.models.model import build_mobilenet_v2, unfreeze_top_layers
from src.utils.config import get_eval_transforms, get_train_transforms, load_config, resolve_path


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)
            if is_train:
                optimizer.zero_grad()

            outputs = model(images)
            loss = criterion(outputs, labels)
            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += float(loss.item()) * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += int((preds == labels).sum().item())
            total += images.size(0)

    avg_loss = total_loss / max(1, total)
    acc = correct / max(1, total)
    return avg_loss, acc


def _save_training_curves(history: Dict[str, List[float]], reports_dir: Path) -> None:
    reports_dir.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))

    ax1.plot(epochs, history["train_acc"], label="Train Accuracy", color="#15803d", marker="o")
    ax1.plot(epochs, history["val_acc"], label="Val Accuracy", color="#0284c7", marker="s")
    ax1.set_title("Training vs Validation Accuracy")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Accuracy")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(epochs, history["train_loss"], label="Train Loss", color="#15803d", marker="o")
    ax2.plot(epochs, history["val_loss"], label="Val Loss", color="#dc2626", marker="s")
    ax2.set_title("Training vs Validation Loss")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Loss")
    ax2.legend()
    ax2.grid(alpha=0.3)

    plt.tight_layout()
    fig.savefig(reports_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def train_model(config: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Run two-stage transfer learning and save best_model.pth + class_names.json."""
    cfg = config or load_config()
    _set_seed(cfg["project"]["random_seed"])

    train_dir = resolve_path(cfg["data"]["train_dir"])
    val_dir = resolve_path(cfg["data"]["val_dir"])
    if not train_dir.exists() or not any(train_dir.iterdir()):
        prepare_splits(cfg)

    img_size = int(cfg["data"]["img_size"])
    batch_size = int(cfg["data"]["batch_size"])
    num_workers = int(cfg["data"]["num_workers"])

    train_ds = ImageFolder(train_dir, transform=get_train_transforms(img_size))
    val_ds = ImageFolder(val_dir, transform=get_eval_transforms(img_size))

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    class_names = train_ds.classes
    num_classes = len(class_names)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training MobileNetV2 on {device} | Classes: {num_classes} | Train: {len(train_ds)} | Val: {len(val_ds)}")

    model = build_mobilenet_v2(num_classes=num_classes, pretrained=True, freeze_backbone=True).to(device)
    criterion = nn.CrossEntropyLoss()

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    best_weights = copy.deepcopy(model.state_dict())

    # Stage 1: Train classification head
    head_epochs = int(cfg["training"]["head_epochs"])
    optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=float(cfg["training"]["head_lr"]))
    for epoch in range(1, head_epochs + 1):
        tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
        va_loss, va_acc = _run_epoch(model, val_loader, criterion, device, None)
        history["train_loss"].append(tr_loss)
        history["val_loss"].append(va_loss)
        history["train_acc"].append(tr_acc)
        history["val_acc"].append(va_acc)
        print(f"[Head {epoch}/{head_epochs}] train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            best_weights = copy.deepcopy(model.state_dict())

    # Stage 2: Fine-tune top backbone layers
    ft_epochs = int(cfg["training"]["finetune_epochs"])
    if ft_epochs > 0:
        unfreeze_top_layers(model, num_blocks=4)
        optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=float(cfg["training"]["finetune_lr"]))
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)
        patience = int(cfg["training"]["early_stopping_patience"])
        no_improve = 0

        for epoch in range(1, ft_epochs + 1):
            tr_loss, tr_acc = _run_epoch(model, train_loader, criterion, device, optimizer)
            va_loss, va_acc = _run_epoch(model, val_loader, criterion, device, None)
            scheduler.step(va_acc)
            history["train_loss"].append(tr_loss)
            history["val_loss"].append(va_loss)
            history["train_acc"].append(tr_acc)
            history["val_acc"].append(va_acc)
            print(f"[FineTune {epoch}/{ft_epochs}] train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | val_loss={va_loss:.4f} val_acc={va_acc:.4f}")
            if va_acc > best_val_acc:
                best_val_acc = va_acc
                best_weights = copy.deepcopy(model.state_dict())
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    print("Early stopping triggered.")
                    break

    model.load_state_dict(best_weights)

    artifacts_dir = resolve_path(cfg["paths"]["artifacts_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)

    torch.save(
        {"model_state_dict": model.state_dict(), "num_classes": num_classes, "img_size": img_size},
        resolve_path(cfg["paths"]["best_model"]),
    )
    with open(resolve_path(cfg["paths"]["class_names"]), "w", encoding="utf-8") as f:
        json.dump(class_names, f, indent=2)
    with open(reports_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    _save_training_curves(history, reports_dir)
    print(f"Best model saved (best val_acc={best_val_acc:.4f}).")
    return {"best_val_acc": best_val_acc, "num_classes": num_classes, "history": history}


if __name__ == "__main__":
    train_model()
