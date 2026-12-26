"""Prepare a balanced subset from Kaggle 'vipoooool/new-plant-diseases-dataset', train, and evaluate."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Dict, List

from src.models.evaluate import evaluate_model
from src.models.train import train_model
from src.utils.config import load_config, resolve_path

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_train_valid_dirs(kaggle_root: Path) -> tuple[Path, Path]:
    """Locate train and valid directories inside the downloaded Kaggle dataset."""
    for p in kaggle_root.rglob("train"):
        if p.is_dir() and (p.parent / "valid").is_dir():
            return p, p.parent / "valid"
    raise FileNotFoundError(f"Could not find train/ and valid/ directories under {kaggle_root}")


def prepare_balanced_kaggle_subset(
    kaggle_root: str | Path,
    train_per_class: int = 80,
    val_per_class: int = 20,
    test_per_class: int = 20,
    seed: int = 42,
) -> Dict:
    """Create disjoint balanced train/validation/test splits across all Kaggle classes."""
    cfg = load_config()
    rng = random.Random(seed)
    src_train, src_valid = find_train_valid_dirs(Path(kaggle_root))

    out_train = resolve_path(cfg["data"]["train_dir"])
    out_val = resolve_path(cfg["data"]["val_dir"])
    out_test = resolve_path(cfg["data"]["test_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    for d in (out_train, out_val, out_test):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    class_dirs = sorted([d for d in src_train.iterdir() if d.is_dir()], key=lambda x: x.name)
    counts: Dict[str, Dict[str, int]] = {}

    for cls_dir in class_dirs:
        cls_name = cls_dir.name
        val_cls_dir = src_valid / cls_name
        if not val_cls_dir.is_dir():
            continue

        tr_files = [f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]
        va_files = [f for f in val_cls_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]
        rng.shuffle(tr_files)
        rng.shuffle(va_files)

        sel_train = tr_files[: min(train_per_class, len(tr_files))]
        sel_val = va_files[: min(val_per_class, len(va_files) // 2)]
        sel_test = va_files[len(sel_val) : len(sel_val) + min(test_per_class, len(va_files) - len(sel_val))]

        for out_base, files in ((out_train, sel_train), (out_val, sel_val), (out_test, sel_test)):
            target = out_base / cls_name
            target.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, target / f.name)

        counts[cls_name] = {"train": len(sel_train), "validation": len(sel_val), "test": len(sel_test)}

    summary = {
        "dataset_source": "kaggle:vipoooool/new-plant-diseases-dataset (balanced subset)",
        "num_classes": len(counts),
        "classes": counts,
    }
    with open(reports_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Prepared balanced Kaggle subset: {len(counts)} classes.")
    return summary


if __name__ == "__main__":
    import kagglehub

    path = kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset")
    prepare_balanced_kaggle_subset(path)
    train_model()
    evaluate_model()
