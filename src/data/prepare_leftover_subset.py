"""Create a second balanced subset strictly from leftover (unused) Kaggle images, then train & evaluate."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Dict, Set

from src.data.benchmark_kaggle_subset import SUPPORTED_EXTS, find_train_valid_dirs
from src.models.evaluate import evaluate_model
from src.models.train import train_model
from src.utils.config import load_config, resolve_path


def _collect_existing_filenames(split_dirs: tuple[Path, ...]) -> Dict[str, Set[str]]:
    """Record filenames already used per class in the previous subset."""
    used: Dict[str, Set[str]] = {}
    for split_dir in split_dirs:
        if not split_dir.exists():
            continue
        for cls_dir in split_dir.iterdir():
            if cls_dir.is_dir():
                s = used.setdefault(cls_dir.name, set())
                for f in cls_dir.iterdir():
                    if f.is_file():
                        s.add(f.name)
    return used


def prepare_leftover_kaggle_subset(
    kaggle_root: str | Path,
    train_per_class: int = 80,
    val_per_class: int = 20,
    test_per_class: int = 20,
    seed: int = 101,
) -> Dict:
    """Build a balanced subset using only images NOT used in the previous subset."""
    cfg = load_config()
    rng = random.Random(seed)
    src_train, src_valid = find_train_valid_dirs(Path(kaggle_root))

    out_train = resolve_path(cfg["data"]["train_dir"])
    out_val = resolve_path(cfg["data"]["val_dir"])
    out_test = resolve_path(cfg["data"]["test_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    used_by_class = _collect_existing_filenames((out_train, out_val, out_test))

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

        already_used = used_by_class.get(cls_name, set())
        tr_leftover = [
            f for f in cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS and f.name not in already_used
        ]
        va_leftover = [
            f for f in val_cls_dir.iterdir()
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS and f.name not in already_used
        ]
        rng.shuffle(tr_leftover)
        rng.shuffle(va_leftover)

        sel_train = tr_leftover[: min(train_per_class, len(tr_leftover))]
        sel_val = va_leftover[: min(val_per_class, len(va_leftover) // 2)]
        sel_test = va_leftover[len(sel_val) : len(sel_val) + min(test_per_class, len(va_leftover) - len(sel_val))]

        for out_base, files in ((out_train, sel_train), (out_val, sel_val), (out_test, sel_test)):
            target = out_base / cls_name
            target.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, target / f.name)

        counts[cls_name] = {
            "train": len(sel_train),
            "validation": len(sel_val),
            "test": len(sel_test),
            "excluded_from_subset1": len(already_used),
        }

    summary = {
        "dataset_source": "kaggle:vipoooool/new-plant-diseases-dataset (leftover balanced subset #2)",
        "num_classes": len(counts),
        "classes": counts,
    }
    with open(reports_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Prepared leftover balanced subset #2: {len(counts)} classes (zero overlap with subset #1).")
    return summary


if __name__ == "__main__":
    import kagglehub

    path = kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset")
    prepare_leftover_kaggle_subset(path)
    train_model()
    evaluate_model()
