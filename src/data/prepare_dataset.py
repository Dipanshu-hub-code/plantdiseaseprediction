"""Dataset preparation, PlantVillage synthetic fallback, integrity check, and 70/15/15 split."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

from src.utils.config import load_config, resolve_path

SUPPORTED_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

SAMPLE_CLASSES = [
    "Tomato___Early_blight",
    "Tomato___Late_blight",
    "Tomato___Bacterial_spot",
    "Tomato___healthy",
    "Potato___Early_blight",
    "Potato___Late_blight",
    "Potato___healthy",
    "Pepper,_bell___Bacterial_spot",
    "Pepper,_bell___healthy",
]


def _draw_synthetic_leaf(class_name: str, rng: np.random.Generator, size: int = 224) -> np.ndarray:
    """Create a realistic synthetic leaf image with class-specific visual patterns."""
    # Soil/light neutral background
    bg_val = rng.integers(190, 235, size=3)
    img = np.full((size, size, 3), bg_val, dtype=np.uint8)
    noise = rng.integers(-12, 13, size=(size, size, 3))
    img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    # Distinct leaf morphology and base color by plant species
    cx, cy = size // 2 + int(rng.integers(-8, 9)), size // 2 + int(rng.integers(-8, 9))
    angle = float(rng.integers(-20, 21))

    if "Tomato" in class_name:
        leaf_color = (int(rng.integers(35, 65)), int(rng.integers(125, 165)), int(rng.integers(30, 55)))
        # Compound 3-leaflet tomato silhouette
        cv2.ellipse(img, (cx, cy - 18), (42, 58), angle, 0, 360, leaf_color, -1)
        cv2.ellipse(img, (cx - 42, cy + 20), (34, 24), angle - 35, 0, 360, leaf_color, -1)
        cv2.ellipse(img, (cx + 42, cy + 20), (34, 24), angle + 35, 0, 360, leaf_color, -1)
        ax1, ax2 = 52, 65
    elif "Potato" in class_name:
        leaf_color = (int(rng.integers(55, 85)), int(rng.integers(140, 178)), int(rng.integers(40, 68)))
        # Broad rounded potato leaf with lateral veins
        ax1, ax2 = int(rng.integers(66, 78)), int(rng.integers(68, 82))
        cv2.ellipse(img, (cx, cy), (ax1, ax2), angle, 0, 360, leaf_color, -1)
        vein_c = (min(255, leaf_color[0] + 30), min(255, leaf_color[1] + 30), min(255, leaf_color[2] + 20))
        for dy in (-30, 0, 30):
            cv2.line(img, (cx, cy + dy), (cx - 42, cy + dy - 14), vein_c, 2)
            cv2.line(img, (cx, cy + dy), (cx + 42, cy + dy - 14), vein_c, 2)
    else:
        leaf_color = (int(rng.integers(20, 45)), int(rng.integers(145, 185)), int(rng.integers(50, 80)))
        # Elongated pointed bell pepper leaf
        ax1, ax2 = int(rng.integers(38, 48)), int(rng.integers(82, 95))
        cv2.ellipse(img, (cx, cy), (ax1, ax2), angle, 0, 360, leaf_color, -1)

    # Central midrib vein
    vein_color = (min(255, leaf_color[0] + 35), min(255, leaf_color[1] + 35), min(255, leaf_color[2] + 25))
    cv2.line(img, (cx, cy - ax2 + 10), (cx, cy + ax2 - 10), vein_color, 2)

    # Add disease-specific visual lesions
    if "Early_blight" in class_name:
        for _ in range(int(rng.integers(6, 13))):
            px = int(cx + rng.integers(-ax1 // 2, ax1 // 2))
            py = int(cy + rng.integers(-ax2 // 2, ax2 // 2))
            r = int(rng.integers(6, 14))
            cv2.circle(img, (px, py), r, (165, 145, 45), -1)  # yellow halo
            cv2.circle(img, (px, py), max(3, r - 3), (75, 45, 25), -1)  # dark concentric core
    elif "Late_blight" in class_name:
        for _ in range(int(rng.integers(4, 9))):
            px = int(cx + rng.integers(-ax1 // 2, ax1 // 2))
            py = int(cy + rng.integers(-ax2 // 2, ax2 // 2))
            rx, ry = int(rng.integers(10, 22)), int(rng.integers(8, 18))
            cv2.ellipse(img, (px, py), (rx, ry), float(rng.integers(0, 180)), 0, 360, (48, 42, 36), -1)
    elif "Bacterial_spot" in class_name:
        for _ in range(int(rng.integers(18, 35))):
            px = int(cx + rng.integers(-ax1 // 2, ax1 // 2))
            py = int(cy + rng.integers(-ax2 // 2, ax2 // 2))
            r = int(rng.integers(2, 5))
            cv2.circle(img, (px, py), r, (35, 30, 20), -1)

    return img


def generate_sample_plantvillage(raw_dir: Path, images_per_class: int = 80, seed: int = 42) -> None:
    """Create a PlantVillage-structured sample dataset if raw_dir has no class folders."""
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    for cls in SAMPLE_CLASSES:
        cls_dir = raw_dir / cls
        cls_dir.mkdir(parents=True, exist_ok=True)
        for i in range(images_per_class):
            arr = _draw_synthetic_leaf(cls, rng)
            Image.fromarray(arr).save(cls_dir / f"{cls}_{i:04d}.jpg", quality=92)


def _is_valid_image(path: Path) -> bool:
    """Verify an image can be opened and decoded without corruption."""
    try:
        with Image.open(path) as im:
            im.verify()
        return True
    except Exception:
        return False


def prepare_splits(config: Dict | None = None) -> Dict:
    """Audit raw dataset, filter corrupted files, and create 70/15/15 train/val/test splits."""
    cfg = config or load_config()
    seed = cfg["project"]["random_seed"]
    rng = random.Random(seed)

    raw_dir = resolve_path(cfg["data"]["raw_dir"])
    train_dir = resolve_path(cfg["data"]["train_dir"])
    val_dir = resolve_path(cfg["data"]["val_dir"])
    test_dir = resolve_path(cfg["data"]["test_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    # Detect existing class directories (handle nested PlantVillage/color folder if extracted directly)
    class_dirs = [d for d in raw_dir.iterdir() if d.is_dir()] if raw_dir.exists() else []
    if len(class_dirs) == 1 and any(sub.is_dir() for sub in class_dirs[0].iterdir()):
        raw_dir = class_dirs[0]
        class_dirs = [d for d in raw_dir.iterdir() if d.is_dir()]

    if not class_dirs:
        print(f"No PlantVillage folders found in {raw_dir}. Generating sample PlantVillage-schema dataset...")
        generate_sample_plantvillage(raw_dir, images_per_class=120, seed=seed)
        class_dirs = [d for d in raw_dir.iterdir() if d.is_dir()]
        dataset_source = "synthetic_plantvillage_sample"
    else:
        dataset_source = str(raw_dir.name)

    # Clean old splits
    for split_dir in (train_dir, val_dir, test_dir):
        if split_dir.exists():
            shutil.rmtree(split_dir)
        split_dir.mkdir(parents=True, exist_ok=True)

    train_frac = float(cfg["data"]["train_frac"])
    val_frac = float(cfg["data"]["val_frac"])

    audit_counts: Dict[str, Dict[str, int]] = {}
    corrupted_count = 0

    for cls_dir in sorted(class_dirs, key=lambda p: p.name):
        cls_name = cls_dir.name
        valid_files: List[Path] = []
        for f in sorted(cls_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS:
                if _is_valid_image(f):
                    valid_files.append(f)
                else:
                    corrupted_count += 1

        if not valid_files:
            continue

        rng.shuffle(valid_files)
        n = len(valid_files)
        n_train = max(1, int(n * train_frac))
        n_val = max(1, int(n * val_frac))
        if n_train + n_val >= n:
            n_train = max(1, n - 2)
            n_val = 1

        splits: List[Tuple[Path, List[Path]]] = [
            (train_dir / cls_name, valid_files[:n_train]),
            (val_dir / cls_name, valid_files[n_train : n_train + n_val]),
            (test_dir / cls_name, valid_files[n_train + n_val :]),
        ]
        for out_dir, files in splits:
            out_dir.mkdir(parents=True, exist_ok=True)
            for src_file in files:
                shutil.copy2(src_file, out_dir / src_file.name)

        audit_counts[cls_name] = {
            "total": n,
            "train": len(splits[0][1]),
            "validation": len(splits[1][1]),
            "test": len(splits[2][1]),
        }

    summary = {
        "dataset_source": dataset_source,
        "num_classes": len(audit_counts),
        "corrupted_images_skipped": corrupted_count,
        "classes": audit_counts,
    }
    with open(reports_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"Dataset prepared ({dataset_source}): {len(audit_counts)} classes, {corrupted_count} corrupted skipped.")
    return summary


if __name__ == "__main__":
    prepare_splits()
