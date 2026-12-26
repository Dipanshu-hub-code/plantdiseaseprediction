"""Combine PlantVillage balanced subset with PlantDoc in-the-wild images, then train and evaluate."""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Dict

from PIL import Image

from src.data.benchmark_kaggle_subset import SUPPORTED_EXTS, find_train_valid_dirs
from src.models.evaluate import evaluate_model
from src.models.train import train_model
from src.utils.config import load_config, resolve_path

PLANTDOC_TO_PLANTVILLAGE: Dict[str, str] = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Apple leaf": "Apple___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot",
    "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy",
    "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "grape leaf": "Grape___healthy",
    "grape leaf black rot": "Grape___Black_rot",
}


def _is_valid(p: Path) -> bool:
    try:
        with Image.open(p) as im:
            im.verify()
        return True
    except Exception:
        return False


def prepare_hybrid_dataset(
    pv_root: Path,
    pd_root: Path,
    pv_train_per_class: int = 80,
    pv_val_per_class: int = 20,
    pv_test_per_class: int = 20,
    seed: int = 42,
) -> Dict:
    """Merge PlantVillage balanced subset with PlantDoc in-the-wild train/test splits."""
    cfg = load_config()
    rng = random.Random(seed)
    pv_train, pv_valid = find_train_valid_dirs(pv_root)

    pd_base = pd_root / "PlantDoc-Dataset"
    if not pd_base.exists():
        pd_base = pd_root
    pd_train = pd_base / "train"
    pd_test = pd_base / "test"

    out_train = resolve_path(cfg["data"]["train_dir"])
    out_val = resolve_path(cfg["data"]["val_dir"])
    out_test = resolve_path(cfg["data"]["test_dir"])
    reports_dir = resolve_path(cfg["paths"]["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    for d in (out_train, out_val, out_test):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    counts: Dict[str, Dict[str, int]] = {}
    for cls_dir in sorted([d for d in pv_train.iterdir() if d.is_dir()], key=lambda x: x.name):
        cls = cls_dir.name
        val_cls = pv_valid / cls
        if not val_cls.is_dir():
            continue

        tr_files = [f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]
        va_files = [f for f in val_cls.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]
        rng.shuffle(tr_files)
        rng.shuffle(va_files)

        sel_tr = tr_files[: min(pv_train_per_class, len(tr_files))]
        sel_va = va_files[: min(pv_val_per_class, len(va_files) // 2)]
        sel_te = va_files[len(sel_va) : len(sel_va) + min(pv_test_per_class, len(va_files) - len(sel_va))]

        for base, files in ((out_train, sel_tr), (out_val, sel_va), (out_test, sel_te)):
            t = base / cls
            t.mkdir(parents=True, exist_ok=True)
            for f in files:
                shutil.copy2(f, t / f"pv_{f.name}")

        counts[cls] = {"train": len(sel_tr), "validation": len(sel_va), "test": len(sel_te), "plantdoc_added": 0}

    # Add PlantDoc in-the-wild images mapped to PlantVillage classes
    skipped = 0
    for pd_cls, pv_cls in PLANTDOC_TO_PLANTVILLAGE.items():
        if pv_cls not in counts:
            continue
        src_tr = pd_train / pd_cls
        if src_tr.is_dir():
            files = [f for f in src_tr.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]
            rng.shuffle(files)
            n_val = max(1, int(len(files) * 0.15))
            for idx, f in enumerate(files):
                if not _is_valid(f):
                    skipped += 1
                    continue
                dest_split = out_val if idx < n_val else out_train
                shutil.copy2(f, dest_split / pv_cls / f"pd_{f.name}")
                if idx < n_val:
                    counts[pv_cls]["validation"] += 1
                else:
                    counts[pv_cls]["train"] += 1
                counts[pv_cls]["plantdoc_added"] += 1

        src_te = pd_test / pd_cls
        if src_te.is_dir():
            for f in src_te.iterdir():
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS:
                    if not _is_valid(f):
                        skipped += 1
                        continue
                    shutil.copy2(f, out_test / pv_cls / f"pd_{f.name}")
                    counts[pv_cls]["test"] += 1
                    counts[pv_cls]["plantdoc_added"] += 1

    summary = {
        "dataset_source": "PlantVillage (balanced) + PlantDoc (in-the-wild)",
        "num_classes": len(counts),
        "corrupted_skipped": skipped,
        "classes": counts,
    }
    with open(reports_dir / "dataset_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"Prepared hybrid PlantVillage + PlantDoc dataset: {len(counts)} classes ({skipped} corrupted skipped).")
    return summary


if __name__ == "__main__":
    import kagglehub

    pv_path = Path(kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset"))
    pd_path = Path(kagglehub.dataset_download("abdulhasibuddin/plant-doc-dataset"))
    prepare_hybrid_dataset(pv_path, pd_path)
    train_model()
    evaluate_model()
