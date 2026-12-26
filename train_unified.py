"""Unified overnight training pipeline for PlantGuard AI (38 classes).

Integrates PlantSeg, Plant Pathology (FGVC7), PlantDoc (in-the-wild), and
remaining PlantVillage images with exact/near-duplicate removal, class-aware
sampling, 80/10/10 grouped splitting, 5-epoch resumable checkpointing,
dataset-source-wise evaluation, and verified production export.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from io import BytesIO
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import imagehash
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import pyarrow.parquet as pq
import torch
import torch.nn as nn
from huggingface_hub import hf_hub_download
from PIL import Image
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.data.benchmark_kaggle_subset import SUPPORTED_EXTS, find_train_valid_dirs
from src.data.prepare_hybrid_wild_dataset import PLANTDOC_TO_PLANTVILLAGE
from src.inference.predict import PlantDiseasePredictor
from src.models.model import build_mobilenet_v2, unfreeze_top_layers
from src.utils.config import IMAGENET_MEAN, IMAGENET_STD, get_eval_transforms, load_config, resolve_path

# ---------------- Exact Unambiguous Class Mappings ----------------
PLANTSEG_TO_PV: Dict[str, str] = {
    "apple black rot": "Apple___Black_rot",
    "apple rust": "Apple___Cedar_apple_rust",
    "apple scab": "Apple___Apple_scab",
    "bell pepper bacterial spot": "Pepper,_bell___Bacterial_spot",
    "cherry powdery mildew": "Cherry_(including_sour)___Powdery_mildew",
    "citrus greening disease": "Orange___Haunglongbing_(Citrus_greening)",
    "corn gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "corn northern leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "corn rust": "Corn_(maize)___Common_rust_",
    "grape black rot": "Grape___Black_rot",
    "grape leaf spot": "Grape___Leaf_blight_(Isariopsis_Leaf_Spot)",
    "potato early blight": "Potato___Early_blight",
    "potato late blight": "Potato___Late_blight",
    "squash powdery mildew": "Squash___Powdery_mildew",
    "strawberry leaf scorch": "Strawberry___Leaf_scorch",
    "tomato bacterial leaf spot": "Tomato___Bacterial_spot",
    "tomato early blight": "Tomato___Early_blight",
    "tomato late blight": "Tomato___Late_blight",
    "tomato leaf mold": "Tomato___Leaf_Mold",
    "tomato mosaic virus": "Tomato___Tomato_mosaic_virus",
    "tomato septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "tomato yellow leaf curl virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
}

# Plant Pathology 2020 FGVC7: 0=healthy, 1=multiple_diseases (excluded), 2=rust, 3=scab
PLANTPATHOLOGY_TO_PV: Dict[int, str] = {
    0: "Apple___healthy",
    2: "Apple___Cedar_apple_rust",
    3: "Apple___Apple_scab",
}

MAX_TOTAL_IMAGES = 99_000
TARGET_PER_CLASS = 400  # Balanced, CPU-tractable cap prioritizing real-world diversity
MIN_IMAGE_DIM = 64
SEED = 42


def setup_logging(log_file: Path) -> logging.Logger:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("PlantGuardUnified")
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        fmt = logging.Formatter("%(asctime)s | %(levelname)-8s | %(message)s", "%Y-%m-%d %H:%M:%S")
        fh = logging.FileHandler(log_file, encoding="utf-8")
        fh.setFormatter(fmt)
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(fmt)
        logger.addHandler(fh)
        logger.addHandler(sh)
    return logger


def detect_hardware(logger: logging.Logger) -> Dict[str, Any]:
    cpu_cores = os.cpu_count() or 4
    ram_gb = psutil.virtual_memory().total / (1024**3)
    has_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if has_cuda else "cpu")

    if has_cuda:
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        batch_size = 64 if vram_gb >= 8 else 32
        num_workers = min(4, max(1, cpu_cores // 4))
    else:
        vram_gb = 0.0
        batch_size = 32 if ram_gb >= 12 else 16
        num_workers = 0  # Safest on Windows CPU to prevent spawn/RAM spikes

    torch.set_num_threads(max(1, min(cpu_cores - 2, 16)))
    info = {
        "device": str(device),
        "has_cuda": has_cuda,
        "cpu_cores": cpu_cores,
        "ram_gb": round(ram_gb, 2),
        "vram_gb": round(vram_gb, 2),
        "batch_size": batch_size,
        "num_workers": num_workers,
    }
    logger.info("Hardware detected: %s", info)
    return info


def _validate_and_hash(img: Image.Image) -> Optional[Tuple[int, int, str, str]]:
    """Validate dimensions and return (width, height, md5, phash_str)."""
    w, h = img.size
    if w < MIN_IMAGE_DIM or h < MIN_IMAGE_DIM:
        return None
    rgb = img.convert("RGB")
    buf = BytesIO()
    rgb.save(buf, format="JPEG", quality=90)
    md5 = hashlib.md5(buf.getvalue()).hexdigest()
    ph = str(imagehash.phash(rgb))
    return w, h, md5, ph


def _extract_parquet_sources(
    extracted_dir: Path,
    class_set: set[str],
    logger: logging.Logger,
) -> List[Dict[str, Any]]:
    """Materialize Plant Pathology and PlantSeg images into extracted_dir once (cached)."""
    records: List[Dict[str, Any]] = []

    # 1. Plant Pathology 2020 FGVC7
    pp_dir = extracted_dir / "plant_pathology"
    pp_dir.mkdir(parents=True, exist_ok=True)
    pp_manifest_cache = pp_dir / "_records.json"
    if pp_manifest_cache.exists():
        records.extend(json.loads(pp_manifest_cache.read_text(encoding="utf-8")))
        logger.info("Loaded cached Plant Pathology records (%d).", len(records))
    else:
        logger.info("Extracting Plant Pathology (FGVC7)...")
        pp_parquet = hf_hub_download(
            "InriaXagriscienceFM/apple_plant_pathology_2020_fgvc7_classification",
            "data/train-00000-of-00001.parquet",
            repo_type="dataset",
        )
        tbl = pq.read_table(pp_parquet)
        df = tbl.to_pandas()
        pp_recs = []
        for idx, row in df.iterrows():
            lbl = int(row["label"])
            if lbl not in PLANTPATHOLOGY_TO_PV:
                continue
            mapped = PLANTPATHOLOGY_TO_PV[lbl]
            if mapped not in class_set:
                continue
            img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
            out_img = pp_dir / f"pp_{idx:05d}.jpg"
            if not out_img.exists():
                with Image.open(BytesIO(img_bytes)) as im:
                    im.convert("RGB").save(out_img, quality=92)
            pp_recs.append(
                {
                    "path": str(out_img),
                    "dataset": "PlantPathology_FGVC7",
                    "orig_label": f"label_{lbl}",
                    "mapped_class": mapped,
                }
            )
        pp_manifest_cache.write_text(json.dumps(pp_recs), encoding="utf-8")
        records.extend(pp_recs)
        logger.info("Extracted %d Plant Pathology images (multiple_diseases excluded).", len(pp_recs))

    # 2. PlantSeg (XuVV/plantsegv3)
    ps_dir = extracted_dir / "plantseg"
    ps_dir.mkdir(parents=True, exist_ok=True)
    ps_manifest_cache = ps_dir / "_records.json"
    if ps_manifest_cache.exists():
        ps_recs = json.loads(ps_manifest_cache.read_text(encoding="utf-8"))
        records.extend(ps_recs)
        logger.info("Loaded cached PlantSeg records (%d).", len(ps_recs))
    else:
        logger.info("Extracting PlantSeg (XuVV/plantsegv3)...")
        ps_files = [
            "data/train-00000-of-00003.parquet",
            "data/train-00001-of-00003.parquet",
            "data/train-00002-of-00003.parquet",
            "data/validation-00000-of-00001.parquet",
            "data/test-00000-of-00001.parquet",
        ]
        ps_recs = []
        counter = 0
        for fn in ps_files:
            pq_path = hf_hub_download("XuVV/plantsegv3", fn, repo_type="dataset")
            tbl = pq.read_table(pq_path, columns=["image", "answer", "bboxes"])
            df = tbl.to_pandas()
            for _, row in df.iterrows():
                ans = str(row["answer"]).strip().lower()
                if ans not in PLANTSEG_TO_PV:
                    continue
                mapped = PLANTSEG_TO_PV[ans]
                if mapped not in class_set:
                    continue
                img_bytes = row["image"]["bytes"] if isinstance(row["image"], dict) else row["image"]
                out_img = ps_dir / f"ps_{counter:05d}.jpg"
                counter += 1
                if not out_img.exists():
                    with Image.open(BytesIO(img_bytes)) as im:
                        rgb = im.convert("RGB")
                        # Use union bbox crop if bboxes exist and cover <45% of cluttered scene
                        bboxes = row["bboxes"]
                        if bboxes is not None and len(bboxes) > 0:
                            w, h = rgb.size
                            xs1 = [float(b[0]) for b in bboxes]
                            ys1 = [float(b[1]) for b in bboxes]
                            xs2 = [float(b[0]) + float(b[2]) for b in bboxes]
                            ys2 = [float(b[1]) + float(b[3]) for b in bboxes]
                            x1, y1, x2, y2 = min(xs1), min(ys1), max(xs2), max(ys2)
                            area_ratio = ((x2 - x1) * (y2 - y1)) / max(1.0, float(w * h))
                            if 0.05 < area_ratio < 0.45:
                                pad_x = 0.15 * (x2 - x1)
                                pad_y = 0.15 * (y2 - y1)
                                crop_box = (
                                    max(0, int(x1 - pad_x)),
                                    max(0, int(y1 - pad_y)),
                                    min(w, int(x2 + pad_x)),
                                    min(h, int(y2 + pad_y)),
                                )
                                if (crop_box[2] - crop_box[0]) >= MIN_IMAGE_DIM and (crop_box[3] - crop_box[1]) >= MIN_IMAGE_DIM:
                                    rgb = rgb.crop(crop_box)
                        rgb.save(out_img, quality=92)
                ps_recs.append(
                    {
                        "path": str(out_img),
                        "dataset": "PlantSeg",
                        "orig_label": ans,
                        "mapped_class": mapped,
                    }
                )
        ps_manifest_cache.write_text(json.dumps(ps_recs), encoding="utf-8")
        records.extend(ps_recs)
        logger.info("Extracted %d mapped PlantSeg images.", len(ps_recs))

    return records


def build_unified_manifest_and_splits(
    output_dir: Path,
    class_names: List[str],
    logger: logging.Logger,
) -> Tuple[pd.DataFrame, Dict[str, Any]]:
    """Discover all 4 datasets, deduplicate, class-aware sample, and split 80/10/10."""
    ds_out = output_dir / "dataset"
    ds_out.mkdir(parents=True, exist_ok=True)
    manifest_path = ds_out / "unified_manifest.csv"
    stats_path = ds_out / "dataset_statistics.json"

    if manifest_path.exists() and stats_path.exists():
        logger.info("Found existing unified_manifest.csv; reusing deterministic dataset splits.")
        return pd.read_csv(manifest_path), json.loads(stats_path.read_text(encoding="utf-8"))

    import kagglehub

    class_set = set(class_names)
    raw_candidates: List[Dict[str, Any]] = []

    # A & B: Plant Pathology + PlantSeg
    raw_candidates.extend(_extract_parquet_sources(ds_out / "_extracted_sources", class_set, logger))

    # C: PlantDoc (in-the-wild)
    pd_root = Path(kagglehub.dataset_download("abdulhasibuddin/plant-doc-dataset"))
    pd_base = pd_root / "PlantDoc-Dataset" if (pd_root / "PlantDoc-Dataset").exists() else pd_root
    for split_sub in ("train", "test"):
        sp_dir = pd_base / split_sub
        if not sp_dir.is_dir():
            continue
        for cls_dir in sp_dir.iterdir():
            if cls_dir.is_dir() and cls_dir.name in PLANTDOC_TO_PLANTVILLAGE:
                mapped = PLANTDOC_TO_PLANTVILLAGE[cls_dir.name]
                if mapped in class_set:
                    for f in cls_dir.iterdir():
                        if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS:
                            raw_candidates.append(
                                {
                                    "path": str(f),
                                    "dataset": "PlantDoc",
                                    "orig_label": cls_dir.name,
                                    "mapped_class": mapped,
                                }
                            )

    # D: Remaining PlantVillage
    pv_root = Path(kagglehub.dataset_download("vipoooool/new-plant-diseases-dataset"))
    pv_train, pv_valid = find_train_valid_dirs(pv_root)
    rng = random.Random(SEED)
    for pv_split in (pv_train, pv_valid):
        for cls_dir in sorted([d for d in pv_split.iterdir() if d.is_dir()], key=lambda x: x.name):
            if cls_dir.name not in class_set:
                continue
            files = [f for f in cls_dir.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXTS]
            rng.shuffle(files)
            # Pre-cap PlantVillage candidates per class before hashing to keep CPU hashing fast
            for f in files[: TARGET_PER_CLASS + 120]:
                raw_candidates.append(
                    {
                        "path": str(f),
                        "dataset": "PlantVillage",
                        "orig_label": cls_dir.name,
                        "mapped_class": cls_dir.name,
                    }
                )

    logger.info("Total raw candidate images collected: %d. Running corruption & hash deduplication...", len(raw_candidates))

    # Prioritize in-the-wild datasets first during deduplication
    priority_order = {"PlantSeg": 0, "PlantPathology_FGVC7": 1, "PlantDoc": 2, "PlantVillage": 3}
    raw_candidates.sort(key=lambda r: priority_order.get(r["dataset"], 9))

    seen_md5: set[str] = set()
    seen_phash: Dict[str, str] = {}  # (mapped_class + phash) -> path
    manifest_rows: List[Dict[str, Any]] = []
    excluded_reasons = Counter()
    valid_by_class: Dict[str, List[Dict[str, Any]]] = defaultdict(list)

    for rec in raw_candidates:
        p = Path(rec["path"])
        try:
            with Image.open(p) as im:
                res = _validate_and_hash(im)
        except Exception:
            res = None

        if res is None:
            excluded_reasons["corrupted_or_too_small"] += 1
            manifest_rows.append(
                {**rec, "width": 0, "height": 0, "duplicate_status": "corrupted", "selection_status": "excluded", "split": "none"}
            )
            continue

        w, h, md5, ph = res
        if md5 in seen_md5:
            excluded_reasons["exact_duplicate"] += 1
            manifest_rows.append(
                {**rec, "width": w, "height": h, "duplicate_status": "exact_duplicate", "selection_status": "excluded", "split": "none"}
            )
            continue

        ph_key = f"{rec['mapped_class']}::{ph}"
        if ph_key in seen_phash:
            excluded_reasons["near_duplicate"] += 1
            manifest_rows.append(
                {**rec, "width": w, "height": h, "duplicate_status": "near_duplicate", "selection_status": "excluded", "split": "none"}
            )
            continue

        seen_md5.add(md5)
        seen_phash[ph_key] = rec["path"]
        row = {
            **rec,
            "width": w,
            "height": h,
            "duplicate_status": "unique",
            "selection_status": "candidate",
            "split": "none",
            "_phash": ph,
        }
        valid_by_class[rec["mapped_class"]].append(row)

    # Class-aware sampling: keep all in-the-wild images first, fill remaining up to TARGET_PER_CLASS with PlantVillage
    selected_rows: List[Dict[str, Any]] = []
    for cls in class_names:
        items = valid_by_class.get(cls, [])
        wild = [x for x in items if x["dataset"] != "PlantVillage"]
        pv = [x for x in items if x["dataset"] == "PlantVillage"]
        rng.shuffle(wild)
        rng.shuffle(pv)

        # Keep up to TARGET_PER_CLASS, prioritizing in-the-wild diversity
        chosen = wild[:TARGET_PER_CLASS]
        if len(chosen) < TARGET_PER_CLASS:
            need = TARGET_PER_CLASS - len(chosen)
            chosen.extend(pv[:need])
            for dropped in pv[need:]:
                excluded_reasons["class_cap_reached"] += 1
                dropped["selection_status"] = "excluded_cap"
                manifest_rows.append({k: v for k, v in dropped.items() if k != "_phash"})
        else:
            for dropped in wild[TARGET_PER_CLASS:] + pv:
                excluded_reasons["class_cap_reached"] += 1
                dropped["selection_status"] = "excluded_cap"
                manifest_rows.append({k: v for k, v in dropped.items() if k != "_phash"})

        # 80% train / 10% val / 10% test split per class
        rng.shuffle(chosen)
        n = len(chosen)
        n_tr = max(1, int(n * 0.80))
        n_va = max(1, int(n * 0.10))
        if n_tr + n_va >= n:
            n_tr = max(1, n - 2)
            n_va = 1

        for idx, item in enumerate(chosen):
            item["selection_status"] = "selected"
            if idx < n_tr:
                item["split"] = "train"
            elif idx < n_tr + n_va:
                item["split"] = "validation"
            else:
                item["split"] = "test"
            clean = {k: v for k, v in item.items() if k != "_phash"}
            selected_rows.append(clean)
            manifest_rows.append(clean)

    assert len(selected_rows) <= MAX_TOTAL_IMAGES, "Exceeded 99,000 cap"

    manifest_df = pd.DataFrame(manifest_rows)
    manifest_df.to_csv(manifest_path, index=False)

    sel_df = manifest_df[manifest_df["selection_status"] == "selected"]
    stats = {
        "total_selected": int(len(sel_df)),
        "by_split": sel_df["split"].value_counts().to_dict(),
        "by_dataset": sel_df["dataset"].value_counts().to_dict(),
        "by_class": sel_df["mapped_class"].value_counts().to_dict(),
        "excluded_reasons": dict(excluded_reasons),
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    (ds_out / "class_mapping.json").write_text(
        json.dumps({"plantseg": PLANTSEG_TO_PV, "plant_pathology": PLANTPATHOLOGY_TO_PV, "plantdoc": PLANTDOC_TO_PLANTVILLAGE}, indent=2),
        encoding="utf-8",
    )
    logger.info("Unified dataset ready: %d selected | Splits=%s | Sources=%s", stats["total_selected"], stats["by_split"], stats["by_dataset"])
    return manifest_df, stats


class ManifestDataset(Dataset):
    """Memory-efficient on-demand image dataset backed by unified_manifest.csv."""

    def __init__(self, df: pd.DataFrame, class_to_idx: Dict[str, int], transform: transforms.Compose) -> None:
        self.paths = df["path"].tolist()
        self.labels = [class_to_idx[c] for c in df["mapped_class"].tolist()]
        self.datasets = df["dataset"].tolist()
        self.transform = transform

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        with Image.open(self.paths[idx]) as im:
            rgb = im.convert("RGB")
        return self.transform(rgb), self.labels[idx]


def run_unified_pipeline() -> None:
    cfg = load_config()
    output_dir = PROJECT_ROOT / "training_output"
    ckpt_dir = output_dir / "checkpoints"
    eval_dir = output_dir / "evaluation"
    exp_dir = output_dir / "exported_model"
    for d in (ckpt_dir, eval_dir, exp_dir):
        d.mkdir(parents=True, exist_ok=True)

    logger = setup_logging(output_dir / "logs" / "training.log")
    logger.info("=== Starting PlantGuard AI Unified Training Pipeline ===")

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    hw = detect_hardware(logger)
    device = torch.device(hw["device"])

    class_names_path = resolve_path(cfg["paths"]["class_names"])
    class_names: List[str] = json.loads(class_names_path.read_text(encoding="utf-8"))
    assert len(class_names) == 38, f"Expected 38 classes, got {len(class_names)}"
    class_to_idx = {c: i for i, c in enumerate(class_names)}

    # 1. Build unified manifest & splits
    manifest_df, ds_stats = build_unified_manifest_and_splits(output_dir, class_names, logger)
    sel_df = manifest_df[manifest_df["selection_status"] == "selected"].copy()

    train_df = sel_df[sel_df["split"] == "train"].reset_index(drop=True)
    val_df = sel_df[sel_df["split"] == "validation"].reset_index(drop=True)
    test_df = sel_df[sel_df["split"] == "test"].reset_index(drop=True)

    train_tf = transforms.Compose(
        [
            transforms.RandomResizedCrop(224, scale=(0.75, 1.0)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=18),
            transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    eval_tf = get_eval_transforms(224)

    train_ds = ManifestDataset(train_df, class_to_idx, train_tf)
    val_ds = ManifestDataset(val_df, class_to_idx, eval_tf)
    test_ds = ManifestDataset(test_df, class_to_idx, eval_tf)

    batch_size = hw["batch_size"]
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=hw["num_workers"])
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=hw["num_workers"])
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=hw["num_workers"])

    # 2. Initialize MobileNetV2 + Checkpointing / Auto-Resume
    model = build_mobilenet_v2(num_classes=38, pretrained=True, freeze_backbone=True).to(device)
    existing_ckpt = resolve_path(cfg["paths"]["best_model"])
    if existing_ckpt.exists():
        try:
            st = torch.load(existing_ckpt, map_location=device, weights_only=True)
            if st.get("num_classes") == 38:
                model.load_state_dict(st["model_state_dict"])
                logger.info("Initialized weights from existing 38-class checkpoint: %s", existing_ckpt)
        except Exception as exc:
            logger.warning("Could not load existing checkpoint (%s); using ImageNet weights.", exc)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    stage1_epochs = 3
    stage2_epochs = 8
    latest_ckpt_path = ckpt_dir / "latest_checkpoint.pth"
    best_ckpt_path = ckpt_dir / "best_checkpoint.pth"

    history: Dict[str, List[float]] = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}
    best_val_acc = -1.0
    start_stage = 1
    start_epoch = 1

    if latest_ckpt_path.exists():
        ck = torch.load(latest_ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        history = ck["history"]
        best_val_acc = float(ck["best_val_acc"])
        start_stage = int(ck["stage"])
        start_epoch = int(ck["epoch"]) + 1
        logger.info("Resumed from latest_checkpoint.pth (stage=%d, next_epoch=%d, best_val_acc=%.4f)", start_stage, start_epoch, best_val_acc)

    def run_pass(loader: DataLoader, opt: Optional[torch.optim.Optimizer]) -> Tuple[float, float]:
        is_tr = opt is not None
        model.train() if is_tr else model.eval()
        tot_loss, corr, tot = 0.0, 0, 0
        with torch.set_grad_enabled(is_tr):
            for imgs, lbls in loader:
                imgs, lbls = imgs.to(device), lbls.to(device)
                if is_tr:
                    opt.zero_grad()
                out = model(imgs)
                loss = criterion(out, lbls)
                if is_tr:
                    loss.backward()
                    opt.step()
                tot_loss += float(loss.item()) * imgs.size(0)
                corr += int((out.argmax(1) == lbls).sum().item())
                tot += imgs.size(0)
        return tot_loss / max(1, tot), corr / max(1, tot)

    # Stage 1: Classifier Head
    if start_stage == 1:
        for p in model.features.parameters():
            p.requires_grad = False
        opt1 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=8e-4, weight_decay=1e-4)
        for ep in range(start_epoch, stage1_epochs + 1):
            tr_l, tr_a = run_pass(train_loader, opt1)
            va_l, va_a = run_pass(val_loader, None)
            history["train_loss"].append(tr_l)
            history["val_loss"].append(va_l)
            history["train_acc"].append(tr_a)
            history["val_acc"].append(va_a)
            logger.info("[Stage 1 %d/%d] train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f", ep, stage1_epochs, tr_l, tr_a, va_l, va_a)
            if va_a > best_val_acc:
                best_val_acc = va_a
                torch.save({"model_state_dict": model.state_dict(), "val_acc": va_a, "class_names": class_names}, best_ckpt_path)
            if ep % 5 == 0 or ep == stage1_epochs:
                torch.save(
                    {"stage": 1 if ep < stage1_epochs else 2, "epoch": 0 if ep == stage1_epochs else ep, "model_state_dict": model.state_dict(), "history": history, "best_val_acc": best_val_acc, "class_names": class_names},
                    latest_ckpt_path,
                )
        start_stage = 2
        start_epoch = 1

    # Stage 2: Fine-tuning upper backbone blocks
    if start_stage == 2 and start_epoch <= stage2_epochs:
        unfreeze_top_layers(model, num_blocks=8)
        opt2 = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=2e-4, weight_decay=1e-4)
        sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=stage2_epochs)
        no_imp = 0
        for ep in range(start_epoch, stage2_epochs + 1):
            tr_l, tr_a = run_pass(train_loader, opt2)
            va_l, va_a = run_pass(val_loader, None)
            sched2.step()
            history["train_loss"].append(tr_l)
            history["val_loss"].append(va_l)
            history["train_acc"].append(tr_a)
            history["val_acc"].append(va_a)
            logger.info("[Stage 2 %d/%d] train_loss=%.4f train_acc=%.4f | val_loss=%.4f val_acc=%.4f", ep, stage2_epochs, tr_l, tr_a, va_l, va_a)
            if va_a > best_val_acc:
                best_val_acc = va_a
                no_imp = 0
                torch.save({"model_state_dict": model.state_dict(), "val_acc": va_a, "class_names": class_names}, best_ckpt_path)
            else:
                no_imp += 1
            if ep % 5 == 0 or ep == stage2_epochs:
                torch.save(
                    {"stage": 2, "epoch": ep, "model_state_dict": model.state_dict(), "optimizer_state_dict": opt2.state_dict(), "scheduler_state_dict": sched2.state_dict(), "history": history, "best_val_acc": best_val_acc, "class_names": class_names},
                    latest_ckpt_path,
                )
            if no_imp >= 4:
                logger.info("Early stopping triggered in Stage 2.")
                break

    # 3. Load Best Checkpoint & Evaluate on Untouched Test Set
    best_st = torch.load(best_ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(best_st["model_state_dict"])
    model.eval()

    y_true, y_pred = [], []
    with torch.no_grad():
        for imgs, lbls in test_loader:
            preds = model(imgs.to(device)).argmax(1).cpu().tolist()
            y_pred.extend(preds)
            y_true.extend(lbls.tolist())

    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred, average="weighted", zero_division=0))
    rec = float(recall_score(y_true, y_pred, average="weighted", zero_division=0))
    f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))

    # Source-wise accuracy
    test_df["y_true"] = y_true
    test_df["y_pred"] = y_pred
    source_metrics = {}
    for src_name, grp in test_df.groupby("dataset"):
        source_metrics[src_name] = {
            "count": int(len(grp)),
            "accuracy": round(float(accuracy_score(grp["y_true"], grp["y_pred"])), 4),
        }

    rep_dict = classification_report(y_true, y_pred, target_names=class_names, output_dict=True, zero_division=0)
    pd.DataFrame(rep_dict).T.to_csv(eval_dir / "classification_report.csv")

    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(16, 14))
    ax.imshow(cm, cmap="Greens")
    ax.set_title(f"Unified 38-Class Test Confusion Matrix (Acc={acc:.2%})")
    plt.tight_layout()
    fig.savefig(eval_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)

    # Training curves
    ep_range = range(1, len(history["train_acc"]) + 1)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    ax1.plot(ep_range, history["train_acc"], label="Train Acc")
    ax1.plot(ep_range, history["val_acc"], label="Val Acc")
    ax1.legend(); ax1.set_title("Accuracy")
    ax2.plot(ep_range, history["train_loss"], label="Train Loss")
    ax2.plot(ep_range, history["val_loss"], label="Val Loss")
    ax2.legend(); ax2.set_title("Loss")
    plt.tight_layout()
    fig.savefig(eval_dir / "training_curves.png", dpi=150)
    plt.close(fig)

    eval_summary = {
        "architecture": "MobileNetV2 (Unified Multi-Dataset Fine-Tuned)",
        "num_classes": 38,
        "test_samples": len(y_true),
        "accuracy": round(acc, 4),
        "precision_weighted": round(prec, 4),
        "recall_weighted": round(rec, 4),
        "f1_weighted": round(f1, 4),
        "source_wise_accuracy": source_metrics,
        "best_val_accuracy": round(best_val_acc, 4),
    }
    (eval_dir / "evaluation_summary.json").write_text(json.dumps(eval_summary, indent=2), encoding="utf-8")
    logger.info("Final Test Evaluation: Acc=%.4f | Prec=%.4f | Rec=%.4f | F1=%.4f | Sources=%s", acc, prec, rec, f1, source_metrics)

    # 4. Export, Verify Compatibility, Backup & Promote
    final_model_path = exp_dir / "final_model.pth"
    torch.save({"model_state_dict": model.state_dict(), "num_classes": 38, "img_size": 224}, final_model_path)

    if existing_ckpt.exists():
        shutil.copy2(existing_ckpt, existing_ckpt.with_suffix(".pth.bak"))
    shutil.copy2(final_model_path, existing_ckpt)

    # Compatibility test with PlantDiseasePredictor
    predictor = PlantDiseasePredictor()
    sample_test_img = test_df.iloc[0]["path"]
    pred_out = predictor.predict(sample_test_img)
    assert pred_out["predicted_label"] in class_names
    assert len(pred_out["top_predictions"]) == 3
    logger.info("On-device inference compatibility verified on %s -> %s (%.2f%%)", sample_test_img, pred_out["predicted_label"], pred_out["confidence_pct"])

    # Update app metrics & reports
    metrics_out = {**eval_summary, "confusion_matrix": cm.tolist(), "class_names": class_names}
    resolve_path(cfg["paths"]["model_metrics"]).write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    shutil.copy2(eval_dir / "confusion_matrix.png", resolve_path(cfg["paths"]["reports_dir"]) / "confusion_matrix.png")
    shutil.copy2(eval_dir / "training_curves.png", resolve_path(cfg["paths"]["reports_dir"]) / "training_curves.png")

    # Final Markdown report
    report_md = (
        f"# Unified Training Report — PlantGuard AI\n\n"
        f"- **Architecture:** MobileNetV2 (38 classes, 224x224 RGB)\n"
        f"- **Total Selected Images:** {ds_stats['total_selected']} (Splits: {ds_stats['by_split']})\n"
        f"- **Sources:** {ds_stats['by_dataset']}\n"
        f"- **Excluded:** {ds_stats['excluded_reasons']}\n"
        f"- **Best Val Accuracy:** {best_val_acc:.2%}\n"
        f"- **Test Accuracy:** {acc:.2%} | **Precision:** {prec:.2%} | **Recall:** {rec:.2%} | **F1:** {f1:.2%}\n"
        f"- **Source-Wise Test Accuracy:** {source_metrics}\n"
    )
    (output_dir / "final_training_report.md").write_text(report_md, encoding="utf-8")
    logger.info("=== Unified Pipeline Complete ===")


if __name__ == "__main__":
    run_unified_pipeline()
