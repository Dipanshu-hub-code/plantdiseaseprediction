"""Reusable image prediction and disease information lookup module."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Tuple

import torch
import torch.nn.functional as F
from PIL import Image, UnidentifiedImageError

from src.models.model import build_mobilenet_v2
from src.utils.config import get_eval_transforms, load_config, resolve_path


def parse_class_label(raw_label: str) -> Tuple[str, str]:
    """Convert PlantVillage folder label (e.g. 'Tomato___Early_blight') into (plant, condition)."""
    if "___" in raw_label:
        plant, cond = raw_label.split("___", 1)
    else:
        plant, cond = "Unknown", raw_label
    plant_clean = plant.replace(",_", " ").replace("_", " ").strip()
    cond_clean = cond.replace("_", " ").strip().title()
    return plant_clean, cond_clean


class PlantDiseasePredictor:
    """Loads trained MobileNetV2 checkpoint and performs validated leaf disease prediction."""

    def __init__(self, config: Dict[str, Any] | None = None) -> None:
        self.cfg = config or load_config()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        with open(resolve_path(self.cfg["paths"]["class_names"]), "r", encoding="utf-8") as f:
            self.class_names: List[str] = json.load(f)

        ckpt = torch.load(resolve_path(self.cfg["paths"]["best_model"]), map_location=self.device, weights_only=True)
        self.img_size = int(ckpt.get("img_size", self.cfg["data"]["img_size"]))
        self.transform = get_eval_transforms(self.img_size)

        self.model = build_mobilenet_v2(num_classes=len(self.class_names), pretrained=False, freeze_backbone=False)
        self.model.load_state_dict(ckpt["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

        info_path = Path(__file__).resolve().parent / "disease_info.json"
        with open(info_path, "r", encoding="utf-8") as f:
            self.disease_db: Dict[str, Any] = json.load(f)

        self.confidence_threshold = float(self.cfg["inference"]["confidence_threshold"])
        self.top_k = int(self.cfg["inference"]["top_k"])

    def load_and_validate_image(self, image_input: Path | str | bytes | BinaryIO) -> Image.Image:
        """Open an uploaded image or path, validate format, and convert to RGB."""
        try:
            if isinstance(image_input, (str, Path)):
                im = Image.open(image_input)
            elif isinstance(image_input, bytes):
                im = Image.open(BytesIO(image_input))
            else:
                im = Image.open(image_input)
            im.load()
            return im.convert("RGB")
        except (UnidentifiedImageError, OSError, ValueError) as exc:
            raise ValueError(f"Unsupported or corrupted image file: {exc}") from exc

    def get_disease_info(self, raw_label: str) -> Dict[str, Any]:
        """Retrieve structured disease information or a safe generic fallback."""
        if raw_label in self.disease_db:
            return self.disease_db[raw_label]
        plant, cond = parse_class_label(raw_label)
        return {
            "plant": plant,
            "condition": cond,
            "description": f"Predicted class '{plant} - {cond}' from the trained dataset.",
            "symptoms": ["Refer to agricultural extension resources for detailed symptoms."],
            "causes": "Class-specific cause details not yet added to disease_info.json.",
            "prevention": ["Maintain good crop hygiene, airflow, and balanced watering."],
            "management": ["Consult a local agricultural specialist for crop-specific guidance."],
        }

    def predict(
        self,
        image_input: Path | str | bytes | BinaryIO,
        confidence_threshold: float | None = None,
    ) -> Dict[str, Any]:
        """Run inference and return top-k predictions, confidence check, and disease info."""
        threshold = self.confidence_threshold if confidence_threshold is None else float(confidence_threshold)
        rgb_image = self.load_and_validate_image(image_input)
        tensor = self.transform(rgb_image).unsqueeze(0).to(self.device)

        with torch.no_grad():
            logits = self.model(tensor)
            probs = F.softmax(logits, dim=1)[0]

        k = min(self.top_k, len(self.class_names))
        top_probs, top_indices = torch.topk(probs, k=k)

        top_predictions = []
        for p, idx in zip(top_probs.tolist(), top_indices.tolist()):
            raw_lbl = self.class_names[idx]
            plant, cond = parse_class_label(raw_lbl)
            top_predictions.append(
                {
                    "raw_label": raw_lbl,
                    "plant": plant,
                    "condition": cond,
                    "confidence": round(float(p), 4),
                    "confidence_pct": round(float(p) * 100.0, 2),
                }
            )

        best = top_predictions[0]
        is_confident = best["confidence"] >= threshold
        warning_message = (
            None
            if is_confident
            else "Unable to confidently identify this leaf. Please upload a clearer image."
        )

        return {
            "predicted_label": best["raw_label"],
            "predicted_plant": best["plant"],
            "predicted_condition": best["condition"],
            "confidence": best["confidence"],
            "confidence_pct": best["confidence_pct"],
            "is_confident": is_confident,
            "warning_message": warning_message,
            "top_predictions": top_predictions,
            "disease_info": self.get_disease_info(best["raw_label"]),
            "rgb_image": rgb_image,
            "input_tensor": tensor,
        }
