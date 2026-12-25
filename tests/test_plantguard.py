"""Unit and integration tests for PlantGuard AI."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.explainability.gradcam import MobileNetGradCAM
from src.inference.predict import PlantDiseasePredictor, parse_class_label


def test_parse_class_label():
    plant, cond = parse_class_label("Tomato___Early_blight")
    assert plant == "Tomato"
    assert cond == "Early Blight"


def test_predictor_valid_and_invalid_inputs():
    predictor = PlantDiseasePredictor()

    # Corrupted bytes must raise ValueError
    with pytest.raises(ValueError):
        predictor.predict(b"not-an-image")

    # Valid synthetic image returns top-3 predictions and Grad-CAM overlay
    arr = np.full((224, 224, 3), 120, dtype=np.uint8)
    buf = BytesIO()
    Image.fromarray(arr).save(buf, format="JPEG")
    res = predictor.predict(buf.getvalue(), confidence_threshold=0.99)

    assert len(res["top_predictions"]) == 3
    assert 0.0 <= res["confidence"] <= 1.0
    assert res["is_confident"] is False
    assert "Unable to confidently identify" in res["warning_message"]

    cam = MobileNetGradCAM(predictor.model)
    try:
        heatmap, overlay = cam.generate(res["input_tensor"], res["rgb_image"])
        assert heatmap.shape == (224, 224, 3)
        assert overlay.shape == (224, 224, 3)
    finally:
        cam.close()
