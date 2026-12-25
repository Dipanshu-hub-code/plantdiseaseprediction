"""Grad-CAM visual explanation module for MobileNetV2."""

from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class MobileNetGradCAM:
    """Computes approximate Grad-CAM heatmaps on MobileNetV2's final feature block."""

    def __init__(self, model: nn.Module) -> None:
        self.model = model
        self.target_layer = model.features[-1]
        self.activations: torch.Tensor | None = None
        self.gradients: torch.Tensor | None = None

        self._fwd_hook = self.target_layer.register_forward_hook(self._save_activation)
        self._bwd_hook = self.target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, _module: nn.Module, _inp: tuple, output: torch.Tensor) -> None:
        self.activations = output.detach()

    def _save_gradient(self, _module: nn.Module, _grad_inp: tuple, grad_out: tuple) -> None:
        self.gradients = grad_out[0].detach()

    def generate(
        self,
        input_tensor: torch.Tensor,
        original_rgb: Image.Image,
        target_class_idx: int | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return (heatmap_rgb, overlay_rgb) as uint8 NumPy arrays."""
        self.model.zero_grad()
        output = self.model(input_tensor)
        if target_class_idx is None:
            target_class_idx = int(output.argmax(dim=1).item())

        score = output[0, target_class_idx]
        score.backward()

        assert self.activations is not None and self.gradients is not None
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)
        cam = F.interpolate(cam, size=(original_rgb.height, original_rgb.width), mode="bilinear", align_corners=False)
        cam_np = cam.squeeze().cpu().numpy()

        cam_min, cam_max = float(cam_np.min()), float(cam_np.max())
        if cam_max - cam_min > 1e-8:
            cam_np = (cam_np - cam_min) / (cam_max - cam_min)
        else:
            cam_np = np.zeros_like(cam_np)

        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_np), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

        orig_np = np.array(original_rgb, dtype=np.uint8)
        overlay_rgb = np.uint8(0.58 * orig_np + 0.42 * heatmap_rgb)
        return heatmap_rgb, overlay_rgb

    def close(self) -> None:
        self._fwd_hook.remove()
        self._bwd_hook.remove()
