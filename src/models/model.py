"""MobileNetV2 transfer learning model definition for PlantGuard AI."""

from __future__ import annotations

import torch.nn as nn
from torchvision import models
from torchvision.models import MobileNet_V2_Weights


def build_mobilenet_v2(num_classes: int, pretrained: bool = True, freeze_backbone: bool = True) -> nn.Module:
    """Load MobileNetV2 with ImageNet weights and replace the final classifier head."""
    weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
    model = models.mobilenet_v2(weights=weights)

    if freeze_backbone:
        for param in model.features.parameters():
            param.requires_grad = False

    in_features = model.classifier[1].in_features
    model.classifier = nn.Sequential(
        nn.Dropout(p=0.25),
        nn.Linear(in_features, num_classes),
    )
    return model


def unfreeze_top_layers(model: nn.Module, num_blocks: int = 4) -> None:
    """Unfreeze the last `num_blocks` inverted residual blocks of MobileNetV2 for fine-tuning."""
    total_blocks = len(model.features)
    for idx, block in enumerate(model.features):
        if idx >= total_blocks - num_blocks:
            for param in block.parameters():
                param.requires_grad = True
