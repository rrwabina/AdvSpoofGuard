"""Configurable image backbones for face PAD classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


SUPPORTED_BACKBONES = (
    "mobilenet_v2",
    "resnet18",
    "resnet50",
    "efficientnet_b0",
    "vit_b_16",
)


def build_backbone(
    name: str,
    num_classes: int = 2,
    pretrained: bool = True,
) -> nn.Module:
    name = name.lower()
    if name not in SUPPORTED_BACKBONES:
        raise ValueError(f"Unsupported backbone '{name}'. Choose from {SUPPORTED_BACKBONES}")

    if name == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier[1] = nn.Linear(in_features, num_classes)
        return model

    if name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "resnet50":
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet50(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
        return model

    if name == "vit_b_16":
        weights = models.ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.vit_b_16(weights=weights)
        model.heads.head = nn.Linear(model.heads.head.in_features, num_classes)
        return model

    raise RuntimeError(f"Unhandled backbone: {name}")
