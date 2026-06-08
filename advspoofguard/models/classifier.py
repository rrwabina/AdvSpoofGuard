"""Binary face PAD classifier C_rho(x)."""

from __future__ import annotations

import torch
import torch.nn as nn

from advspoofguard.models.backbones import build_backbone


class FacePADClassifier(nn.Module):
    """Binary classifier: 0 = bonafide (live), 1 = spoof (attack)."""

    def __init__(
        self,
        backbone: str = "mobilenet_v2",
        num_classes: int = 2,
        pretrained: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.backbone_name = backbone
        self.model = build_backbone(backbone, num_classes=num_classes, pretrained=pretrained)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logits = self.model(x)
        return self.dropout(logits)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.forward(x), dim=1)
