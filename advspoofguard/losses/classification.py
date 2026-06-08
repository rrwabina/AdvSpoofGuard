"""Classification losses for face PAD."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class PADClassificationLoss(nn.Module):
  def __init__(self, label_smoothing: float = 0.0) -> None:
    super().__init__()
    self.criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)

  def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    return self.criterion(logits, labels)


class FocalLoss(nn.Module):
  """Optional auxiliary loss; not used in the paper but available for ablations."""

  def __init__(self, gamma: float = 2.0, alpha: float | None = None) -> None:
    super().__init__()
    self.gamma = gamma
    self.alpha = alpha

  def forward(self, logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits, labels, reduction="none")
    pt = torch.exp(-ce)
    loss = (1 - pt) ** self.gamma * ce
    if self.alpha is not None:
      loss = self.alpha * loss
    return loss.mean()
