"""Evaluation utilities for face PAD."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader
from tqdm import tqdm

from advspoofguard.data.datasets import ImageFaceDataset, VideoFaceDataset, LABEL_BONAFIDE, LABEL_SPOOF
from advspoofguard.metrics.pad_metrics import attack_success_rate, compute_pad_metrics
from advspoofguard.models.classifier import FacePADClassifier
from advspoofguard.utils.checkpoint import load_checkpoint
from torchvision import transforms


class ClassifierEvaluator:
  def __init__(self, cfg: dict, checkpoint_path: str | Path) -> None:
    self.cfg = cfg
    self.device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    model_cfg = cfg["model"]
    self.model = FacePADClassifier(
      backbone=model_cfg.get("backbone", "mobilenet_v2"),
      num_classes=model_cfg.get("num_classes", 2),
      pretrained=False,
    ).to(self.device)
    payload = load_checkpoint(checkpoint_path, self.model, map_location=self.device)
    self.threshold = payload.get("metrics", {}).get("threshold")

  def _build_loader(self, paths: list[str], label: int) -> DataLoader:
    data_cfg = self.cfg["data"]
    image_size = data_cfg.get("image_size", 256)
    transform = transforms.Compose([transforms.Resize((image_size, image_size)), transforms.ToTensor()])
    datasets = []
    for path in paths:
      p = Path(path)
      if not p.exists():
        continue
      if any(p.rglob(f"*{ext}") for ext in (".mov", ".avi", ".mp4")):
        datasets.append(VideoFaceDataset(p, label=label, image_size=image_size, transform=transform))
      else:
        datasets.append(ImageFaceDataset(p, label=label, image_size=image_size, transform=transform))
    return DataLoader(ConcatDataset(datasets), batch_size=64, shuffle=False)

  @torch.no_grad()
  def evaluate_paths(self, real_paths: list[str], attack_paths: list[str]) -> dict:
    loaders = [
      self._build_loader(real_paths, LABEL_BONAFIDE),
      self._build_loader(attack_paths, LABEL_SPOOF),
    ]
    scores, labels = [], []
    self.model.eval()
    for loader in loaders:
      for images, lbls in tqdm(loader, leave=False):
        images = images.to(self.device)
        probs = torch.softmax(self.model(images), dim=1)[:, 1]
        scores.extend(probs.cpu().numpy().tolist())
        labels.extend(lbls.numpy().tolist())

    metrics = compute_pad_metrics(np.array(scores), np.array(labels), threshold=self.threshold)
    return {
      "apcer": metrics.apcer,
      "bpcer": metrics.bpcer,
      "acer": metrics.acer,
      "hter": metrics.hter,
      "eer": metrics.eer,
      "auc": metrics.auc,
      "accuracy": metrics.accuracy,
      "threshold": metrics.threshold,
    }

  @torch.no_grad()
  def evaluate_fake_bonafide_asr(self, fake_bonafide_paths: list[str]) -> float:
    loader = self._build_loader(fake_bonafide_paths, LABEL_BONAFIDE)
    scores = []
    self.model.eval()
    for images, _ in tqdm(loader, leave=False):
      images = images.to(self.device)
      probs = torch.softmax(self.model(images), dim=1)[:, 1]
      scores.extend(probs.cpu().numpy().tolist())
    threshold = self.threshold if self.threshold is not None else 0.5
    return attack_success_rate(np.array(scores), threshold)
