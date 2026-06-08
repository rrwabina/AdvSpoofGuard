"""Face PAD classifier training loop."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.optim as optim
from tqdm import tqdm

from advspoofguard.data.datasets import build_classifier_dataloaders
from advspoofguard.losses.classification import PADClassificationLoss
from advspoofguard.metrics.pad_metrics import compute_pad_metrics
from advspoofguard.models.classifier import FacePADClassifier
from advspoofguard.utils.checkpoint import load_checkpoint, save_checkpoint
from advspoofguard.utils.logging import MetricLogger
from advspoofguard.utils.seed import set_seed


class ClassifierTrainer:
  def __init__(self, cfg: dict) -> None:
    self.cfg = cfg
    set_seed(cfg.get("seed", 42))
    self.device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    self.output_dir = Path(cfg["output_dir"])
    self.output_dir.mkdir(parents=True, exist_ok=True)
    self.logger = MetricLogger(self.output_dir / "logs")

    model_cfg = cfg["model"]
    self.model = FacePADClassifier(
      backbone=model_cfg.get("backbone", "mobilenet_v2"),
      num_classes=model_cfg.get("num_classes", 2),
      pretrained=model_cfg.get("pretrained", True),
      dropout=model_cfg.get("dropout", 0.0),
    ).to(self.device)

    train_cfg = cfg["training"]
    self.optimizer = optim.Adam(self.model.parameters(), lr=train_cfg.get("lr", 0.001))
    self.criterion = PADClassificationLoss(label_smoothing=train_cfg.get("label_smoothing", 0.0))
    self.epochs = train_cfg.get("epochs", 50)
    self.patience = train_cfg.get("early_stopping_patience", 5)
    self.adversarial = cfg.get("adversarial_training", False)

    self.train_loader, self.val_loader = build_classifier_dataloaders(cfg, adversarial=self.adversarial)

  def _run_epoch(self, loader, train: bool) -> tuple[float, float, dict]:
    self.model.train(train)
    total_loss = 0.0
    all_scores: list[float] = []
    all_labels: list[int] = []

    context = torch.enable_grad() if train else torch.no_grad()
    with context:
      for images, labels in tqdm(loader, leave=False, desc="train" if train else "val"):
        images = images.to(self.device)
        labels = labels.to(self.device)

        if train:
          self.optimizer.zero_grad()
          logits = self.model(images)
          loss = self.criterion(logits, labels)
          loss.backward()
          self.optimizer.step()
        else:
          logits = self.model(images)
          loss = self.criterion(logits, labels)

        total_loss += loss.item() * images.size(0)
        probs = torch.softmax(logits, dim=1)[:, 1]
        all_scores.extend(probs.detach().cpu().numpy().tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / len(loader.dataset)
    metrics = compute_pad_metrics(np.array(all_scores), np.array(all_labels))
    return avg_loss, metrics.accuracy * 100.0, {
      "loss": avg_loss,
      "accuracy": metrics.accuracy,
      "apcer": metrics.apcer,
      "bpcer": metrics.bpcer,
      "acer": metrics.acer,
      "hter": metrics.hter,
      "eer": metrics.eer,
      "auc": metrics.auc,
    }

  def train(self) -> FacePADClassifier:
    best_loss = float("inf")
    patience_counter = 0
    best_path = self.output_dir / "best_model.pth"

    for epoch in range(1, self.epochs + 1):
      train_loss, train_acc, train_metrics = self._run_epoch(self.train_loader, train=True)
      val_loss, val_acc, val_metrics = self._run_epoch(self.val_loader, train=False)

      self.logger.log("train", epoch, train_metrics)
      self.logger.log("val", epoch, val_metrics)

      print(
        f"Epoch {epoch}/{self.epochs} | "
        f"train_loss={train_loss:.4f} acc={train_acc:.2f}% | "
        f"val_loss={val_loss:.4f} acc={val_acc:.2f}% | "
        f"ACER={val_metrics['acer']:.4f} EER={val_metrics['eer']:.4f} AUC={val_metrics['auc']:.4f}"
      )

      if val_loss < best_loss:
        best_loss = val_loss
        patience_counter = 0
        save_checkpoint(best_path, self.model, self.optimizer, epoch=epoch, metrics=val_metrics)
      else:
        patience_counter += 1
        if patience_counter >= self.patience:
          print(f"Early stopping at epoch {epoch}")
          break

    if best_path.exists():
      load_checkpoint(best_path, self.model, self.optimizer, map_location=self.device)
    return self.model
