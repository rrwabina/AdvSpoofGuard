"""ISO/IEC 30107-3 PAD metrics and related evaluation scores."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import auc, roc_curve


@dataclass
class PADMetrics:
  apcer: float
  bpcer: float
  acer: float
  hter: float
  eer: float
  auc: float
  threshold: float
  accuracy: float


def _rates_at_threshold(scores: np.ndarray, labels: np.ndarray, threshold: float) -> tuple[float, float, float]:
  """Compute APCER, BPCER, ACER at a fixed threshold.

  Convention (paper / official repo):
    label 0 = bonafide (live), label 1 = spoof (attack)
    score = P(spoof); higher score => predicted attack
  """
  preds = (scores >= threshold).astype(int)
  tp = np.sum((preds == 1) & (labels == 1))
  tn = np.sum((preds == 0) & (labels == 0))
  fp = np.sum((preds == 1) & (labels == 0))
  fn = np.sum((preds == 0) & (labels == 1))

  apcer = fn / (tp + fn) if (tp + fn) > 0 else 0.0
  bpcer = fp / (fp + tn) if (fp + tn) > 0 else 0.0
  acer = (apcer + bpcer) / 2.0
  accuracy = (tp + tn) / len(labels) if len(labels) > 0 else 0.0
  return apcer, bpcer, acer, accuracy


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
  """Equal Error Rate and corresponding threshold."""
  fpr, tpr, thresholds = roc_curve(labels, scores, pos_label=1)
  fnr = 1 - tpr
  idx = np.nanargmin(np.abs(fpr - fnr))
  eer = float((fpr[idx] + fnr[idx]) / 2.0)
  threshold = float(thresholds[idx]) if idx < len(thresholds) else 0.5
  return eer, threshold


def compute_pad_metrics(
  scores: np.ndarray,
  labels: np.ndarray,
  threshold: float | None = None,
) -> PADMetrics:
  scores = np.asarray(scores, dtype=np.float64)
  labels = np.asarray(labels, dtype=np.int64)

  eer, eer_threshold = compute_eer(scores, labels)
  if threshold is None:
    threshold = eer_threshold

  apcer, bpcer, acer, accuracy = _rates_at_threshold(scores, labels, threshold)

  fpr, tpr, _ = roc_curve(labels, scores, pos_label=1)
  roc_auc = float(auc(fpr, tpr)) if len(fpr) > 1 else 0.0

  far = bpcer
  frr = apcer
  hter = (far + frr) / 2.0

  return PADMetrics(
    apcer=float(apcer),
    bpcer=float(bpcer),
    acer=float(acer),
    hter=float(hter),
    eer=eer,
    auc=roc_auc,
    threshold=float(threshold),
    accuracy=float(accuracy),
  )


def attack_success_rate(scores: np.ndarray, threshold: float) -> float:
  """ASR: fraction of fake bonafide samples classified as bonafide (score < threshold)."""
  return float(np.mean(scores < threshold))
