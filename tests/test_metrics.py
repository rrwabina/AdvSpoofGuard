"""Unit tests for PAD metrics."""

import numpy as np

from advspoofguard.metrics.pad_metrics import compute_pad_metrics, attack_success_rate


def test_perfect_classifier():
  scores = np.array([0.0, 0.0, 1.0, 1.0])
  labels = np.array([0, 0, 1, 1])
  m = compute_pad_metrics(scores, labels, threshold=0.5)
  assert m.apcer == 0.0
  assert m.bpcer == 0.0
  assert m.acer == 0.0
  assert m.auc == 1.0


def test_asr():
  scores = np.array([0.1, 0.2, 0.8])
  assert attack_success_rate(scores, threshold=0.5) == 2 / 3
