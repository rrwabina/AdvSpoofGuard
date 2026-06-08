"""FID and GMDM metrics for OT-CycleGAN evaluation (paper Table 2)."""

from __future__ import annotations

import numpy as np
from scipy import linalg
from torchvision.models import inception_v3, Inception_V3_Weights


def _get_inception_features(images: np.ndarray, device: str = "cpu", batch_size: int = 32) -> np.ndarray:
  """Extract Inception-v3 pool features. images: NxHxWxC uint8."""
  import torch

  model = inception_v3(weights=Inception_V3_Weights.DEFAULT, transform_input=False)
  model.fc = torch.nn.Identity()
  model.eval().to(device)
  features = []
  with torch.no_grad():
    for i in range(0, len(images), batch_size):
      batch = images[i : i + batch_size]
      tensor = torch.from_numpy(batch).permute(0, 3, 1, 2).float() / 255.0
      tensor = torch.nn.functional.interpolate(tensor, size=(299, 299), mode="bilinear", align_corners=False)
      tensor = tensor.to(device)
      feat = model(tensor)
      features.append(feat.cpu().numpy())
  return np.concatenate(features, axis=0)


def compute_fid(real_images: np.ndarray, fake_images: np.ndarray, device: str = "cpu") -> float:
  """Fréchet Inception Distance (paper Eq. FID)."""
  feat_real = _get_inception_features(real_images, device=device)
  feat_fake = _get_inception_features(fake_images, device=device)
  mu_r, sigma_r = feat_real.mean(axis=0), np.cov(feat_real, rowvar=False)
  mu_g, sigma_g = feat_fake.mean(axis=0), np.cov(feat_fake, rowvar=False)
  diff = mu_r - mu_g
  covmean, _ = linalg.sqrtm(sigma_r @ sigma_g, disp=False)
  if np.iscomplexobj(covmean):
    covmean = covmean.real
  fid = diff @ diff + np.trace(sigma_r + sigma_g - 2.0 * covmean)
  return float(fid)


def compute_gmdm(samples_a: np.ndarray, samples_b: np.ndarray) -> float:
  """Generalized Multi-dimensional Distribution Overlap Metric (official gmdm.py)."""
  flat_a = samples_a.reshape(samples_a.shape[0], -1)
  flat_b = samples_b.reshape(samples_b.shape[0], -1)
  target = flat_a.mean(axis=1)
  background = flat_b.mean(axis=1)
  nbins = round(1 + np.log2(len(background)))
  x = np.linspace(min(target.min(), background.min()), max(target.max(), background.max()), nbins)
  pdf_t, _ = np.histogram(target, bins=x, density=True)
  pdf_b, _ = np.histogram(background, bins=x, density=True)
  pdf_t = pdf_t / np.sum(pdf_t)
  pdf_b = pdf_b / np.sum(pdf_b)
  return float(np.sum(np.minimum(pdf_t, pdf_b)))
