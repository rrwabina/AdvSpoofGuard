"""OT-CycleGAN losses (paper Eq. 8-10).

l_CycleGAN = gamma * l_cycle + l_Disc
Discriminator term uses LS-GAN (Least Squares GAN) per paper Sec. 3.2.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LSGANLoss(nn.Module):
  def __init__(self, target_real: float = 1.0, target_fake: float = 0.0) -> None:
    super().__init__()
    self.register_buffer("real_label", torch.tensor(target_real))
    self.register_buffer("fake_label", torch.tensor(target_fake))
    self.loss = nn.MSELoss()

  def get_target_tensor(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
    target = self.real_label if target_is_real else self.fake_label
    return target.expand_as(prediction)

  def __call__(self, prediction: torch.Tensor, target_is_real: bool) -> torch.Tensor:
    target = self.get_target_tensor(prediction, target_is_real)
    return self.loss(prediction, target)


class OTCycleGANLoss:
  def __init__(self, gamma: float = 10.0) -> None:
    self.gamma = gamma
    self.gan_loss = LSGANLoss()
    self.cycle_loss = nn.L1Loss()

  def discriminator_loss(
    self,
    D: nn.Module,
    real: torch.Tensor,
    fake: torch.Tensor,
  ) -> torch.Tensor:
    pred_real = D(real)
    loss_real = self.gan_loss(pred_real, True)
    pred_fake = D(fake.detach())
    loss_fake = self.gan_loss(pred_fake, False)
    return 0.5 * (loss_real + loss_fake)

  def generator_gan_loss(self, D: nn.Module, fake: torch.Tensor) -> torch.Tensor:
    pred_fake = D(fake)
    return self.gan_loss(pred_fake, True)

  def cycle_consistency_loss(
    self,
    real: torch.Tensor,
    reconstructed: torch.Tensor,
  ) -> torch.Tensor:
    return self.cycle_loss(reconstructed, real)

  def generator_loss(
    self,
    model_outputs: dict[str, torch.Tensor],
    D_A: nn.Module,
    D_B: nn.Module,
    real_a: torch.Tensor,
    real_b: torch.Tensor,
  ) -> dict[str, torch.Tensor]:
    fake_b = model_outputs["fake_b"]
    rec_a = model_outputs["rec_a"]
    fake_a = model_outputs["fake_a"]
    rec_b = model_outputs["rec_b"]

    loss_g_a = self.generator_gan_loss(D_B, fake_b)
    loss_g_b = self.generator_gan_loss(D_A, fake_a)
    loss_cycle_a = self.cycle_consistency_loss(real_a, rec_a)
    loss_cycle_b = self.cycle_consistency_loss(real_b, rec_b)
    loss_cycle = (loss_cycle_a + loss_cycle_b) * self.gamma
    loss_g = loss_g_a + loss_g_b + loss_cycle

    return {
      "loss_g": loss_g,
      "loss_g_a": loss_g_a,
      "loss_g_b": loss_g_b,
      "loss_cycle": loss_cycle,
      "loss_cycle_a": loss_cycle_a,
      "loss_cycle_b": loss_cycle_b,
    }
