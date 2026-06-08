"""OT-CycleGAN training loop (paper Sec. 4.2)."""

from __future__ import annotations

from pathlib import Path

import torch
import torch.optim as optim
from tqdm import tqdm

from advspoofguard.data.datasets import build_cyclegan_dataloader
from advspoofguard.losses.otcyclegan import OTCycleGANLoss
from advspoofguard.models.otcyclegan.cycle_gan import OTCycleGAN
from advspoofguard.utils.checkpoint import save_checkpoint
from advspoofguard.utils.logging import MetricLogger
from advspoofguard.utils.seed import set_seed


class OTCycleGANTrainer:
  def __init__(self, cfg: dict) -> None:
    self.cfg = cfg
    set_seed(cfg.get("seed", 42))
    self.device = torch.device(cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu"))
    self.output_dir = Path(cfg["output_dir"])
    self.output_dir.mkdir(parents=True, exist_ok=True)
    self.logger = MetricLogger(self.output_dir / "logs")

    model_cfg = cfg["model"]
    self.model = OTCycleGAN(
      input_nc=model_cfg.get("input_nc", 3),
      output_nc=model_cfg.get("output_nc", 3),
      ngf=model_cfg.get("ngf", 64),
      ndf=model_cfg.get("ndf", 64),
      n_blocks=model_cfg.get("n_blocks", 9),
      n_layers_d=model_cfg.get("n_layers_d", 3),
    ).to(self.device)

    train_cfg = cfg["training"]
    self.gamma = train_cfg.get("gamma", 10.0)
    self.loss_fn = OTCycleGANLoss(gamma=self.gamma)
    self.lr = train_cfg.get("lr", 0.0002)
    self.beta1 = train_cfg.get("beta1", 0.5)
    self.epochs = train_cfg.get("epochs", 200)
    self.lr_decay_start = train_cfg.get("lr_decay_start", 100)
    self.lr_decay_epochs = train_cfg.get("lr_decay_epochs", 100)

    self.optimizer_g = optim.Adam(self.model.generators(), lr=self.lr, betas=(self.beta1, 0.999))
    self.optimizer_d = optim.Adam(self.model.discriminators(), lr=self.lr, betas=(self.beta1, 0.999))
    self.train_loader = build_cyclegan_dataloader(cfg)

  def _update_lr(self, epoch: int) -> None:
    if epoch <= self.lr_decay_start:
      return
    decay_epoch = epoch - self.lr_decay_start
    if decay_epoch > self.lr_decay_epochs:
      lr = 0.0
    else:
      lr = self.lr * (1.0 - decay_epoch / self.lr_decay_epochs)
    for opt in (self.optimizer_g, self.optimizer_d):
      for param_group in opt.param_groups:
        param_group["lr"] = lr

  def train(self) -> OTCycleGAN:
    for epoch in range(1, self.epochs + 1):
      self._update_lr(epoch)
      metrics = self._run_epoch(epoch)
      self.logger.log("train", epoch, metrics)
      print(
        f"Epoch {epoch}/{self.epochs} | "
        f"loss_g={metrics['loss_g']:.4f} loss_d={metrics['loss_d']:.4f} "
        f"cycle={metrics['loss_cycle']:.4f}"
      )
      if epoch % self.cfg["training"].get("save_every", 10) == 0 or epoch == self.epochs:
        self._save(epoch, metrics)

    return self.model

  def _run_epoch(self, epoch: int) -> dict[str, float]:
    self.model.train()
    totals = {"loss_g": 0.0, "loss_d": 0.0, "loss_cycle": 0.0}
    n_batches = 0

    for batch in tqdm(self.train_loader, leave=False, desc=f"otcyclegan e{epoch}"):
      real_a = batch["A"].to(self.device)
      real_b = batch["B"].to(self.device)

      outputs = self.model(real_a, real_b)

      self.optimizer_d.zero_grad()
      loss_d_a = self.loss_fn.discriminator_loss(self.model.D_A, real_a, outputs["fake_a"])
      loss_d_b = self.loss_fn.discriminator_loss(self.model.D_B, real_b, outputs["fake_b"])
      loss_d = 0.5 * (loss_d_a + loss_d_b)
      loss_d.backward()
      self.optimizer_d.step()

      self.optimizer_g.zero_grad()
      gen_losses = self.loss_fn.generator_loss(outputs, self.model.D_A, self.model.D_B, real_a, real_b)
      gen_losses["loss_g"].backward()
      self.optimizer_g.step()

      totals["loss_g"] += gen_losses["loss_g"].item()
      totals["loss_d"] += loss_d.item()
      totals["loss_cycle"] += gen_losses["loss_cycle"].item()
      n_batches += 1

    return {k: v / max(n_batches, 1) for k, v in totals.items()}

  def _save(self, epoch: int, metrics: dict) -> None:
    path = self.output_dir / f"otcyclegan_epoch_{epoch}.pth"
    save_checkpoint(
      path,
      self.model,
      extra={
        "epoch": epoch,
        "metrics": metrics,
        "G_A": self.model.G_A.state_dict(),
        "G_B": self.model.G_B.state_dict(),
        "D_A": self.model.D_A.state_dict(),
        "D_B": self.model.D_B.state_dict(),
      },
    )
    torch.save(self.model.G_A.state_dict(), self.output_dir / "latest_net_G_A.pth")
    torch.save(self.model.G_B.state_dict(), self.output_dir / "latest_net_G_B.pth")
