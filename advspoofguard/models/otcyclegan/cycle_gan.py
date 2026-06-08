"""OT-CycleGAN model: M_phi (bonafide->spoof) and R_theta (spoof->bonafide)."""

from __future__ import annotations

import itertools

import torch
import torch.nn as nn

from advspoofguard.models.otcyclegan.discriminators import build_discriminator
from advspoofguard.models.otcyclegan.generators import ResnetGenerator


class OTCycleGAN(nn.Module):
    """Dual-generator CycleGAN with LS-GAN discriminators.

    Domain A: spoof (attack) images.
    Domain B: bonafide (live) images.

    G_A = R_theta: spoof -> bonafide (fake bonafide beta_theta).
    G_B = M_phi: bonafide -> spoof (fake spoof zeta_phi).
    D_A = psi: distinguishes real/fake spoof.
    D_B = phi: distinguishes real/fake bonafide.
    """

    def __init__(
        self,
        input_nc: int = 3,
        output_nc: int = 3,
        ngf: int = 64,
        ndf: int = 64,
        n_blocks: int = 9,
        n_layers_d: int = 3,
    ) -> None:
        super().__init__()
        self.G_A = ResnetGenerator(input_nc, output_nc, ngf=ngf, n_blocks=n_blocks)
        self.G_B = ResnetGenerator(output_nc, input_nc, ngf=ngf, n_blocks=n_blocks)
        self.D_A = build_discriminator(input_nc, ndf=ndf, n_layers=n_layers_d)
        self.D_B = build_discriminator(output_nc, ndf=ndf, n_layers=n_layers_d)

    def forward(self, real_a: torch.Tensor, real_b: torch.Tensor) -> dict[str, torch.Tensor]:
        fake_b = self.G_A(real_a)
        rec_a = self.G_B(fake_b)
        fake_a = self.G_B(real_b)
        rec_b = self.G_A(fake_a)
        return {
            "fake_b": fake_b,
            "rec_a": rec_a,
            "fake_a": fake_a,
            "rec_b": rec_b,
        }

    def generators(self) -> itertools.chain:
        return itertools.chain(self.G_A.parameters(), self.G_B.parameters())

    def discriminators(self) -> itertools.chain:
        return itertools.chain(self.D_A.parameters(), self.D_B.parameters())
