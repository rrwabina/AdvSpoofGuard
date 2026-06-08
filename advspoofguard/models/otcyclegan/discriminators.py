"""PatchGAN discriminators (70x70 receptive field) with LS-GAN heads.

Paper Sec. 3.3.1 and 3.2: Kantorovich potentials phi, psi implemented as
PatchGAN discriminators with Least-Squares GAN objective.
"""

from __future__ import annotations

import functools

import torch
import torch.nn as nn

from advspoofguard.models.otcyclegan.blocks import get_norm_layer


class NLayerDiscriminator(nn.Module):
    """PatchGAN discriminator (n_layers=3 -> 70x70 receptive field)."""

    def __init__(
        self,
        input_nc: int = 3,
        ndf: int = 64,
        n_layers: int = 3,
        norm_type: str = "instance",
    ) -> None:
        super().__init__()
        norm_layer = get_norm_layer(norm_type)
        kw = 4
        padw = 1
        sequence: list[nn.Module] = [
            nn.Conv2d(input_nc, ndf, kernel_size=kw, stride=2, padding=padw),
            nn.LeakyReLU(0.2, True),
        ]
        nf_mult = 1
        for n in range(1, n_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2**n, 8)
            sequence += [
                nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=2, padding=padw, bias=False),
                norm_layer(ndf * nf_mult),
                nn.LeakyReLU(0.2, True),
            ]
        nf_mult_prev = nf_mult
        nf_mult = min(2**n_layers, 8)
        sequence += [
            nn.Conv2d(ndf * nf_mult_prev, ndf * nf_mult, kernel_size=kw, stride=1, padding=padw, bias=False),
            norm_layer(ndf * nf_mult),
            nn.LeakyReLU(0.2, True),
        ]
        sequence += [nn.Conv2d(ndf * nf_mult, 1, kernel_size=kw, stride=1, padding=padw)]
        self.model = nn.Sequential(*sequence)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


def build_discriminator(input_nc: int = 3, ndf: int = 64, n_layers: int = 3) -> nn.Module:
    return NLayerDiscriminator(input_nc=input_nc, ndf=ndf, n_layers=n_layers)
