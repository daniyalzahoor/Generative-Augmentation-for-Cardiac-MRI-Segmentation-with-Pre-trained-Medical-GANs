"""
discriminator.py - PatchGAN discriminator for GAN training.

PatchGAN classifies overlapping image patches as real/fake, producing
a grid of predictions rather than a single scalar. This encourages
high-frequency texture realism.

Class: PatchDiscriminator
"""

import torch
import torch.nn as nn
from typing import List

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# -----------------------------------------------------------------------------
# PatchGAN Discriminator block
# -----------------------------------------------------------------------------

class DiscBlock(nn.Module):
    """Conv2d -> InstanceNorm2d -> LeakyReLU (standard PatchGAN block)."""

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 2,
        norm: bool = True,
    ):
        super().__init__()
        layers: List[nn.Module] = [
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1, bias=not norm)
        ]
        if norm:
            layers.append(nn.InstanceNorm2d(out_ch, affine=True))
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        self.block = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# -----------------------------------------------------------------------------
# PatchDiscriminator
# -----------------------------------------------------------------------------

class PatchDiscriminator(nn.Module):
    """
    70x70 PatchGAN discriminator.

    Input: (B, in_channels, H, W)
            For conditional GAN: concatenate image + condition along channel dim.
    Output: (B, 1, P, P) - patch-level real/fake scores (unnormalised).

    Channel progression: in_ch -> 64 -> 128 -> 256 -> 512 -> 1
    """

    def __init__(
        self,
        in_channels: int = 1,
        conditional: bool = False,
        cond_channels: int = 1,
        ndf: int = 64,
        n_layers: int = 3,
    ):
        """
        Args:
            in_channels:  channels of the input image (1 for grayscale MRI)
            conditional:  if True, concatenate condition (e.g. original image)
            cond_channels: channels of condition tensor
            ndf:          base number of discriminator filters
            n_layers:     number of down-sampling layers (controls receptive field)
        """
        super().__init__()
        self.conditional = conditional
        in_ch = in_channels + cond_channels if conditional else in_channels

        layers: List[nn.Module] = [
            DiscBlock(in_ch, ndf, stride=2, norm=False)  # first block: no norm
        ]
        nf = ndf
        for i in range(1, n_layers):
            nf_prev = nf
            nf = min(nf * 2, 512)
            layers.append(DiscBlock(nf_prev, nf, stride=2, norm=True))

        # One more block with stride=1
        nf_prev = nf
        nf = min(nf * 2, 512)
        layers.append(DiscBlock(nf_prev, nf, stride=1, norm=True))

        # Final conv -> single channel (no sigmoid; use BCEWithLogitsLoss)
        layers.append(
            nn.Conv2d(nf, 1, kernel_size=4, stride=1, padding=1)
        )

        self.model = nn.Sequential(*layers)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, 0.0, 0.02)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.InstanceNorm2d) and m.affine:
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(
        self, x: torch.Tensor, condition: torch.Tensor = None
    ) -> torch.Tensor:
        """
        x:         (B, C, H, W)
        condition: (B, C', H, W) - required if self.conditional=True
        Returns:   (B, 1, P, P) patch scores
        """
        if self.conditional:
            if condition is None:
                raise ValueError("condition tensor required for conditional discriminator")
            x = torch.cat([x, condition], dim=1)
        return self.model(x)


# -----------------------------------------------------------------------------
# GAN losses
# -----------------------------------------------------------------------------

class GANLoss(nn.Module):
    """
    Standard GAN adversarial loss (supports vanilla / lsgan / wgan).
    """

    def __init__(self, mode: str = "lsgan"):
        super().__init__()
        self.mode = mode
        if mode == "lsgan":
            self.loss_fn = nn.MSELoss()
            self.real_label = 1.0
            self.fake_label = 0.0
        elif mode == "vanilla":
            self.loss_fn = nn.BCEWithLogitsLoss()
            self.real_label = 1.0
            self.fake_label = 0.0
        elif mode == "wgan":
            self.loss_fn = None
        else:
            raise ValueError(f"Unknown GAN mode: {mode}")

    def _target(self, pred: torch.Tensor, is_real: bool) -> torch.Tensor:
        val = self.real_label if is_real else self.fake_label
        return torch.full_like(pred, val)

    def discriminator_loss(
        self, real_pred: torch.Tensor, fake_pred: torch.Tensor
    ) -> torch.Tensor:
        if self.mode == "wgan":
            return fake_pred.mean() - real_pred.mean()
        loss_real = self.loss_fn(real_pred, self._target(real_pred, True))
        loss_fake = self.loss_fn(fake_pred, self._target(fake_pred, False))
        return (loss_real + loss_fake) * 0.5

    def generator_loss(self, fake_pred: torch.Tensor) -> torch.Tensor:
        if self.mode == "wgan":
            return -fake_pred.mean()
        return self.loss_fn(fake_pred, self._target(fake_pred, True))


if __name__ == "__main__":
    device = config.DEVICE
    disc = PatchDiscriminator(in_channels=1, conditional=False).to(device)
    x = torch.randn(2, 1, 256, 256, device=device)
    out = disc(x)
    print(f"Input: {x.shape}")
    print(f"Discriminator output (patch scores): {out.shape}")
    total_params = sum(p.numel() for p in disc.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")

    gan_loss = GANLoss(mode="lsgan")
    fake_x = torch.randn_like(x)
    real_pred = disc(x)
    fake_pred = disc(fake_x)
    d_loss = gan_loss.discriminator_loss(real_pred, fake_pred)
    g_loss = gan_loss.generator_loss(fake_pred)
    print(f"D loss: {d_loss.item():.4f}  G loss: {g_loss.item():.4f}")