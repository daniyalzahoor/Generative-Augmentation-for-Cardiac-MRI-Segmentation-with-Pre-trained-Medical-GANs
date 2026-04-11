"""
vae.py - Variational Autoencoder for cardiac MRI generation.

Architecture:
  Encoder: Conv2d stack (1->32->64->128) + FC -> (mu, logvar) of dim latent_dim
  Decoder: FC -> ConvTranspose2d stack -> reconstructed image [1, H, W]

Class: CardiacVAE
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# -----------------------------------------------------------------------------
# Building blocks
# -----------------------------------------------------------------------------

class ConvBlock(nn.Module):
    """Conv2d -> BatchNorm -> LeakyReLU"""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=4, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class ConvTransposeBlock(nn.Module):
    """ConvTranspose2d -> BatchNorm -> ReLU"""
    def __init__(self, in_ch: int, out_ch: int, stride: int = 2, output_padding: int = 0):
        super().__init__()
        self.block = nn.Sequential(
            nn.ConvTranspose2d(
                in_ch, out_ch, kernel_size=4, stride=stride,
                padding=1, output_padding=output_padding, bias=False
            ),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# -----------------------------------------------------------------------------
# Encoder
# -----------------------------------------------------------------------------

class VAEEncoder(nn.Module):
    """
    Convolutional encoder: 1 -> 32 -> 64 -> 128 channels
    Input:  (B, 1, 256, 256)
    Output: mu (B, latent_dim), logvar (B, latent_dim)
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = config.VAE_BASE_CHANNELS,
        latent_dim: int = config.VAE_LATENT_DIM,
        image_size: int = config.IMAGE_SIZE,
    ):
        super().__init__()
        self.conv1 = ConvBlock(in_channels, base_channels)          # /2 -> 128
        self.conv2 = ConvBlock(base_channels, base_channels * 2)    # /2 -> 64
        self.conv3 = ConvBlock(base_channels * 2, base_channels * 4) # /2 -> 32

        # After 3 stride-2 convolutions: spatial size = image_size / 8
        spatial = image_size // 8
        self.flat_dim = base_channels * 4 * spatial * spatial

        self.fc_mu = nn.Linear(self.flat_dim, latent_dim)
        self.fc_logvar = nn.Linear(self.flat_dim, latent_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.view(x.size(0), -1)
        mu = self.fc_mu(x)
        logvar = self.fc_logvar(x)
        return mu, logvar


# -----------------------------------------------------------------------------
# Decoder
# -----------------------------------------------------------------------------

class VAEDecoder(nn.Module):
    """
    Fully-connected projection + ConvTranspose2d stack.
    Input:  (B, latent_dim)
    Output: (B, 1, 256, 256)
    """

    def __init__(
        self,
        latent_dim: int = config.VAE_LATENT_DIM,
        base_channels: int = config.VAE_BASE_CHANNELS,
        out_channels: int = 1,
        image_size: int = config.IMAGE_SIZE,
    ):
        super().__init__()
        self.spatial = image_size // 8
        self.base_ch = base_channels
        flat_dim = base_channels * 4 * self.spatial * self.spatial

        self.fc = nn.Sequential(
            nn.Linear(latent_dim, flat_dim),
            nn.ReLU(inplace=True),
        )

        self.deconv1 = ConvTransposeBlock(base_channels * 4, base_channels * 2)  # x2 -> 64
        self.deconv2 = ConvTransposeBlock(base_channels * 2, base_channels)       # x2 -> 128
        self.deconv3 = nn.ConvTranspose2d(
            base_channels, out_channels, kernel_size=4, stride=2, padding=1
        )  # x2 -> 256

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(x.size(0), self.base_ch * 4, self.spatial, self.spatial)
        x = self.deconv1(x)
        x = self.deconv2(x)
        x = self.deconv3(x)
        return torch.tanh(x)   # output in [-1, 1]


# -----------------------------------------------------------------------------
# CardiacVAE
# -----------------------------------------------------------------------------

class CardiacVAE(nn.Module):
    """
    Complete Variational Autoencoder for cardiac MRI generation.

    Architecture:
      Encoder: Conv2d (1->32->64->128) + FC -> (mu [64], logvar [64])
      Decoder: FC + ConvTranspose2d (128->64->32->1)
      Reparameterisation trick: z = mu + eps * exp(0.5 * logvar)

    Usage:
        vae = CardiacVAE()
        recon, mu, logvar = vae(x)       # forward pass
        z = vae.reparameterise(mu, logvar)
        img = vae.decode(z)
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_channels: int = config.VAE_BASE_CHANNELS,
        latent_dim: int = config.VAE_LATENT_DIM,
        image_size: int = config.IMAGE_SIZE,
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.encoder = VAEEncoder(in_channels, base_channels, latent_dim, image_size)
        self.decoder = VAEDecoder(latent_dim, base_channels, in_channels, image_size)

    # ------------------------------------------------------------------
    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (mu, logvar)."""
        return self.encoder(x)

    def reparameterise(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """Reparameterisation trick: z = mu + epsilon * std."""
        if self.training:
            std = torch.exp(0.5 * logvar)
            eps = torch.randn_like(std)
            return mu + eps * std
        return mu  # deterministic at test time

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latent vector to image."""
        return self.decoder(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Full forward pass.
        Returns: (reconstruction, mu, logvar)
        """
        mu, logvar = self.encode(x)
        z = self.reparameterise(mu, logvar)
        recon = self.decode(z)
        return recon, mu, logvar

    def sample(self, n: int = 1, device: str = config.DEVICE) -> torch.Tensor:
        """Sample n images from prior N(0, I)."""
        z = torch.randn(n, self.latent_dim, device=device)
        with torch.no_grad():
            return self.decode(z)


# -----------------------------------------------------------------------------
# VAE Loss
# -----------------------------------------------------------------------------

def vae_loss(
    recon: torch.Tensor,
    target: torch.Tensor,
    mu: torch.Tensor,
    logvar: torch.Tensor,
    kl_weight: float = config.VAE_KL_WEIGHT,
    recon_weight: float = config.VAE_RECON_WEIGHT,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    VAE ELBO loss.
    recon_loss = MSE(recon, target)
    kl_loss    = -0.5 * sum(1 + logvar - mu^2 - exp(logvar))
    total      = recon_weight * recon_loss + kl_weight * kl_loss
    Returns: (total_loss, recon_loss, kl_loss)
    """
    recon_loss = F.mse_loss(recon, target, reduction="mean")
    # KL divergence vs N(0, I)
    kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
    total = recon_weight * recon_loss + kl_weight * kl_loss
    return total, recon_loss, kl_loss


if __name__ == "__main__":
    # Quick smoke test
    device = config.DEVICE
    vae = CardiacVAE().to(device)
    x = torch.randn(2, 1, 256, 256, device=device)
    recon, mu, logvar = vae(x)
    loss, r, kl = vae_loss(recon, x, mu, logvar)
    print(f"Input: {x.shape}")
    print(f"Recon: {recon.shape}")
    print(f"mu: {mu.shape}, logvar: {logvar.shape}")
    print(f"Loss: {loss.item():.4f} (recon={r.item():.4f}, kl={kl.item():.4f})")
    total_params = sum(p.numel() for p in vae.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")