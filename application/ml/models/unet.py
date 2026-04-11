"""
unet.py - Standard U-Net for cardiac MRI segmentation.

Architecture:
  - Input: 1 channel greyscale MRI
  - Output: 4 class probability maps (background, RV, myocardium, LV)
  - 4-level encoder / decoder with skip connections
  - Double-conv blocks (Conv2d -> BN -> ReLU) x 2 at each level

Class: CardiacUNet
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# -----------------------------------------------------------------------------
# Double Convolution Block
# -----------------------------------------------------------------------------

class DoubleConv(nn.Module):
    """(Conv2d -> BN -> ReLU) x 2"""

    def __init__(self, in_ch: int, out_ch: int, mid_ch: int = None):
        super().__init__()
        if mid_ch is None:
            mid_ch = out_ch
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, mid_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(mid_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


# -----------------------------------------------------------------------------
# Encoder block
# -----------------------------------------------------------------------------

class EncoderBlock(nn.Module):
    """MaxPool2d(2) -> DoubleConv"""

    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_ch, out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(self.pool(x))


# -----------------------------------------------------------------------------
# Decoder block
# -----------------------------------------------------------------------------

class DecoderBlock(nn.Module):
    """ConvTranspose2d(up) -> concat skip -> DoubleConv"""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int, bilinear: bool = True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_ch + skip_ch, out_ch, mid_ch=(in_ch + skip_ch) // 2)
        else:
            self.up = nn.ConvTranspose2d(in_ch, in_ch // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_ch // 2 + skip_ch, out_ch)
        self.bilinear = bilinear

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Pad if spatial sizes differ (can happen with odd dims)
        if x.shape != skip.shape:
            diff_h = skip.shape[2] - x.shape[2]
            diff_w = skip.shape[3] - x.shape[3]
            x = F.pad(x, [diff_w // 2, diff_w - diff_w // 2,
                          diff_h // 2, diff_h - diff_h // 2])
        x = torch.cat([skip, x], dim=1)
        return self.conv(x)


# -----------------------------------------------------------------------------
# CardiacUNet
# -----------------------------------------------------------------------------

class CardiacUNet(nn.Module):
    """
    U-Net for multi-class cardiac MRI segmentation.

    Input:  (B, 1, H, W)
    Output: (B, num_classes, H, W)  - raw logits

    Channel progression (base=64):
      Encoder: 1 -> 64 -> 128 -> 256 -> 512
      Bottleneck:       512 -> 1024
      Decoder:   1024 -> 512 -> 256 -> 128 -> 64
      Head:        64 -> num_classes
    """

    def __init__(
        self,
        in_channels: int = 1,
        num_classes: int = config.NUM_CLASSES,
        base_channels: int = config.UNET_BASE_CHANNELS,
        bilinear: bool = True,
    ):
        super().__init__()
        b = base_channels
        self.num_classes = num_classes

        # Stem (no pooling)
        self.stem = DoubleConv(in_channels, b)

        # Encoder
        self.enc1 = EncoderBlock(b, b * 2)
        self.enc2 = EncoderBlock(b * 2, b * 4)
        self.enc3 = EncoderBlock(b * 4, b * 8)

        # Bottleneck
        factor = 2 if bilinear else 1
        self.bottleneck = EncoderBlock(b * 8, b * 16 // factor)

        # Decoder
        self.dec3 = DecoderBlock(b * 16 // factor, b * 8, b * 8 // factor, bilinear)
        self.dec2 = DecoderBlock(b * 8 // factor, b * 4, b * 4 // factor, bilinear)
        self.dec1 = DecoderBlock(b * 4 // factor, b * 2, b * 2 // factor, bilinear)
        self.dec0 = DecoderBlock(b * 2 // factor, b, b, bilinear)

        # Segmentation head
        self.head = nn.Conv2d(b, num_classes, kernel_size=1)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d) or isinstance(m, nn.ConvTranspose2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Encoder
        s0 = self.stem(x)
        s1 = self.enc1(s0)
        s2 = self.enc2(s1)
        s3 = self.enc3(s2)
        # Bottleneck
        bt = self.bottleneck(s3)
        # Decoder
        d3 = self.dec3(bt, s3)
        d2 = self.dec2(d3, s2)
        d1 = self.dec1(d2, s1)
        d0 = self.dec0(d1, s0)
        # Head
        return self.head(d0)

    def predict(self, x: torch.Tensor) -> torch.Tensor:
        """Return argmax class map (B, H, W)."""
        with torch.no_grad():
            logits = self.forward(x)
            return logits.argmax(dim=1)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities (B, C, H, W)."""
        with torch.no_grad():
            logits = self.forward(x)
            return F.softmax(logits, dim=1)


# -----------------------------------------------------------------------------
# Combined segmentation loss
# -----------------------------------------------------------------------------

class SegmentationLoss(nn.Module):
    """
    Combined Cross-Entropy + soft Dice loss.
    ce_weight + dice_weight should sum to 1.0.
    """

    def __init__(
        self,
        num_classes: int = config.NUM_CLASSES,
        ce_weight: float = config.UNET_CE_WEIGHT,
        dice_weight: float = config.UNET_DICE_WEIGHT,
        smooth: float = 1e-5,
    ):
        super().__init__()
        self.ce_weight = ce_weight
        self.dice_weight = dice_weight
        self.num_classes = num_classes
        self.smooth = smooth
        self.ce = nn.CrossEntropyLoss()

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """
        logits:  (B, C, H, W) - raw logits
        targets: (B, H, W)    - integer class labels
        """
        ce_loss = self.ce(logits, targets)
        dice_loss = self._soft_dice(logits, targets)
        return self.ce_weight * ce_loss + self.dice_weight * dice_loss

    def _soft_dice(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = F.softmax(logits, dim=1)
        # One-hot encode targets
        one_hot = F.one_hot(targets, self.num_classes).permute(0, 3, 1, 2).float()
        # Compute per-class dice (skip background class 0)
        dice_losses = []
        for c in range(1, self.num_classes):
            p = probs[:, c]
            g = one_hot[:, c]
            inter = (p * g).sum()
            union = p.sum() + g.sum()
            dice = (2.0 * inter + self.smooth) / (union + self.smooth)
            dice_losses.append(1.0 - dice)
        return torch.stack(dice_losses).mean()


if __name__ == "__main__":
    device = config.DEVICE
    model = CardiacUNet().to(device)
    x = torch.randn(2, 1, 256, 256, device=device)
    logits = model(x)
    print(f"Input: {x.shape}")
    print(f"Output logits: {logits.shape}")
    targets = torch.randint(0, 4, (2, 256, 256), device=device)
    criterion = SegmentationLoss()
    loss = criterion(logits, targets)
    print(f"Loss: {loss.item():.4f}")
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")