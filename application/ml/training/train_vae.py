"""
train_vae.py - Complete VAE training script.

Pipeline:
  1. Load pre-processed ACDC slices (or fall back to synthetic data)
  2. Train CardiacVAE for VAE_EPOCHS epochs
  3. VAE loss = MSE reconstruction + beta-weighted KL divergence
  4. Adam optimiser with cosine annealing LR schedule
  5. Evaluate reconstruction quality (MSE, SSIM) on validation set
  6. Save best model to config.VAE_MODEL_PATH
  7. Write quality flags to config.QUALITY_FLAGS_PATH if quality is poor
"""

import json
import time
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import CosineAnnealingLR

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.vae import CardiacVAE, vae_loss


# -----------------------------------------------------------------------------
# SSIM helper (pure PyTorch, no external dependency)
# -----------------------------------------------------------------------------

def _gaussian_kernel(size: int = 11, sigma: float = 1.5, channels: int = 1):
    coords = torch.arange(size, dtype=torch.float32) - size // 2
    g = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
    g = g / g.sum()
    kernel = g.outer(g).unsqueeze(0).unsqueeze(0)
    return kernel.repeat(channels, 1, 1, 1)


def compute_ssim(
    pred: torch.Tensor, target: torch.Tensor, data_range: float = 2.0
) -> float:
    """Batch SSIM approximation (single-channel images)."""
    C1 = (0.01 * data_range) ** 2
    C2 = (0.03 * data_range) ** 2
    kernel = _gaussian_kernel().to(pred.device)
    import torch.nn.functional as F
    mu1 = F.conv2d(pred, kernel, padding=5, groups=1)
    mu2 = F.conv2d(target, kernel, padding=5, groups=1)
    mu1_sq = mu1 ** 2
    mu2_sq = mu2 ** 2
    mu1_mu2 = mu1 * mu2
    sigma1_sq = F.conv2d(pred * pred, kernel, padding=5, groups=1) - mu1_sq
    sigma2_sq = F.conv2d(target * target, kernel, padding=5, groups=1) - mu2_sq
    sigma12 = F.conv2d(pred * target, kernel, padding=5, groups=1) - mu1_mu2
    num = (2 * mu1_mu2 + C1) * (2 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    return (num / den).mean().item()


# -----------------------------------------------------------------------------
# DataLoader helpers
# -----------------------------------------------------------------------------

def _build_dataloaders() -> Tuple[DataLoader, DataLoader]:
    """Try preprocessed data, fall back to synthetic data."""
    split_json = config.PROCESSED_DIR / "split.json"
    if split_json.exists():
        try:
            from data.preprocess import PreprocessedSliceDataset
            train_ds = PreprocessedSliceDataset(config.PROCESSED_DIR, "train", augment=True)
            val_ds   = PreprocessedSliceDataset(config.PROCESSED_DIR, "val",   augment=False)
            if len(train_ds) > 0:
                print(f"Using real ACDC data: {len(train_ds)} train, {len(val_ds)} val slices")
                train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                                          shuffle=True, num_workers=config.NUM_WORKERS,
                                          pin_memory=config.PIN_MEMORY, drop_last=True)
                val_loader   = DataLoader(val_ds, batch_size=config.BATCH_SIZE,
                                          shuffle=False, num_workers=config.NUM_WORKERS,
                                          pin_memory=config.PIN_MEMORY)
                return train_loader, val_loader
        except Exception as e:
            print(f"Real data unavailable ({e}), using synthetic data.")

    # Synthetic fallback
    return _build_synthetic_loaders()


def _build_synthetic_loaders(n_train: int = 800, n_val: int = 200) -> Tuple[DataLoader, DataLoader]:
    """Generate synthetic cardiac MRI slices for training the VAE."""
    from data.augmentation import _make_synthetic_cardiac_slice
    print(f"Building synthetic dataset: {n_train} train + {n_val} val slices...")

    def _make_tensor_ds(n: int):
        imgs = []
        for _ in range(n):
            img, _ = _make_synthetic_cardiac_slice(config.IMAGE_SIZE)
            imgs.append(torch.from_numpy(img).unsqueeze(0).float())
        imgs_t = torch.stack(imgs)
        return TensorDataset(imgs_t, imgs_t)  # auto-encoder: target = input

    train_ds = _make_tensor_ds(n_train)
    val_ds   = _make_tensor_ds(n_val)
    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE,
                               shuffle=True, drop_last=True)
    val_loader   = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False)
    return train_loader, val_loader


# -----------------------------------------------------------------------------
# Training loop
# -----------------------------------------------------------------------------

def train_epoch(
    model: CardiacVAE,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    kl_weight: float,
) -> Dict[str, float]:
    model.train()
    total, recon_sum, kl_sum = 0.0, 0.0, 0.0

    for batch in loader:
        images = batch[0].to(device)
        optimizer.zero_grad()
        recon, mu, logvar = model(images)
        loss, r, k = vae_loss(recon, images, mu, logvar, kl_weight=kl_weight)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total += loss.item()
        recon_sum += r.item()
        kl_sum += k.item()

    n = len(loader)
    return {"loss": total / n, "recon": recon_sum / n, "kl": kl_sum / n}


@torch.no_grad()
def validate(
    model: CardiacVAE,
    loader: DataLoader,
    device: str,
    kl_weight: float,
) -> Dict[str, float]:
    model.eval()
    total, recon_sum, kl_sum, ssim_sum, mse_sum = 0.0, 0.0, 0.0, 0.0, 0.0

    for batch in loader:
        images = batch[0].to(device)
        recon, mu, logvar = model(images)
        loss, r, k = vae_loss(recon, images, mu, logvar, kl_weight=kl_weight)
        mse = torch.nn.functional.mse_loss(recon, images).item()
        ssim = compute_ssim(recon, images)
        total += loss.item()
        recon_sum += r.item()
        kl_sum += k.item()
        mse_sum += mse
        ssim_sum += ssim

    n = len(loader)
    return {
        "val_loss": total / n,
        "val_recon": recon_sum / n,
        "val_kl": kl_sum / n,
        "val_mse": mse_sum / n,
        "val_ssim": ssim_sum / n,
    }


# -----------------------------------------------------------------------------
# Main training entry point
# -----------------------------------------------------------------------------

def train_vae(
    epochs: int = config.VAE_EPOCHS,
    device: str = config.DEVICE,
    lr: float = config.VAE_LEARNING_RATE,
    kl_weight: float = config.VAE_KL_WEIGHT,
) -> Dict:
    print("=" * 60)
    print("CardiacVAE Training")
    print("=" * 60)
    print(f"Device: {device}  |  Epochs: {epochs}  |  LR: {lr}")

    train_loader, val_loader = _build_dataloaders()

    model = CardiacVAE(
        in_channels=config.IMAGE_CHANNELS,
        base_channels=config.VAE_BASE_CHANNELS,
        latent_dim=config.VAE_LATENT_DIM,
        image_size=config.IMAGE_SIZE,
    ).to(device)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model parameters: {n_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.999))
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    best_val_loss = float("inf")
    history = []
    start_time = time.time()

    # KL annealing: linearly ramp kl_weight from 0 to target over first 20 epochs
    kl_warmup_epochs = min(20, epochs // 5)

    for epoch in range(1, epochs + 1):
        # Annealed KL weight
        kl_w = min(kl_weight, kl_weight * epoch / kl_warmup_epochs)

        train_metrics = train_epoch(model, train_loader, optimizer, device, kl_w)
        val_metrics   = validate(model, val_loader, device, kl_w)
        scheduler.step()

        row = {
            "epoch": epoch,
            **train_metrics,
            **val_metrics,
            "lr": scheduler.get_last_lr()[0],
        }
        history.append(row)

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"Loss {train_metrics['loss']:.4f} | "
                f"Val Loss {val_metrics['val_loss']:.4f} | "
                f"Val MSE {val_metrics['val_mse']:.4f} | "
                f"Val SSIM {val_metrics['val_ssim']:.3f}"
            )

        # Save best model
        if val_metrics["val_loss"] < best_val_loss:
            best_val_loss = val_metrics["val_loss"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                    "val_mse": val_metrics["val_mse"],
                    "val_ssim": val_metrics["val_ssim"],
                    "config": {
                        "latent_dim": config.VAE_LATENT_DIM,
                        "base_channels": config.VAE_BASE_CHANNELS,
                        "image_size": config.IMAGE_SIZE,
                    },
                },
                config.VAE_MODEL_PATH,
            )

    elapsed = time.time() - start_time
    final_val = history[-1]
    final_mse = final_val["val_mse"]
    final_ssim = final_val["val_ssim"]

    print(f"\nTraining complete in {elapsed:.1f}s")
    print(f"Best val loss: {best_val_loss:.4f}")
    print(f"Final val MSE: {final_mse:.4f}  |  Final val SSIM: {final_ssim:.3f}")
    print(f"Model saved -> {config.VAE_MODEL_PATH}")

    # -- Quality flag check --------------------------------------------------
    flags: Dict = {}
    poor_quality = False
    if final_mse > config.VAE_MSE_THRESHOLD:
        flags["vae_high_mse"] = True
        flags["vae_mse_value"] = final_mse
        poor_quality = True
        print(f"WARNING: Val MSE ({final_mse:.4f}) > threshold ({config.VAE_MSE_THRESHOLD})")
    if final_ssim < config.VAE_SSIM_THRESHOLD:
        flags["vae_low_ssim"] = True
        flags["vae_ssim_value"] = final_ssim
        poor_quality = True
        print(f"WARNING: Val SSIM ({final_ssim:.3f}) < threshold ({config.VAE_SSIM_THRESHOLD})")

    flags["vae_training_complete"] = True
    flags["vae_poor_quality"] = poor_quality

    # Load existing flags and merge
    existing = {}
    if config.QUALITY_FLAGS_PATH.exists():
        with open(config.QUALITY_FLAGS_PATH) as f:
            existing = json.load(f)
    existing.update(flags)
    with open(config.QUALITY_FLAGS_PATH, "w") as f:
        json.dump(existing, f, indent=2)
    print(f"Quality flags -> {config.QUALITY_FLAGS_PATH}")

    # Save training history
    history_path = config.RESULTS_DIR / "vae_training_history.json"
    with open(history_path, "w") as f:
        json.dump(history, f, indent=2)

    return {
        "best_val_loss": best_val_loss,
        "final_mse": final_mse,
        "final_ssim": final_ssim,
        "poor_quality": poor_quality,
        "epochs": epochs,
        "elapsed_seconds": elapsed,
    }


if __name__ == "__main__":
    results = train_vae()
    print(f"\nSummary: {results}")