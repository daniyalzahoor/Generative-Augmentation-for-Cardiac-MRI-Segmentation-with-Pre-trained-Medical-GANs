"""
augmentation.py - Data augmentation and synthetic image generation.

Two functions groups:
  1. Standard geometric / intensity augmentations (albumentations-style)
  2. VAE+GAN synthetic image generation pipeline
"""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# -----------------------------------------------------------------------------
# 1. Standard augmentations
# -----------------------------------------------------------------------------

class CardiacAugmentation:
    """
    Deterministic / random augmentation pipeline for cardiac MRI slices.
    Works on numpy arrays (H, W) image and (H, W) integer mask.
    """

    def __init__(
        self,
        flip_prob: float = 0.5,
        rotate_prob: float = 0.5,
        rotate_max_angle: float = 15.0,
        scale_prob: float = 0.3,
        scale_range: Tuple[float, float] = (0.9, 1.1),
        brightness_prob: float = 0.5,
        brightness_range: Tuple[float, float] = (0.8, 1.2),
        noise_prob: float = 0.3,
        noise_std: float = 0.05,
        elastic_prob: float = 0.2,
    ):
        self.flip_prob = flip_prob
        self.rotate_prob = rotate_prob
        self.rotate_max_angle = rotate_max_angle
        self.scale_prob = scale_prob
        self.scale_range = scale_range
        self.brightness_prob = brightness_prob
        self.brightness_range = brightness_range
        self.noise_prob = noise_prob
        self.noise_std = noise_std
        self.elastic_prob = elastic_prob

    def __call__(
        self, image: np.ndarray, mask: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Apply random augmentations to image and mask."""
        from scipy.ndimage import (
            rotate as scipy_rotate,
            zoom as scipy_zoom,
            map_coordinates,
            gaussian_filter,
        )

        # Horizontal flip
        if random.random() < self.flip_prob:
            image = np.fliplr(image).copy()
            mask = np.fliplr(mask).copy()

        # Vertical flip
        if random.random() < self.flip_prob:
            image = np.flipud(image).copy()
            mask = np.flipud(mask).copy()

        # Rotation
        if random.random() < self.rotate_prob:
            angle = random.uniform(-self.rotate_max_angle, self.rotate_max_angle)
            image = scipy_rotate(image, angle, reshape=False, order=1, mode="nearest")
            mask = scipy_rotate(
                mask.astype(np.float32), angle, reshape=False, order=0, mode="nearest"
            ).astype(np.int64)

        # Scaling (zoom)
        if random.random() < self.scale_prob:
            factor = random.uniform(*self.scale_range)
            h, w = image.shape
            image_zoomed = scipy_zoom(image, factor, order=1)
            mask_zoomed = scipy_zoom(mask.astype(np.float32), factor, order=0).astype(np.int64)
            # Crop or pad back to original size
            image = _center_crop_or_pad(image_zoomed, h, w)
            mask = _center_crop_or_pad(mask_zoomed, h, w)

        # Brightness
        if random.random() < self.brightness_prob:
            factor = random.uniform(*self.brightness_range)
            image = image * factor

        # Additive Gaussian noise
        if random.random() < self.noise_prob:
            image = image + np.random.normal(0, self.noise_std, image.shape).astype(np.float32)

        # Elastic deformation
        if random.random() < self.elastic_prob:
            image, mask = _elastic_deform(image, mask)

        return image, mask


def _center_crop_or_pad(arr: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    """Crop or zero-pad array to (target_h, target_w)."""
    h, w = arr.shape[:2]
    # Crop
    if h > target_h:
        start = (h - target_h) // 2
        arr = arr[start:start + target_h, :]
    if w > target_w:
        start = (w - target_w) // 2
        arr = arr[:, start:start + target_w]
    # Pad
    pad_h = max(0, target_h - arr.shape[0])
    pad_w = max(0, target_w - arr.shape[1])
    if pad_h > 0 or pad_w > 0:
        pad_top = pad_h // 2
        pad_bot = pad_h - pad_top
        pad_left = pad_w // 2
        pad_right = pad_w - pad_left
        arr = np.pad(arr, ((pad_top, pad_bot), (pad_left, pad_right)), mode="constant")
    return arr


def _elastic_deform(
    image: np.ndarray, mask: np.ndarray, alpha: float = 20.0, sigma: float = 5.0
) -> Tuple[np.ndarray, np.ndarray]:
    """Elastic deformation (Simard et al. 2003)."""
    from scipy.ndimage import gaussian_filter, map_coordinates
    shape = image.shape
    dx = gaussian_filter(np.random.randn(*shape) * alpha, sigma)
    dy = gaussian_filter(np.random.randn(*shape) * alpha, sigma)
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    indices = (
        np.clip(y + dy, 0, shape[0] - 1).ravel(),
        np.clip(x + dx, 0, shape[1] - 1).ravel(),
    )
    image_def = map_coordinates(image, indices, order=1, mode="nearest").reshape(shape)
    mask_def = map_coordinates(
        mask.astype(np.float32), indices, order=0, mode="nearest"
    ).reshape(shape).astype(np.int64)
    return image_def, mask_def


# -----------------------------------------------------------------------------
# 2. VAE+GAN synthetic generation
# -----------------------------------------------------------------------------

def generate_synthetic_images(
    vae_path: Path = config.VAE_MODEL_PATH,
    n_images: int = config.NUM_SYNTHETIC_IMAGES,
    output_dir: Path = config.SYNTHETIC_DIR,
    noise_std: float = config.SYNTHETIC_NOISE_STD,
    device: str = config.DEVICE,
    real_dataloader=None,
) -> int:
    """
    Generate synthetic cardiac MRI slices using the trained VAE.

    Strategy:
      1. Encode real images -> latent mu vectors
      2. Perturb mu vectors with Gaussian noise
      3. Decode perturbed vectors -> synthetic images
      4. Save pairs of (synthetic_image.npy, corresponding_mask.npy)

    Returns: number of synthetic images saved.
    """
    import torch
    from torch.utils.data import DataLoader

    sys.path.insert(0, str(Path(__file__).parent.parent))
    from models.vae import CardiacVAE

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    vae_path = Path(vae_path)
    if not vae_path.exists():
        print(f"Warning: VAE checkpoint not found at {vae_path}. Using random generation.")
        return _generate_random_synthetic(n_images, output_dir)

    # Load VAE
    vae = CardiacVAE(latent_dim=config.VAE_LATENT_DIM).to(device)
    checkpoint = torch.load(vae_path, map_location=device)
    if "model_state_dict" in checkpoint:
        vae.load_state_dict(checkpoint["model_state_dict"])
    else:
        vae.load_state_dict(checkpoint)
    vae.eval()
    print(f"Loaded VAE from {vae_path}")

    # Build a dataloader if not provided
    if real_dataloader is None:
        try:
            from data.preprocess import PreprocessedSliceDataset
            ds = PreprocessedSliceDataset(config.PROCESSED_DIR, split="train", augment=False)
            real_dataloader = DataLoader(ds, batch_size=16, shuffle=True, num_workers=2)
        except Exception as e:
            print(f"Warning: could not build dataloader ({e}). Using random generation.")
            return _generate_random_synthetic(n_images, output_dir)

    generated = 0
    idx = 0

    print(f"Generating {n_images} synthetic images...")
    with torch.no_grad():
        for images, masks in real_dataloader:
            if generated >= n_images:
                break

            images = images.to(device)
            # Encode to latent space
            mu, logvar = vae.encode(images)

            # Perturb latents with noise
            noise = torch.randn_like(mu) * noise_std
            z_perturbed = mu + noise

            # Decode
            synthetic = vae.decode(z_perturbed)
            synthetic = synthetic.cpu().numpy()

            for i in range(synthetic.shape[0]):
                if generated >= n_images:
                    break
                syn_img = synthetic[i, 0]   # (H, W)
                real_mask = masks[i].numpy()  # (H, W)

                np.save(output_dir / f"{idx:05d}_image.npy", syn_img.astype(np.float32))
                np.save(output_dir / f"{idx:05d}_mask.npy", real_mask.astype(np.int64))
                idx += 1
                generated += 1

    print(f"Generated {generated} synthetic images -> {output_dir}")
    return generated


def _generate_random_synthetic(n_images: int, output_dir: Path) -> int:
    """
    Fallback: generate anatomically-plausible synthetic slices using
    parametric shapes (ellipses for LV/RV/myocardium).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    size = config.IMAGE_SIZE

    print(f"Generating {n_images} parametric synthetic images (no VAE)...")
    for i in range(n_images):
        image, mask = _make_synthetic_cardiac_slice(size)
        np.save(output_dir / f"{i:05d}_image.npy", image.astype(np.float32))
        np.save(output_dir / f"{i:05d}_mask.npy", mask.astype(np.int64))

    print(f"Saved {n_images} synthetic images -> {output_dir}")
    return n_images


def _make_synthetic_cardiac_slice(
    size: int = 256,
    noise_level: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Procedural cardiac MRI slice with elliptical LV/RV/myocardium.
    Returns (image float32, mask int64).
    """
    image = np.zeros((size, size), dtype=np.float32)
    mask = np.zeros((size, size), dtype=np.int64)

    cx = size // 2 + random.randint(-10, 10)
    cy = size // 2 + random.randint(-10, 10)

    # LV cavity (class 3, bright)
    lv_a = random.randint(30, 45)
    lv_b = random.randint(25, 40)
    Y, X = np.ogrid[:size, :size]
    lv_mask = ((X - cx) ** 2 / lv_a ** 2 + (Y - cy) ** 2 / lv_b ** 2) <= 1.0
    image[lv_mask] = random.uniform(0.8, 1.0)
    mask[lv_mask] = 3  # LV

    # Myocardium ring (class 2, medium)
    myo_a = lv_a + random.randint(8, 15)
    myo_b = lv_b + random.randint(8, 15)
    myo_mask = ((X - cx) ** 2 / myo_a ** 2 + (Y - cy) ** 2 / myo_b ** 2) <= 1.0
    myo_ring = myo_mask & ~lv_mask
    image[myo_ring] = random.uniform(0.4, 0.6)
    mask[myo_ring] = 2  # myocardium

    # RV (class 1, lower brightness, crescent shape)
    rv_cx = cx + random.randint(40, 60)
    rv_cy = cy + random.randint(-10, 10)
    rv_a = random.randint(25, 40)
    rv_b = random.randint(20, 35)
    rv_mask = ((X - rv_cx) ** 2 / rv_a ** 2 + (Y - rv_cy) ** 2 / rv_b ** 2) <= 1.0
    image[rv_mask] = random.uniform(0.5, 0.75)
    mask[rv_mask] = 1  # RV

    # Background tissue
    bg = ~(lv_mask | myo_ring | rv_mask)
    image[bg] = np.random.normal(0.1, 0.05, bg.sum()).astype(np.float32).clip(0, 0.3)

    # Add Gaussian noise
    image += np.random.normal(0, noise_level, (size, size)).astype(np.float32)

    # Z-score
    mean, std = image.mean(), image.std() + 1e-8
    image = (image - mean) / std

    return image, mask