"""
preprocess.py - Preprocessing utilities for ACDC cardiac MRI data.

Responsibilities:
  - Intensity normalisation (z-score / min-max)
  - Spatial resampling / resizing to IMAGE_SIZE x IMAGE_SIZE
  - Percentile-based intensity windowing
  - Dataset splitting (train / val / test) saved as JSON
  - Saving pre-processed numpy arrays for fast loading
"""

import json
import shutil
from pathlib import Path
from typing import Tuple, Dict, List, Optional

import numpy as np
from PIL import Image as PILImage
import nibabel as nib

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from data.acdc_dataset import (
    load_nii,
    find_frame_files,
    read_info_cfg,
    get_patient_ids,
    train_val_test_split,
)


# -----------------------------------------------------------------------------
# Core normalisation functions
# -----------------------------------------------------------------------------

def window_intensity(
    arr: np.ndarray,
    low_pct: float = config.CLIP_PERCENTILE_LOW,
    high_pct: float = config.CLIP_PERCENTILE_HIGH,
) -> np.ndarray:
    """Clip array to [low_pct, high_pct] percentiles."""
    p_low = np.percentile(arr, low_pct)
    p_high = np.percentile(arr, high_pct)
    return np.clip(arr, p_low, p_high)


def minmax_normalise(arr: np.ndarray) -> np.ndarray:
    """Scale array to [0, 1]."""
    a_min, a_max = arr.min(), arr.max()
    if a_max - a_min < 1e-8:
        return np.zeros_like(arr, dtype=np.float32)
    return ((arr - a_min) / (a_max - a_min)).astype(np.float32)


def zscore_normalise(arr: np.ndarray) -> np.ndarray:
    """Zero mean, unit variance normalisation."""
    mean = arr.mean()
    std = arr.std() + 1e-8
    return ((arr - mean) / std).astype(np.float32)


def normalise(arr: np.ndarray, method: str = config.NORMALIZATION) -> np.ndarray:
    """Apply windowing then normalise."""
    arr = window_intensity(arr)
    if method == "z_score":
        return zscore_normalise(arr)
    elif method == "min_max":
        return minmax_normalise(arr)
    else:
        raise ValueError(f"Unknown normalisation method: {method}")


# -----------------------------------------------------------------------------
# Resizing
# -----------------------------------------------------------------------------

def resize_slice(
    arr: np.ndarray, size: int = config.IMAGE_SIZE, is_mask: bool = False
) -> np.ndarray:
    """Resize a 2-D slice to (size, size)."""
    if arr.shape[0] == size and arr.shape[1] == size:
        return arr
    pil_img = PILImage.fromarray(arr.astype(np.float32) if not is_mask else arr.astype(np.uint8))
    resample = PILImage.NEAREST if is_mask else PILImage.BILINEAR
    pil_img = pil_img.resize((size, size), resample)
    return np.array(pil_img)


def resize_volume(
    vol: np.ndarray, size: int = config.IMAGE_SIZE, is_mask: bool = False
) -> np.ndarray:
    """Resize each axial slice of a 3-D volume."""
    depth = vol.shape[2]
    out = np.zeros((size, size, depth), dtype=vol.dtype)
    for z in range(depth):
        out[:, :, z] = resize_slice(vol[:, :, z], size, is_mask)
    return out


# -----------------------------------------------------------------------------
# Full pre-processing for one patient/phase
# -----------------------------------------------------------------------------

def preprocess_volume(
    image_path: Path,
    gt_path: Path,
    size: int = config.IMAGE_SIZE,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Load, resize, normalise one image/GT pair.
    Returns (image_vol, gt_vol) both (size, size, D).
    """
    image_vol = load_nii(image_path)
    gt_vol = load_nii(gt_path)

    # Handle 4-D
    if image_vol.ndim == 4:
        image_vol = image_vol[..., 0]
    if gt_vol.ndim == 4:
        gt_vol = gt_vol[..., 0]

    image_vol = resize_volume(image_vol, size, is_mask=False)
    gt_vol = resize_volume(gt_vol.astype(np.float32), size, is_mask=True).astype(np.int64)

    # Normalise each slice independently
    norm_vol = np.zeros_like(image_vol, dtype=np.float32)
    for z in range(image_vol.shape[2]):
        norm_vol[:, :, z] = normalise(image_vol[:, :, z])

    return norm_vol, gt_vol


# -----------------------------------------------------------------------------
# Full dataset pre-processing & caching
# -----------------------------------------------------------------------------

def preprocess_dataset(
    data_dir: Path = config.DATA_DIR,
    output_dir: Path = config.PROCESSED_DIR,
    image_size: int = config.IMAGE_SIZE,
    phases: List[str] = ("ED", "ES"),
) -> Dict:
    """
    Pre-process all ACDC patients and save to output_dir as .npy files.
    Also saves train/val/test split JSON.
    Returns summary statistics.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_ids, val_ids, test_ids = train_val_test_split(data_dir)
    split_path = output_dir / "split.json"
    split_info = {"train": train_ids, "val": val_ids, "test": test_ids}
    with open(split_path, "w") as f:
        json.dump(split_info, f, indent=2)
    print(f"Split saved -> {split_path}")
    print(f"  Train: {len(train_ids)}, Val: {len(val_ids)}, Test: {len(test_ids)} patients")

    all_patients = get_patient_ids(data_dir)
    stats = {"processed": 0, "skipped": 0, "total_slices": 0}

    for patient_name in all_patients:
        patient_dir = Path(data_dir) / patient_name
        info_path = patient_dir / "Info.cfg"
        if not info_path.exists():
            stats["skipped"] += 1
            continue

        try:
            phase_frames = read_info_cfg(info_path)
            frame_files = find_frame_files(patient_dir)
        except Exception as e:
            print(f"  Skip {patient_name}: {e}")
            stats["skipped"] += 1
            continue

        out_patient_dir = output_dir / patient_name
        out_patient_dir.mkdir(exist_ok=True)

        for phase in phases:
            frame_num = phase_frames.get(phase)
            if frame_num is None or frame_num not in frame_files:
                continue
            paths = frame_files[frame_num]

            try:
                img_vol, gt_vol = preprocess_volume(
                    paths["image"], paths["gt"], image_size
                )
            except Exception as e:
                print(f"  Skip {patient_name}/{phase}: {e}")
                continue

            np.save(out_patient_dir / f"{phase}_image.npy", img_vol)
            np.save(out_patient_dir / f"{phase}_gt.npy", gt_vol)
            stats["total_slices"] += img_vol.shape[2]

        stats["processed"] += 1
        if stats["processed"] % 10 == 0:
            print(f"  Processed {stats['processed']}/{len(all_patients)} patients...")

    print(f"\nPre-processing complete:")
    print(f"  Processed: {stats['processed']}  Skipped: {stats['skipped']}")
    print(f"  Total axial slices: {stats['total_slices']}")
    return stats


# -----------------------------------------------------------------------------
# Preprocessed slice dataset (fast, uses .npy cache)
# -----------------------------------------------------------------------------

from torch.utils.data import Dataset
import torch


class PreprocessedSliceDataset(Dataset):
    """
    Fast dataset that loads pre-processed .npy volumes and iterates slices.
    Use after running preprocess_dataset().
    """

    def __init__(
        self,
        processed_dir: Path = config.PROCESSED_DIR,
        split: str = "train",         # "train" | "val" | "test"
        phases: List[str] = ("ED", "ES"),
        augment: bool = False,
        image_size: int = config.IMAGE_SIZE,
    ):
        self.processed_dir = Path(processed_dir)
        self.augment = augment
        self.image_size = image_size
        self.slices: List[Dict] = []

        # Load split
        split_path = self.processed_dir / "split.json"
        if not split_path.exists():
            raise FileNotFoundError(
                f"split.json not found at {split_path}. "
                "Run preprocess.preprocess_dataset() first."
            )
        with open(split_path) as f:
            split_info = json.load(f)

        patient_ids = split_info.get(split, [])
        self._collect_slices(patient_ids, phases)

    def _collect_slices(self, patient_ids: List[str], phases: List[str]):
        for pid in patient_ids:
            patient_dir = self.processed_dir / pid
            if not patient_dir.exists():
                continue
            for phase in phases:
                img_path = patient_dir / f"{phase}_image.npy"
                gt_path = patient_dir / f"{phase}_gt.npy"
                if not img_path.exists() or not gt_path.exists():
                    continue
                img_vol = np.load(img_path, mmap_mode="r")
                gt_vol = np.load(gt_path, mmap_mode="r")
                depth = img_vol.shape[2]
                for z in range(depth):
                    if gt_vol[:, :, z].max() == 0:
                        continue
                    self.slices.append({
                        "img_path": img_path,
                        "gt_path": gt_path,
                        "z": z,
                        "patient": pid,
                        "phase": phase,
                    })

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        item = self.slices[idx]
        img_vol = np.load(item["img_path"], mmap_mode="r")
        gt_vol = np.load(item["gt_path"], mmap_mode="r")
        img = img_vol[:, :, item["z"]].copy().astype(np.float32)
        gt = gt_vol[:, :, item["z"]].copy().astype(np.int64)

        if self.augment:
            img, gt = self._augment(img, gt)

        img_t = torch.from_numpy(img).unsqueeze(0).float()
        gt_t = torch.from_numpy(gt).long()
        return img_t, gt_t

    @staticmethod
    def _augment(image, gt):
        import random
        from scipy.ndimage import rotate as scipy_rotate
        if random.random() > 0.5:
            image = np.fliplr(image).copy()
            gt = np.fliplr(gt).copy()
        if random.random() > 0.5:
            image = np.flipud(image).copy()
            gt = np.flipud(gt).copy()
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            image = scipy_rotate(image, angle, reshape=False, order=1)
            gt = scipy_rotate(gt.astype(np.float32), angle, reshape=False, order=0).astype(np.int64)
        if random.random() > 0.5:
            image = image * random.uniform(0.8, 1.2)
        if random.random() > 0.5:
            image = image + np.random.normal(0, 0.05, image.shape)
        return image, gt


# -----------------------------------------------------------------------------
# Convenience DataLoader factory
# -----------------------------------------------------------------------------

from torch.utils.data import DataLoader


def make_dataloaders(
    processed_dir: Path = config.PROCESSED_DIR,
    batch_size: int = config.BATCH_SIZE,
    num_workers: int = config.NUM_WORKERS,
) -> Dict[str, DataLoader]:
    datasets = {
        "train": PreprocessedSliceDataset(processed_dir, "train", augment=True),
        "val":   PreprocessedSliceDataset(processed_dir, "val",   augment=False),
        "test":  PreprocessedSliceDataset(processed_dir, "test",  augment=False),
    }
    loaders = {}
    for split, ds in datasets.items():
        loaders[split] = DataLoader(
            ds,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            pin_memory=config.PIN_MEMORY,
            drop_last=(split == "train"),
        )
        print(f"  {split:5s}: {len(ds):5d} slices  ({len(loaders[split])} batches)")
    return loaders


if __name__ == "__main__":
    print("Pre-processing ACDC dataset...")
    preprocess_dataset()