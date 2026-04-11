"""
acdc_dataset.py - PyTorch Dataset for the ACDC cardiac MRI dataset.

ACDC directory layout expected:
    <DATA_DIR>/
        patient001/
            patient001_frame01.nii.gz   (image volume)
            patient001_frame01_gt.nii.gz (ground truth)
            patient001_frame12.nii.gz
            patient001_frame12_gt.nii.gz
            Info.cfg                     (ED/ES frame numbers)
        patient002/
            ...
"""

import os
import re
import configparser
from pathlib import Path
from typing import Optional, Tuple, List, Dict

import numpy as np
import nibabel as nib
import torch
from torch.utils.data import Dataset
import torchvision.transforms.functional as TF

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# -----------------------------------------------------------------------------
# Helper utilities
# -----------------------------------------------------------------------------

def load_nii(path: Path) -> np.ndarray:
    """Load a NIfTI file and return a float32 numpy array (H, W, [D])."""
    img = nib.load(str(path))
    data = img.get_fdata(dtype=np.float32)
    return data


def read_info_cfg(info_path: Path) -> Dict[str, int]:
    """Parse ACDC Info.cfg to get ED and ES frame indices (1-based)."""
    cfg = configparser.ConfigParser()
    # ACDC Info.cfg has no section header - add a dummy one
    with open(info_path, "r") as f:
        content = "[root]\n" + f.read()
    cfg.read_string(content)
    section = cfg["root"]
    ed = int(section.get("ed", 1))
    es = int(section.get("es", 1))
    return {"ED": ed, "ES": es}


def find_frame_files(patient_dir: Path) -> Dict[int, Dict[str, Path]]:
    """
    Return a dict mapping frame_number -> {'image': Path, 'gt': Path}.
    Only frames with a corresponding _gt file are included.
    """
    frames: Dict[int, Dict[str, Path]] = {}
    for f in sorted(patient_dir.glob("*.nii.gz")):
        if "_gt" in f.name:
            continue
        # extract frame number from filename like patient001_frame01.nii.gz
        match = re.search(r"_frame(\d+)", f.name)
        if match:
            num = int(match.group(1))
            gt_path = f.parent / f.name.replace(".nii.gz", "_gt.nii.gz")
            if gt_path.exists():
                frames[num] = {"image": f, "gt": gt_path}
    return frames


# -----------------------------------------------------------------------------
# Slice-level dataset
# -----------------------------------------------------------------------------

class ACDCSliceDataset(Dataset):
    """
    Returns individual 2-D axial slices from the ACDC dataset.

    Each item is a tuple: (image_tensor, mask_tensor)
        image_tensor : FloatTensor [1, H, W]  - normalised MRI slice
        mask_tensor  : LongTensor  [H, W]     - 0/1/2/3 class labels
    """

    def __init__(
        self,
        data_dir: Path = config.DATA_DIR,
        phases: List[str] = ("ED", "ES"),
        image_size: int = config.IMAGE_SIZE,
        augment: bool = False,
        split: Optional[str] = None,          # 'train'/'val'/'test' - if None, use all
        patient_ids: Optional[List[str]] = None,  # explicit patient list
    ):
        self.data_dir = Path(data_dir)
        self.phases = list(phases)
        self.image_size = image_size
        self.augment = augment

        self.slices: List[Dict] = []
        self._load_slices(patient_ids)

    # ------------------------------------------------------------------
    def _load_slices(self, patient_ids: Optional[List[str]]):
        """Walk patient dirs and collect all valid (image_slice, gt_slice) pairs."""
        if not self.data_dir.exists():
            raise FileNotFoundError(
                f"ACDC data directory not found: {self.data_dir}\n"
                "Run ml/download_data.py for instructions."
            )

        patient_dirs = sorted([
            p for p in self.data_dir.iterdir()
            if p.is_dir() and p.name.startswith("patient")
        ])

        if patient_ids is not None:
            patient_dirs = [p for p in patient_dirs if p.name in patient_ids]

        if not patient_dirs:
            raise RuntimeError(f"No patient directories found in {self.data_dir}")

        for patient_dir in patient_dirs:
            info_path = patient_dir / "Info.cfg"
            if not info_path.exists():
                continue

            try:
                phase_frames = read_info_cfg(info_path)
            except Exception:
                continue

            frame_files = find_frame_files(patient_dir)

            for phase in self.phases:
                frame_num = phase_frames.get(phase)
                if frame_num is None or frame_num not in frame_files:
                    continue

                paths = frame_files[frame_num]
                try:
                    image_vol = load_nii(paths["image"])   # (H, W, D)
                    gt_vol = load_nii(paths["gt"])         # (H, W, D)
                except Exception as e:
                    print(f"Warning: could not load {paths['image']}: {e}")
                    continue

                # Handle 3-D vs 4-D volumes
                if image_vol.ndim == 4:
                    image_vol = image_vol[..., 0]
                if gt_vol.ndim == 4:
                    gt_vol = gt_vol[..., 0]

                depth = image_vol.shape[2]
                for z in range(depth):
                    img_slice = image_vol[:, :, z]
                    gt_slice = gt_vol[:, :, z].astype(np.int64)

                    # Skip slices with no foreground annotation
                    if gt_slice.max() == 0:
                        continue

                    self.slices.append({
                        "image": img_slice,
                        "gt": gt_slice,
                        "patient": patient_dir.name,
                        "phase": phase,
                        "slice_idx": z,
                    })

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.slices)

    # ------------------------------------------------------------------
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        item = self.slices[idx]
        image = item["image"].copy()
        gt = item["gt"].copy()

        # Resize
        image = self._resize(image, self.image_size, is_mask=False)
        gt = self._resize(gt.astype(np.float32), self.image_size, is_mask=True).astype(np.int64)

        # Normalise image to [0, 1] then z-score
        image = self._normalise(image)

        # Augmentation (training only)
        if self.augment:
            image, gt = self._augment(image, gt)

        # Convert to tensors
        image_t = torch.from_numpy(image).unsqueeze(0).float()  # [1, H, W]
        gt_t = torch.from_numpy(gt).long()                      # [H, W]

        return image_t, gt_t

    # ------------------------------------------------------------------
    @staticmethod
    def _resize(arr: np.ndarray, size: int, is_mask: bool) -> np.ndarray:
        from PIL import Image as PILImage
        h, w = arr.shape[:2]
        if h == size and w == size:
            return arr
        pil_img = PILImage.fromarray(arr)
        resample = PILImage.NEAREST if is_mask else PILImage.BILINEAR
        pil_img = pil_img.resize((size, size), resample)
        return np.array(pil_img)

    @staticmethod
    def _normalise(arr: np.ndarray) -> np.ndarray:
        """Percentile clipping + z-score normalisation."""
        p_low = np.percentile(arr, config.CLIP_PERCENTILE_LOW)
        p_high = np.percentile(arr, config.CLIP_PERCENTILE_HIGH)
        arr = np.clip(arr, p_low, p_high)
        mean = arr.mean()
        std = arr.std() + 1e-8
        return (arr - mean) / std

    @staticmethod
    def _augment(
        image: np.ndarray, gt: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Random geometric + intensity augmentations."""
        import random

        # Random horizontal flip
        if random.random() > 0.5:
            image = np.fliplr(image).copy()
            gt = np.fliplr(gt).copy()

        # Random vertical flip
        if random.random() > 0.5:
            image = np.flipud(image).copy()
            gt = np.flipud(gt).copy()

        # Random rotation +/-15 degrees
        if random.random() > 0.5:
            from scipy.ndimage import rotate as scipy_rotate
            angle = random.uniform(-15, 15)
            image = scipy_rotate(image, angle, reshape=False, order=1)
            gt = scipy_rotate(gt.astype(np.float32), angle, reshape=False, order=0).astype(np.int64)

        # Random brightness / contrast
        if random.random() > 0.5:
            factor = random.uniform(0.8, 1.2)
            image = image * factor

        # Gaussian noise
        if random.random() > 0.5:
            noise = np.random.normal(0, 0.05, image.shape)
            image = image + noise

        return image, gt


# -----------------------------------------------------------------------------
# Patient-level dataset
# -----------------------------------------------------------------------------

class ACDCPatientDataset(Dataset):
    """
    Returns full 3-D volumes per patient/phase for volumetric evaluation.
    Each item: (image_vol, gt_vol, metadata_dict)
    """

    def __init__(
        self,
        data_dir: Path = config.DATA_DIR,
        phases: List[str] = ("ED", "ES"),
        image_size: int = config.IMAGE_SIZE,
        patient_ids: Optional[List[str]] = None,
    ):
        self.data_dir = Path(data_dir)
        self.phases = list(phases)
        self.image_size = image_size
        self.samples: List[Dict] = []
        self._load_volumes(patient_ids)

    def _load_volumes(self, patient_ids):
        patient_dirs = sorted([
            p for p in self.data_dir.iterdir()
            if p.is_dir() and p.name.startswith("patient")
        ])
        if patient_ids is not None:
            patient_dirs = [p for p in patient_dirs if p.name in patient_ids]

        for patient_dir in patient_dirs:
            info_path = patient_dir / "Info.cfg"
            if not info_path.exists():
                continue
            try:
                phase_frames = read_info_cfg(info_path)
                frame_files = find_frame_files(patient_dir)
            except Exception:
                continue

            for phase in self.phases:
                frame_num = phase_frames.get(phase)
                if frame_num is None or frame_num not in frame_files:
                    continue
                paths = frame_files[frame_num]
                self.samples.append({
                    "patient": patient_dir.name,
                    "phase": phase,
                    "image_path": paths["image"],
                    "gt_path": paths["gt"],
                })

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        sample = self.samples[idx]
        image_vol = load_nii(sample["image_path"])
        gt_vol = load_nii(sample["gt_path"])
        if image_vol.ndim == 4:
            image_vol = image_vol[..., 0]
        if gt_vol.ndim == 4:
            gt_vol = gt_vol[..., 0]
        return image_vol, gt_vol.astype(np.int64), sample


# -----------------------------------------------------------------------------
# Synthetic dataset wrapper
# -----------------------------------------------------------------------------

class SyntheticAugmentedDataset(Dataset):
    """
    Wraps ACDCSliceDataset and a directory of synthetic images.
    Returns items from both real and synthetic data.
    """

    def __init__(
        self,
        real_dataset: ACDCSliceDataset,
        synthetic_dir: Path = config.SYNTHETIC_DIR,
    ):
        self.real = real_dataset
        self.synthetic_dir = Path(synthetic_dir)
        self.synthetic_items = self._load_synthetic()
        print(
            f"SyntheticAugmentedDataset: {len(self.real)} real + "
            f"{len(self.synthetic_items)} synthetic slices"
        )

    def _load_synthetic(self) -> List[Dict]:
        items = []
        if not self.synthetic_dir.exists():
            return items
        for img_path in sorted(self.synthetic_dir.glob("*_image.npy")):
            mask_path = self.synthetic_dir / img_path.name.replace("_image.npy", "_mask.npy")
            if mask_path.exists():
                items.append({"image": img_path, "mask": mask_path})
        return items

    def __len__(self):
        return len(self.real) + len(self.synthetic_items)

    def __getitem__(self, idx):
        if idx < len(self.real):
            return self.real[idx]
        syn_idx = idx - len(self.real)
        item = self.synthetic_items[syn_idx]
        image = np.load(item["image"]).astype(np.float32)
        mask = np.load(item["mask"]).astype(np.int64)
        image_t = torch.from_numpy(image).unsqueeze(0).float()
        mask_t = torch.from_numpy(mask).long()
        return image_t, mask_t


# -----------------------------------------------------------------------------
# Patient-split utilities
# -----------------------------------------------------------------------------

def get_patient_ids(data_dir: Path = config.DATA_DIR) -> List[str]:
    return sorted([
        p.name for p in Path(data_dir).iterdir()
        if p.is_dir() and p.name.startswith("patient")
    ])


def train_val_test_split(
    data_dir: Path = config.DATA_DIR,
    train_ratio: float = config.TRAIN_RATIO,
    val_ratio: float = config.VAL_RATIO,
    seed: int = config.RANDOM_SEED,
) -> Tuple[List[str], List[str], List[str]]:
    import random
    patients = get_patient_ids(data_dir)
    rng = random.Random(seed)
    rng.shuffle(patients)
    n = len(patients)
    n_train = int(n * train_ratio)
    n_val = int(n * val_ratio)
    train = patients[:n_train]
    val = patients[n_train:n_train + n_val]
    test = patients[n_train + n_val:]
    return train, val, test
