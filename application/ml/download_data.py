"""
download_data.py - Dataset setup helper.

ACDC requires registration. This script provides:
  1. Instructions for the official ACDC dataset
  2. Automatic download of the Medical Segmentation Decathlon
     Task02_Heart dataset (freely available, cardiac subset)
     which can serve as a substitute for development/testing.
"""

import argparse
import os
import sys
import tarfile
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

BASE_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BASE_DIR))
import config


# -----------------------------------------------------------------------------
# Progress callback
# -----------------------------------------------------------------------------

def _progress(block_num, block_size, total_size):
    downloaded = block_num * block_size
    pct = min(100, downloaded * 100 / total_size) if total_size > 0 else 0
    bar = "█" * int(pct / 2) + "░" * (50 - int(pct / 2))
    print(f"\r  [{bar}] {pct:.1f}%  ({downloaded/(1024**2):.1f} MB)", end="", flush=True)


# -----------------------------------------------------------------------------
# ACDC instructions
# -----------------------------------------------------------------------------

ACDC_INSTRUCTIONS = """
+-==============================================================-+
|         ACDC Dataset - Official Download Instructions        |
+-==============================================================-+

The ACDC (Automated Cardiac Diagnosis Challenge) dataset requires
free registration before download.

Steps:
  1. Visit: https://www.creatis.insa-lyon.fr/Challenge/acdc/
  2. Click "Database" -> "Register" or "Download"
  3. Fill in the registration form (name, institution, email)
  4. You will receive a download link by email

Dataset details:
  - 100 patients (training set)
  - 5 pathology classes: NOR, DCM, HCM, MINF, RV
  - End-Diastole (ED) and End-Systole (ES) phases
  - NIfTI format (.nii.gz)
  - Annotations: LV, RV, and myocardium

After download, extract to:
  {data_dir}

Expected structure:
  {data_dir}/
    patient001/
      patient001_frame01.nii.gz
      patient001_frame01_gt.nii.gz
      Info.cfg
    patient002/
      ...

Then run: python ml/train_pipeline.py
"""


# -----------------------------------------------------------------------------
# Medical Segmentation Decathlon - Task02_Heart
# -----------------------------------------------------------------------------

MSD_TASK02_URL = (
    "https://medicaldecathlon.com/dataaws/"
    "Task02_Heart.tar"
)

# Official Google Drive mirror (smaller test subset available via HuggingFace)
HF_CARDIAC_URL = "https://huggingface.co/datasets/nielsr/acdc-cardiac-mri-demo/resolve/main/demo_data.zip"


def download_msd_heart(output_dir: Path = None):
    """
    Download Medical Segmentation Decathlon Task02_Heart.
    This is a freely available cardiac MRI dataset with left-atrium annotations.
    Note: It only annotates the left atrium, not LV/RV/Myo as in ACDC.
    Useful for initial pipeline testing.
    """
    if output_dir is None:
        output_dir = BASE_DIR / "data" / "msd_heart"
    output_dir.mkdir(parents=True, exist_ok=True)

    tar_path = output_dir / "Task02_Heart.tar"
    if tar_path.exists():
        print(f"Archive already exists: {tar_path}")
    else:
        print(f"Downloading Medical Segmentation Decathlon Task02_Heart...")
        print(f"  URL: {MSD_TASK02_URL}")
        print(f"  Destination: {tar_path}")
        print("  (This may take a while - ~1.5 GB)")
        try:
            urlretrieve(MSD_TASK02_URL, tar_path, _progress)
            print()
        except Exception as e:
            print(f"\nDownload failed: {e}")
            print("Please download manually from https://medicaldecathlon.com/")
            return

    print(f"\nExtracting...")
    with tarfile.open(tar_path) as tf:
        tf.extractall(output_dir)
    print(f"Extracted to: {output_dir}")
    print("\nNote: MSD Task02_Heart annotates the left atrium only.")
    print("For full LV/RV/Myocardium annotation, use the ACDC dataset.")


def download_demo_data(output_dir: Path = None):
    """
    Download a small HuggingFace demo subset of cardiac MRI data.
    Useful for quick API testing without the full ACDC dataset.
    """
    if output_dir is None:
        output_dir = config.DATA_DIR
    output_dir.mkdir(parents=True, exist_ok=True)

    try:
        from huggingface_hub import snapshot_download
        print("Downloading demo cardiac MRI data from HuggingFace...")
        local_dir = snapshot_download(
            repo_id="nielsr/acdc-cardiac-mri-demo",
            repo_type="dataset",
            local_dir=str(output_dir / "demo"),
            local_dir_use_symlinks=False,
        )
        print(f"Downloaded to: {local_dir}")
        print("Note: This is a demo subset only. For full training, use the ACDC dataset.")
    except Exception as e:
        print(f"HuggingFace download failed: {e}")
        print("Generating synthetic demo data instead...")
        _create_synthetic_demo_data(output_dir)


def _create_synthetic_demo_data(output_dir: Path):
    """
    Create minimal synthetic ACDC-format data for pipeline testing.
    Generates 5 fake patients with proper directory structure.
    """
    import numpy as np
    import nibabel as nib
    import random

    print(f"Creating synthetic demo data at {output_dir}...")

    for i in range(1, 6):
        patient_id = f"patient{i:03d}"
        patient_dir = output_dir / patient_id
        patient_dir.mkdir(exist_ok=True)

        # Info.cfg
        ed_frame = 1
        es_frame = random.randint(7, 12)
        with open(patient_dir / "Info.cfg", "w") as f:
            f.write(f"ED: {ed_frame}\nES: {es_frame}\n")

        # Create ED and ES volumes
        for frame_num in [ed_frame, es_frame]:
            shape = (random.randint(200, 260), random.randint(200, 260), random.randint(8, 12))

            # Image volume
            image = np.random.normal(100, 30, shape).astype(np.float32)
            # Add elliptical structures for cardiac anatomy
            cx, cy = shape[0]//2, shape[1]//2
            Y, X = np.mgrid[:shape[0], :shape[1]]
            for z in range(shape[2]):
                lv = ((X - cx)**2 / 30**2 + (Y - cy)**2 / 25**2) <= 1
                image[:, :, z][lv] = 250.0

            nii = nib.Nifti1Image(image, np.eye(4))
            nib.save(nii, patient_dir / f"{patient_id}_frame{frame_num:02d}.nii.gz")

            # Segmentation mask
            mask = np.zeros(shape, dtype=np.int16)
            for z in range(shape[2]):
                lv   = ((X - cx)**2 / 28**2 + (Y - cy)**2 / 23**2) <= 1
                myo  = ((X - cx)**2 / 38**2 + (Y - cy)**2 / 33**2) <= 1
                rv   = ((X - (cx+50))**2 / 35**2 + (Y - cy)**2 / 30**2) <= 1
                mask[:, :, z][rv]  = 1
                mask[:, :, z][myo] = 2
                mask[:, :, z][lv]  = 3

            nii_gt = nib.Nifti1Image(mask, np.eye(4))
            nib.save(nii_gt, patient_dir / f"{patient_id}_frame{frame_num:02d}_gt.nii.gz")

        print(f"  Created {patient_id}")

    print(f"\nSynthetic demo data created: 5 patients at {output_dir}")
    print("Run: python ml/train_pipeline.py")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="CardiacSeg AI - Data Download Helper")
    parser.add_argument(
        "mode",
        choices=["acdc-info", "msd-heart", "demo", "synthetic"],
        default="acdc-info",
        nargs="?",
        help=(
            "acdc-info: print ACDC download instructions\n"
            "msd-heart: download MSD Task02_Heart (~1.5 GB)\n"
            "demo:      download small HuggingFace demo data\n"
            "synthetic: create synthetic demo patients locally (no internet)"
        ),
    )
    args = parser.parse_args()

    if args.mode == "acdc-info":
        print(ACDC_INSTRUCTIONS.format(data_dir=config.DATA_DIR))

    elif args.mode == "msd-heart":
        download_msd_heart()

    elif args.mode == "demo":
        download_demo_data()

    elif args.mode == "synthetic":
        _create_synthetic_demo_data(config.DATA_DIR)


if __name__ == "__main__":
    main()
