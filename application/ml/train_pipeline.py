"""
train_pipeline.py - Master training script for the CardiacSeg AI pipeline.

Steps:
  1. Check ACDC data availability
  2. Preprocess data
  3. Train VAE
  4. Train / fine-tune GAN
  5. Generate synthetic augmentation images
  6. Train U-Net on real data (baseline)
  7. Train U-Net on real + synthetic data (augmented)
  8. Evaluate both, compare Dice/IoU
  9. Save final metrics to ml/results/metrics.json
 10. Print summary report
"""

import argparse
import json
import sys
import time
from pathlib import Path

# Add ml/ to path
BASE_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BASE_DIR))
import config


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(
        description="CardiacSeg AI - Full Training Pipeline"
    )
    parser.add_argument("--skip-preprocess",  action="store_true", help="Skip preprocessing step")
    parser.add_argument("--skip-vae",         action="store_true", help="Skip VAE training")
    parser.add_argument("--skip-gan",         action="store_true", help="Skip GAN training")
    parser.add_argument("--skip-synthetic",   action="store_true", help="Skip synthetic generation")
    parser.add_argument("--skip-segmentation",action="store_true", help="Skip U-Net training")
    parser.add_argument("--vae-epochs",   type=int, default=config.VAE_EPOCHS)
    parser.add_argument("--gan-epochs",   type=int, default=config.GAN_EPOCHS)
    parser.add_argument("--unet-epochs",  type=int, default=config.UNET_EPOCHS)
    parser.add_argument("--device",       type=str, default=config.DEVICE)
    return parser.parse_args()


# -----------------------------------------------------------------------------
# Step 1: Check data
# -----------------------------------------------------------------------------

def step_check_data() -> bool:
    print("\n" + "="*60)
    print("Step 1: Checking ACDC data")
    print("="*60)

    if not config.DATA_DIR.exists() or not any(config.DATA_DIR.iterdir()):
        print(f"\n[WARNING] ACDC data not found at: {config.DATA_DIR}")
        print("\nTo obtain the ACDC dataset:")
        print("  1. Visit https://www.creatis.insa-lyon.fr/Challenge/acdc/")
        print("  2. Register and download the training data")
        print("  3. Extract to:", config.DATA_DIR)
        print("  4. Expected structure: <DATA_DIR>/patient001/patient001_frame01.nii.gz")
        print("\nAlternative - Medical Segmentation Decathlon (cardiac subset):")
        print("  python ml/download_data.py")
        print("\nThe pipeline will use SYNTHETIC DATA for training (demonstration mode).")
        return False

    patients = list(config.DATA_DIR.glob("patient*"))
    print(f"Found {len(patients)} patient directories at {config.DATA_DIR}")
    return True


# -----------------------------------------------------------------------------
# Step 2: Preprocess
# -----------------------------------------------------------------------------

def step_preprocess(has_data: bool):
    print("\n" + "="*60)
    print("Step 2: Preprocessing data")
    print("="*60)

    if not has_data:
        print("Skipping preprocessing (no real ACDC data). Synthetic data will be used.")
        return

    split_json = config.PROCESSED_DIR / "split.json"
    if split_json.exists():
        print(f"Preprocessed data already exists at {config.PROCESSED_DIR}. Skipping.")
        return

    from data.preprocess import preprocess_dataset
    stats = preprocess_dataset()
    print(f"Preprocessed: {stats}")


# -----------------------------------------------------------------------------
# Step 3: Train VAE
# -----------------------------------------------------------------------------

def step_train_vae(args) -> dict:
    print("\n" + "="*60)
    print("Step 3: Training VAE")
    print("="*60)

    if config.VAE_MODEL_PATH.exists():
        print(f"VAE checkpoint already exists at {config.VAE_MODEL_PATH}.")
        ans = input("Re-train? (y/N): ").strip().lower()
        if ans != "y":
            print("Skipping VAE training.")
            return {}

    from training.train_vae import train_vae
    return train_vae(epochs=args.vae_epochs, device=args.device)


# -----------------------------------------------------------------------------
# Step 4: Train GAN
# -----------------------------------------------------------------------------

def step_train_gan(args) -> dict:
    print("\n" + "="*60)
    print("Step 4: Training / fine-tuning GAN")
    print("="*60)

    if config.GAN_MODEL_PATH.exists():
        print(f"GAN checkpoint already exists at {config.GAN_MODEL_PATH}.")
        ans = input("Re-train? (y/N): ").strip().lower()
        if ans != "y":
            print("Skipping GAN training.")
            return {}

    from training.train_gan import train_gan
    return train_gan(epochs=args.gan_epochs, device=args.device)


# -----------------------------------------------------------------------------
# Step 5: Generate synthetic images
# -----------------------------------------------------------------------------

def step_generate_synthetic(args):
    print("\n" + "="*60)
    print("Step 5: Generating synthetic augmentation images")
    print("="*60)

    existing = list(config.SYNTHETIC_DIR.glob("*_image.npy"))
    if existing:
        print(f"Found {len(existing)} synthetic images at {config.SYNTHETIC_DIR}.")
        ans = input("Re-generate? (y/N): ").strip().lower()
        if ans != "y":
            print("Skipping synthetic generation.")
            return

    from data.augmentation import generate_synthetic_images
    n = generate_synthetic_images(device=args.device)
    print(f"Generated {n} synthetic images.")


# -----------------------------------------------------------------------------
# Step 6 & 7: Train U-Net
# -----------------------------------------------------------------------------

def step_train_segmentation(args) -> dict:
    print("\n" + "="*60)
    print("Steps 6-7: Training U-Net (baseline + augmented)")
    print("="*60)

    from training.train_segmentation import train_segmentation
    return train_segmentation(epochs=args.unet_epochs, device=args.device)


# -----------------------------------------------------------------------------
# Step 8-10: Load & print results
# -----------------------------------------------------------------------------

def step_summary():
    print("\n" + "="*60)
    print("Final Summary Report")
    print("="*60)

    if not config.METRICS_JSON_PATH.exists():
        print("No metrics file found. Run the full pipeline first.")
        return

    with open(config.METRICS_JSON_PATH) as f:
        metrics = json.load(f)

    baseline  = metrics.get("baseline",  {})
    augmented = metrics.get("augmented", {})
    best_model = metrics.get("best_model", "augmented")

    def _get_dice(results):
        tm = results.get("test_metrics", {})
        return {
            "mean": tm.get("mean_dice", 0),
            "lv":   tm.get("dice_lv",   0),
            "rv":   tm.get("dice_rv",   0),
            "myo":  tm.get("dice_myo",  0),
        }

    b = _get_dice(baseline)
    a = _get_dice(augmented)

    print(f"\nCardiacSeg AI - {config.MODEL_VERSION}")
    print(f"Dataset:  {config.DATASET_NAME}")
    print(f"{'-'*50}")
    print(f"{'Metric':<20} {'Baseline':>10} {'Augmented':>12} {'Δ':>8}")
    print(f"{'-'*50}")
    for key in ["mean", "lv", "rv", "myo"]:
        label = f"Dice {key.upper()}" if key != "mean" else "Mean Dice"
        delta = a[key] - b[key]
        print(f"{label:<20} {b[key]:>10.4f} {a[key]:>12.4f} {delta:>+8.4f}")
    print(f"{'-'*50}")
    print(f"\nBest model: {best_model}")
    print(f"Metrics file: {config.METRICS_JSON_PATH}")

    if config.QUALITY_FLAGS_PATH.exists():
        with open(config.QUALITY_FLAGS_PATH) as f:
            flags = json.load(f)
        if flags.get("vae_poor_quality"):
            print("\n[NOTE] VAE reconstruction quality was below threshold.")
            print("       Consider re-training with more data or increased epochs.")


# -----------------------------------------------------------------------------
# Main
# -----------------------------------------------------------------------------

def main():
    args = parse_args()
    t_total = time.time()

    print("\n" + "="*60)
    print("CardiacSeg AI - Full Training Pipeline")
    print(f"Device: {args.device}")
    print("="*60)

    # Step 1
    has_data = step_check_data()

    # Step 2
    if not args.skip_preprocess:
        step_preprocess(has_data)
    else:
        print("\n[SKIP] Preprocessing")

    # Step 3
    if not args.skip_vae:
        vae_results = step_train_vae(args)
    else:
        print("\n[SKIP] VAE training")
        vae_results = {}

    # Step 4
    if not args.skip_gan:
        gan_results = step_train_gan(args)
    else:
        print("\n[SKIP] GAN training")
        gan_results = {}

    # Step 5
    if not args.skip_synthetic:
        step_generate_synthetic(args)
    else:
        print("\n[SKIP] Synthetic generation")

    # Steps 6-8
    if not args.skip_segmentation:
        seg_results = step_train_segmentation(args)
    else:
        print("\n[SKIP] Segmentation training")
        seg_results = {}

    # Summary
    step_summary()

    elapsed = time.time() - t_total
    print(f"\nTotal pipeline time: {elapsed/3600:.1f}h ({elapsed:.0f}s)")
    print("Pipeline complete!")


if __name__ == "__main__":
    main()