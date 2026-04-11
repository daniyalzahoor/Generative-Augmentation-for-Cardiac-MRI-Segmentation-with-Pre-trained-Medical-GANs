"""
demo_inference.py - Quick demonstration of CardiacSeg AI segmentation.

Works WITHOUT needing the ACDC dataset or a trained model.
Uses procedurally generated synthetic cardiac MRI data.

Usage:
    python ml/demo_inference.py
    python ml/demo_inference.py --save-dir /tmp/cardiacseg_demo
    python ml/demo_inference.py --n-samples 5
"""

import argparse
import base64
import io
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

BASE_DIR = Path(__file__).parent.resolve()
sys.path.insert(0, str(BASE_DIR))
import config


# -----------------------------------------------------------------------------
# Synthetic MRI generation
# -----------------------------------------------------------------------------

def generate_test_image(seed: int = 42) -> tuple:
    """
    Generate a realistic synthetic cardiac MRI slice.
    Returns (image_array float32, gt_mask int64).
    """
    from data.augmentation import _make_synthetic_cardiac_slice
    import random
    random.seed(seed)
    np.random.seed(seed)
    return _make_synthetic_cardiac_slice(config.IMAGE_SIZE, noise_level=0.08)


# -----------------------------------------------------------------------------
# Demo runner
# -----------------------------------------------------------------------------

def run_demo(
    n_samples: int = 3,
    save_dir: Path = None,
    show_metrics: bool = True,
) -> None:
    print("=" * 60)
    print("CardiacSeg AI - Inference Demo")
    print("=" * 60)
    print(f"Model version: {config.MODEL_VERSION}")
    print(f"Device: {config.DEVICE}")
    print(f"Image size: {config.IMAGE_SIZE}x{config.IMAGE_SIZE}")
    print()

    # Load predictor
    from inference.predictor import CardiacSegmentationPredictor
    predictor = CardiacSegmentationPredictor(
        model_path=config.UNET_MODEL_PATH,
        device=config.DEVICE,
    )
    print(f"Model loaded: {predictor.model_info['num_parameters']:,} parameters")
    print()

    if save_dir is None:
        save_dir = config.RESULTS_DIR / "demo_output"
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    all_metrics = []

    for i in range(n_samples):
        seed = i * 7 + 42
        print(f"--- Sample {i+1}/{n_samples} (seed={seed}) ---")

        # Generate synthetic test image + ground truth
        image, gt_mask = generate_test_image(seed=seed)

        # Run segmentation
        t0 = time.time()
        pred_mask, metrics = predictor.predict(image, ground_truth=gt_mask)
        elapsed = time.time() - t0

        # Print metrics
        if show_metrics:
            print(f"  Processing time: {elapsed*1000:.1f} ms")
            if metrics.get("dice_lv") is not None:
                print(f"  Dice  - LV: {metrics['dice_lv']:.4f} | "
                      f"RV: {metrics['dice_rv']:.4f} | "
                      f"Myo: {metrics['dice_myo']:.4f} | "
                      f"Mean: {metrics['mean_dice']:.4f}")
                print(f"  IoU   - LV: {metrics['iou_lv']:.4f} | "
                      f"RV: {metrics['iou_rv']:.4f} | "
                      f"Myo: {metrics['iou_myo']:.4f} | "
                      f"Mean: {metrics['mean_iou']:.4f}")
            else:
                print(f"  Confidence: {metrics.get('mean_confidence', 'N/A')}")

        # Save images
        # Original image
        img_norm = (image - image.min()) / (image.max() - image.min() + 1e-8)
        img_uint8 = (img_norm * 255).astype(np.uint8)
        PILImage.fromarray(img_uint8, mode="L").save(
            save_dir / f"sample_{i+1:02d}_original.png"
        )

        # Ground truth mask
        _save_coloured_mask(gt_mask, save_dir / f"sample_{i+1:02d}_groundtruth.png")

        # Predicted mask
        _save_coloured_mask(pred_mask, save_dir / f"sample_{i+1:02d}_prediction.png")

        # Overlay
        overlay_b64 = predictor.generate_overlay(image, pred_mask)
        overlay_bytes = base64.b64decode(overlay_b64)
        with open(save_dir / f"sample_{i+1:02d}_overlay.png", "wb") as f:
            f.write(overlay_bytes)

        # Side-by-side comparison
        _save_comparison(
            image, gt_mask, pred_mask,
            save_dir / f"sample_{i+1:02d}_comparison.png",
            title=f"Sample {i+1} | Mean Dice: {metrics.get('mean_dice', 0):.3f}"
        )

        all_metrics.append(metrics)
        print(f"  Saved to {save_dir}/sample_{i+1:02d}_*.png\n")

    # Summary
    print("=" * 60)
    print("Demo Summary")
    print("=" * 60)
    _print_summary(all_metrics)
    print(f"\nOutput images saved to: {save_dir}")
    print("\nTo start the API server, run: ./start_api.sh")
    print("API docs available at: http://localhost:5000/docs")

    # Generate one synthetic image using VAE
    print("\nGenerating synthetic image via VAE...")
    try:
        syn_b64 = predictor.generate_synthetic_image()
        syn_bytes = base64.b64decode(syn_b64)
        with open(save_dir / "synthetic_generated.png", "wb") as f:
            f.write(syn_bytes)
        print(f"  Saved: {save_dir}/synthetic_generated.png")
    except Exception as e:
        print(f"  VAE generation skipped: {e}")


# -----------------------------------------------------------------------------
# Visualisation helpers
# -----------------------------------------------------------------------------

CLASS_COLORS = {
    0: (30,  30,  30),   # background - dark
    1: (0,   100, 255),  # RV - blue
    2: (0,   220, 80),   # myocardium - green
    3: (255, 50,  50),   # LV - red
}


def _save_coloured_mask(mask: np.ndarray, path: Path):
    h, w = mask.shape
    colour = np.zeros((h, w, 3), dtype=np.uint8)
    for cls, rgb in CLASS_COLORS.items():
        colour[mask == cls] = rgb
    PILImage.fromarray(colour, mode="RGB").save(path)


def _save_comparison(
    image: np.ndarray,
    gt: np.ndarray,
    pred: np.ndarray,
    path: Path,
    title: str = "",
):
    """Create a 3-panel side-by-side: original | GT | prediction."""
    size = config.IMAGE_SIZE
    margin = 4
    total_w = size * 3 + margin * 4
    total_h = size + margin * 2 + 30  # extra for title

    canvas = PILImage.new("RGB", (total_w, total_h), (240, 240, 240))

    # Original
    img_norm = (image - image.min()) / (image.max() - image.min() + 1e-8)
    img_uint8 = (img_norm * 255).astype(np.uint8)
    orig_pil = PILImage.fromarray(img_uint8, mode="L").convert("RGB")
    canvas.paste(orig_pil, (margin, margin + 30))

    # Ground truth
    gt_arr = np.zeros((size, size, 3), dtype=np.uint8)
    for cls, rgb in CLASS_COLORS.items():
        gt_arr[gt == cls] = rgb
    gt_pil = PILImage.fromarray(gt_arr, mode="RGB")
    canvas.paste(gt_pil, (size + margin * 2, margin + 30))

    # Prediction
    pred_arr = np.zeros((size, size, 3), dtype=np.uint8)
    for cls, rgb in CLASS_COLORS.items():
        pred_arr[pred == cls] = rgb
    pred_pil = PILImage.fromarray(pred_arr, mode="RGB")
    canvas.paste(pred_pil, (size * 2 + margin * 3, margin + 30))

    # Add labels
    try:
        from PIL import ImageDraw, ImageFont
        draw = ImageDraw.Draw(canvas)
        draw.text((margin, 8), "Original MRI", fill=(50, 50, 50))
        draw.text((size + margin * 2, 8), "Ground Truth", fill=(50, 50, 50))
        draw.text((size * 2 + margin * 3, 8), "Prediction", fill=(50, 50, 50))
        if title:
            draw.text((total_w // 2 - len(title) * 3, 8), title, fill=(100, 100, 100))
    except Exception:
        pass

    canvas.save(path)


def _print_summary(all_metrics: list):
    dice_lv  = [m["dice_lv"]  for m in all_metrics if m.get("dice_lv")  is not None]
    dice_rv  = [m["dice_rv"]  for m in all_metrics if m.get("dice_rv")  is not None]
    dice_myo = [m["dice_myo"] for m in all_metrics if m.get("dice_myo") is not None]
    mean_d   = [m["mean_dice"] for m in all_metrics if m.get("mean_dice") is not None]
    times    = [m["processing_time"] for m in all_metrics if m.get("processing_time") is not None]

    if mean_d:
        print(f"  Dice  - LV:  {np.mean(dice_lv):.4f} +/- {np.std(dice_lv):.4f}")
        print(f"         RV:  {np.mean(dice_rv):.4f} +/- {np.std(dice_rv):.4f}")
        print(f"         Myo: {np.mean(dice_myo):.4f} +/- {np.std(dice_myo):.4f}")
        print(f"         Mean:{np.mean(mean_d):.4f} +/- {np.std(mean_d):.4f}")
    if times:
        print(f"  Avg processing time: {np.mean(times)*1000:.1f} ms")

    # Colour legend
    print("\n  Segmentation colour legend:")
    print("    Red:   Left Ventricle (LV)")
    print("    Blue:  Right Ventricle (RV)")
    print("    Green: Myocardium")
    print("    Black: Background")


# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="CardiacSeg AI - Quick inference demo (no dataset needed)"
    )
    parser.add_argument("--n-samples", type=int, default=3, help="Number of demo samples")
    parser.add_argument("--save-dir",  type=str, default=None, help="Directory to save output images")
    parser.add_argument("--no-metrics", action="store_true", help="Suppress metrics output")
    args = parser.parse_args()

    run_demo(
        n_samples=args.n_samples,
        save_dir=Path(args.save_dir) if args.save_dir else None,
        show_metrics=not args.no_metrics,
    )