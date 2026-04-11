"""
train_segmentation.py - U-Net segmentation training.

Pipeline:
  1. Train CardiacUNet on REAL data only (baseline)
  2. Train CardiacUNet on REAL + SYNTHETIC data (our augmented model)
  3. Evaluate both on test set and compare Dice/IoU scores
  4. Save best model to config.UNET_MODEL_PATH
  5. Write comparison metrics to config.METRICS_JSON_PATH
"""

import json
import time
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, ConcatDataset, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config
from models.unet import CardiacUNet, SegmentationLoss
from evaluation.metrics import dice_coefficient, iou_score, evaluate_model


# -----------------------------------------------------------------------------
# DataLoader helpers
# -----------------------------------------------------------------------------

def _make_real_loaders() -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train/val/test loaders from preprocessed real data."""
    split_json = config.PROCESSED_DIR / "split.json"
    if split_json.exists():
        try:
            from data.preprocess import PreprocessedSliceDataset
            train_ds = PreprocessedSliceDataset(config.PROCESSED_DIR, "train", augment=True)
            val_ds   = PreprocessedSliceDataset(config.PROCESSED_DIR, "val",   augment=False)
            test_ds  = PreprocessedSliceDataset(config.PROCESSED_DIR, "test",  augment=False)
            if len(train_ds) > 0:
                print(f"Real data: {len(train_ds)} train / {len(val_ds)} val / {len(test_ds)} test")
                return (
                    DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
                               num_workers=config.NUM_WORKERS, drop_last=True, pin_memory=config.PIN_MEMORY),
                    DataLoader(val_ds,   batch_size=config.BATCH_SIZE, shuffle=False,
                               num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY),
                    DataLoader(test_ds,  batch_size=config.BATCH_SIZE, shuffle=False,
                               num_workers=config.NUM_WORKERS, pin_memory=config.PIN_MEMORY),
                )
        except Exception as e:
            print(f"Real data error: {e}")

    return _make_synthetic_loaders()


def _make_synthetic_loaders(
    n_train: int = 800, n_val: int = 150, n_test: int = 150
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    from data.augmentation import _make_synthetic_cardiac_slice
    print(f"Synthetic data: {n_train} train / {n_val} val / {n_test} test")

    def _make_ds(n):
        imgs, masks = [], []
        for _ in range(n):
            img, mask = _make_synthetic_cardiac_slice(config.IMAGE_SIZE)
            imgs.append(torch.from_numpy(img).unsqueeze(0).float())
            masks.append(torch.from_numpy(mask).long())
        return TensorDataset(torch.stack(imgs), torch.stack(masks))

    return (
        DataLoader(_make_ds(n_train), batch_size=config.BATCH_SIZE, shuffle=True, drop_last=True),
        DataLoader(_make_ds(n_val),   batch_size=config.BATCH_SIZE, shuffle=False),
        DataLoader(_make_ds(n_test),  batch_size=config.BATCH_SIZE, shuffle=False),
    )


def _load_synthetic_dataset():
    """Load saved synthetic .npy files if available."""
    syn_dir = config.SYNTHETIC_DIR
    if not syn_dir.exists():
        return None
    img_paths = sorted(syn_dir.glob("*_image.npy"))
    if not img_paths:
        return None

    imgs, masks = [], []
    for ip in img_paths:
        mp = syn_dir / ip.name.replace("_image.npy", "_mask.npy")
        if not mp.exists():
            continue
        imgs.append(torch.from_numpy(np.load(ip)).unsqueeze(0).float())
        masks.append(torch.from_numpy(np.load(mp)).long())
    if not imgs:
        return None
    print(f"Loaded {len(imgs)} synthetic images from {syn_dir}")
    return TensorDataset(torch.stack(imgs), torch.stack(masks))


# -----------------------------------------------------------------------------
# Training helpers
# -----------------------------------------------------------------------------

def _train_epoch(
    model: CardiacUNet,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    criterion: SegmentationLoss,
    device: str,
) -> Dict[str, float]:
    model.train()
    total_loss = 0.0
    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        optimizer.zero_grad()
        logits = model(images)
        loss = criterion(logits, masks)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return {"loss": total_loss / len(loader)}


@torch.no_grad()
def _validate(
    model: CardiacUNet,
    loader: DataLoader,
    criterion: SegmentationLoss,
    device: str,
) -> Dict[str, float]:
    model.eval()
    total_loss = 0.0
    dice_lv_sum = dice_rv_sum = dice_myo_sum = 0.0
    n_batches = 0

    for images, masks in loader:
        images, masks = images.to(device), masks.to(device)
        logits = model(images)
        loss = criterion(logits, masks)
        total_loss += loss.item()

        preds = logits.argmax(dim=1)
        dice_lv_sum  += dice_coefficient(preds, masks, class_idx=3)
        dice_rv_sum  += dice_coefficient(preds, masks, class_idx=1)
        dice_myo_sum += dice_coefficient(preds, masks, class_idx=2)
        n_batches += 1

    n = max(n_batches, 1)
    return {
        "val_loss":    total_loss / n,
        "dice_lv":     dice_lv_sum  / n,
        "dice_rv":     dice_rv_sum  / n,
        "dice_myo":    dice_myo_sum / n,
        "mean_dice":   (dice_lv_sum + dice_rv_sum + dice_myo_sum) / (3 * n),
    }


# -----------------------------------------------------------------------------
# Full training run (one model)
# -----------------------------------------------------------------------------

def _run_training(
    tag: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    save_path: Path,
    epochs: int = config.UNET_EPOCHS,
    device: str = config.DEVICE,
    patience: int = config.UNET_EARLY_STOPPING_PATIENCE,
) -> Dict:
    print(f"\n{'='*60}")
    print(f"Training U-Net [{tag}]")
    print(f"{'='*60}")

    model = CardiacUNet(
        in_channels=config.IMAGE_CHANNELS,
        num_classes=config.NUM_CLASSES,
        base_channels=config.UNET_BASE_CHANNELS,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Parameters: {n_params:,}")

    criterion = SegmentationLoss(
        num_classes=config.NUM_CLASSES,
        ce_weight=config.UNET_CE_WEIGHT,
        dice_weight=config.UNET_DICE_WEIGHT,
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.UNET_LEARNING_RATE,
        weight_decay=config.UNET_WEIGHT_DECAY,
    )
    scheduler = ReduceLROnPlateau(
        optimizer,
        mode="max",
        patience=config.UNET_LR_SCHEDULER_PATIENCE,
        factor=config.UNET_LR_SCHEDULER_FACTOR,
        verbose=True,
    )

    best_dice = 0.0
    epochs_no_improve = 0
    history = []
    start_time = time.time()

    for epoch in range(1, epochs + 1):
        train_metrics = _train_epoch(model, train_loader, optimizer, criterion, device)
        val_metrics   = _validate(model, val_loader, criterion, device)
        scheduler.step(val_metrics["mean_dice"])

        row = {"epoch": epoch, **train_metrics, **val_metrics}
        history.append(row)

        if epoch % 10 == 0 or epoch == 1:
            print(
                f"Epoch {epoch:4d}/{epochs} | "
                f"Loss {train_metrics['loss']:.4f} | "
                f"Val Loss {val_metrics['val_loss']:.4f} | "
                f"Dice LV {val_metrics['dice_lv']:.3f} | "
                f"RV {val_metrics['dice_rv']:.3f} | "
                f"Myo {val_metrics['dice_myo']:.3f} | "
                f"Mean {val_metrics['mean_dice']:.3f}"
            )

        if val_metrics["mean_dice"] > best_dice:
            best_dice = val_metrics["mean_dice"]
            epochs_no_improve = 0
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_metrics": val_metrics,
                    "tag": tag,
                },
                save_path,
            )
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= patience:
                print(f"Early stopping at epoch {epoch} (no improvement for {patience} epochs)")
                break

    elapsed = time.time() - start_time
    print(f"\nBest val mean Dice: {best_dice:.4f} ({elapsed:.1f}s)")

    # -- Load best model and evaluate on test set -----------------------------
    ckpt = torch.load(save_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    test_metrics = evaluate_model(model, test_loader, device)
    print(f"Test results ({tag}):")
    for k, v in test_metrics.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")

    # Save history
    hist_path = config.RESULTS_DIR / f"unet_{tag.lower().replace(' ', '_')}_history.json"
    with open(hist_path, "w") as f:
        json.dump(history, f, indent=2)

    return {
        "tag": tag,
        "best_val_dice": best_dice,
        "test_metrics": test_metrics,
        "elapsed_seconds": elapsed,
        "epochs_trained": len(history),
        "model_path": str(save_path),
    }


# -----------------------------------------------------------------------------
# Main entry point
# -----------------------------------------------------------------------------

def train_segmentation(
    epochs: int = config.UNET_EPOCHS,
    device: str = config.DEVICE,
) -> Dict:
    print("=" * 60)
    print("Cardiac U-Net Segmentation Training")
    print("=" * 60)
    print(f"Device: {device}  |  Max epochs per run: {epochs}")

    train_loader, val_loader, test_loader = _make_real_loaders()

    # -- Run 1: Baseline (real data only) -------------------------------------
    baseline_results = _run_training(
        tag="baseline",
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        save_path=config.UNET_BASELINE_PATH,
        epochs=epochs,
        device=device,
    )

    # -- Augment training set with synthetic images ----------------------------
    syn_ds = _load_synthetic_dataset()
    if syn_ds is not None:
        print(f"\nAugmenting training set with {len(syn_ds)} synthetic images...")
        # Combine real and synthetic datasets
        try:
            from data.preprocess import PreprocessedSliceDataset
            real_train_ds = PreprocessedSliceDataset(config.PROCESSED_DIR, "train", augment=True)
            combined = ConcatDataset([real_train_ds, syn_ds])
        except Exception:
            combined = syn_ds
        aug_train_loader = DataLoader(
            combined, batch_size=config.BATCH_SIZE, shuffle=True,
            num_workers=config.NUM_WORKERS, drop_last=True,
        )
    else:
        print("\nNo synthetic data found - generating on-the-fly for augmented run...")
        from data.augmentation import _make_synthetic_cardiac_slice
        extra_imgs, extra_masks = [], []
        for _ in range(200):
            img, mask = _make_synthetic_cardiac_slice(config.IMAGE_SIZE)
            extra_imgs.append(torch.from_numpy(img).unsqueeze(0).float())
            extra_masks.append(torch.from_numpy(mask).long())
        extra_ds = TensorDataset(torch.stack(extra_imgs), torch.stack(extra_masks))
        # Combine with original training loader's dataset
        combined = ConcatDataset([train_loader.dataset, extra_ds])
        aug_train_loader = DataLoader(
            combined, batch_size=config.BATCH_SIZE, shuffle=True, drop_last=True
        )

    # -- Run 2: Augmented (real + synthetic) ----------------------------------
    augmented_results = _run_training(
        tag="augmented",
        train_loader=aug_train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        save_path=config.UNET_AUGMENTED_PATH,
        epochs=epochs,
        device=device,
    )

    # -- Copy best model as primary UNET checkpoint ---------------------------
    best_results = (
        augmented_results
        if augmented_results["best_val_dice"] >= baseline_results["best_val_dice"]
        else baseline_results
    )
    import shutil
    shutil.copy2(best_results["model_path"], config.UNET_MODEL_PATH)
    print(f"\nBest model ({best_results['tag']}) saved -> {config.UNET_MODEL_PATH}")

    # -- Comparison summary ----------------------------------------------------
    baseline_dice  = baseline_results["test_metrics"].get("mean_dice", 0)
    augmented_dice = augmented_results["test_metrics"].get("mean_dice", 0)
    improvement = augmented_dice - baseline_dice

    print("\n" + "=" * 60)
    print("COMPARISON: Baseline vs. Augmented")
    print("=" * 60)
    print(f"  Baseline  mean Dice:  {baseline_dice:.4f}")
    print(f"  Augmented mean Dice:  {augmented_dice:.4f}")
    print(f"  Improvement:          {improvement:+.4f} "
          f"({'better' if improvement > 0 else 'no improvement'})")

    comparison = {
        "baseline":  baseline_results,
        "augmented": augmented_results,
        "improvement_mean_dice": improvement,
        "best_model": best_results["tag"],
    }

    # Save comparison metrics
    with open(config.METRICS_JSON_PATH, "w") as f:
        json.dump(comparison, f, indent=2, default=str)
    print(f"\nMetrics saved -> {config.METRICS_JSON_PATH}")

    # Update quality flags
    flags = {}
    if config.QUALITY_FLAGS_PATH.exists():
        with open(config.QUALITY_FLAGS_PATH) as f:
            flags = json.load(f)
    flags.update({
        "unet_training_complete": True,
        "baseline_mean_dice": baseline_dice,
        "augmented_mean_dice": augmented_dice,
        "improvement_mean_dice": improvement,
        "best_model": best_results["tag"],
    })
    with open(config.QUALITY_FLAGS_PATH, "w") as f:
        json.dump(flags, f, indent=2)

    return comparison


if __name__ == "__main__":
    results = train_segmentation()