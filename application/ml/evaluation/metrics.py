"""
evaluation/metrics.py - Evaluation metrics for cardiac segmentation.

Functions:
  dice_coefficient(pred, target, class_idx)  -> float
  iou_score(pred, target, class_idx)         -> float
  evaluate_model(model, dataloader, device)  -> dict
"""

from typing import Dict, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import config


# -----------------------------------------------------------------------------
# Core metric functions
# -----------------------------------------------------------------------------

def dice_coefficient(
    pred: torch.Tensor,
    target: torch.Tensor,
    class_idx: int,
    smooth: float = 1e-5,
) -> float:
    """
    Compute Dice coefficient for a single class.

    Args:
        pred:       (B, H, W) integer class predictions
        target:     (B, H, W) integer ground truth labels
        class_idx:  class index to evaluate (1=RV, 2=Myo, 3=LV)
        smooth:     Laplace smoothing to avoid division by zero

    Returns:
        Dice coefficient as a Python float in [0, 1]
    """
    pred_bin   = (pred == class_idx).float()
    target_bin = (target == class_idx).float()
    inter = (pred_bin * target_bin).sum()
    union = pred_bin.sum() + target_bin.sum()
    dice = (2.0 * inter + smooth) / (union + smooth)
    return dice.item()


def iou_score(
    pred: torch.Tensor,
    target: torch.Tensor,
    class_idx: int,
    smooth: float = 1e-5,
) -> float:
    """
    Compute Intersection-over-Union (Jaccard) for a single class.

    Args:
        pred:       (B, H, W) integer class predictions
        target:     (B, H, W) integer ground truth labels
        class_idx:  class index to evaluate
        smooth:     Laplace smoothing

    Returns:
        IoU score as a Python float in [0, 1]
    """
    pred_bin   = (pred == class_idx).float()
    target_bin = (target == class_idx).float()
    inter = (pred_bin * target_bin).sum()
    union = pred_bin.sum() + target_bin.sum() - inter
    iou = (inter + smooth) / (union + smooth)
    return iou.item()


def hausdorff_distance_95(
    pred: np.ndarray,
    target: np.ndarray,
    class_idx: int,
) -> float:
    """
    95th-percentile Hausdorff distance (requires scipy).
    Falls back to 0.0 if no foreground pixels found.
    """
    try:
        from scipy.ndimage import distance_transform_edt
        pred_bin   = (pred == class_idx).astype(bool)
        target_bin = (target == class_idx).astype(bool)

        if pred_bin.sum() == 0 or target_bin.sum() == 0:
            return 0.0

        # Distances from pred surface to target and vice-versa
        dt_pred   = distance_transform_edt(~pred_bin)
        dt_target = distance_transform_edt(~target_bin)

        d_pred_to_target = dt_target[pred_bin]
        d_target_to_pred = dt_pred[target_bin]

        all_distances = np.concatenate([d_pred_to_target, d_target_to_pred])
        return float(np.percentile(all_distances, 95))
    except Exception:
        return 0.0


def precision_recall(
    pred: torch.Tensor,
    target: torch.Tensor,
    class_idx: int,
    smooth: float = 1e-5,
) -> tuple:
    """Returns (precision, recall) for a single class."""
    pred_bin   = (pred == class_idx).float()
    target_bin = (target == class_idx).float()
    tp = (pred_bin * target_bin).sum()
    fp = (pred_bin * (1 - target_bin)).sum()
    fn = ((1 - pred_bin) * target_bin).sum()
    precision = (tp + smooth) / (tp + fp + smooth)
    recall    = (tp + smooth) / (tp + fn + smooth)
    return precision.item(), recall.item()


# -----------------------------------------------------------------------------
# Model-level evaluation
# -----------------------------------------------------------------------------

@torch.no_grad()
def evaluate_model(
    model: torch.nn.Module,
    dataloader,
    device: str = config.DEVICE,
    compute_hausdorff: bool = False,
) -> Dict[str, float]:
    """
    Evaluate a segmentation model on a dataloader.

    Returns a dict with per-class and aggregate metrics:
        dice_lv, dice_rv, dice_myo
        iou_lv,  iou_rv,  iou_myo
        mean_dice, mean_iou
        (optional) hd95_lv, hd95_rv, hd95_myo
    """
    model.eval()
    model.to(device)

    sums = {
        "dice_lv": 0.0, "dice_rv": 0.0, "dice_myo": 0.0,
        "iou_lv":  0.0, "iou_rv":  0.0, "iou_myo":  0.0,
        "hd95_lv": 0.0, "hd95_rv": 0.0, "hd95_myo": 0.0,
        "prec_lv": 0.0, "prec_rv": 0.0, "prec_myo": 0.0,
        "rec_lv":  0.0, "rec_rv":  0.0, "rec_myo":  0.0,
    }
    n_batches = 0

    for batch in dataloader:
        images, masks = batch[0].to(device), batch[1].to(device)
        logits = model(images)
        preds = logits.argmax(dim=1)

        # Dice
        sums["dice_lv"]  += dice_coefficient(preds, masks, class_idx=3)
        sums["dice_rv"]  += dice_coefficient(preds, masks, class_idx=1)
        sums["dice_myo"] += dice_coefficient(preds, masks, class_idx=2)

        # IoU
        sums["iou_lv"]  += iou_score(preds, masks, class_idx=3)
        sums["iou_rv"]  += iou_score(preds, masks, class_idx=1)
        sums["iou_myo"] += iou_score(preds, masks, class_idx=2)

        # Precision / Recall
        p_lv, r_lv   = precision_recall(preds, masks, class_idx=3)
        p_rv, r_rv   = precision_recall(preds, masks, class_idx=1)
        p_myo, r_myo = precision_recall(preds, masks, class_idx=2)
        sums["prec_lv"] += p_lv;   sums["rec_lv"] += r_lv
        sums["prec_rv"] += p_rv;   sums["rec_rv"] += r_rv
        sums["prec_myo"] += p_myo; sums["rec_myo"] += r_myo

        # Hausdorff (optional, slow)
        if compute_hausdorff:
            preds_np = preds.cpu().numpy()
            masks_np = masks.cpu().numpy()
            sums["hd95_lv"]  += hausdorff_distance_95(preds_np, masks_np, 3)
            sums["hd95_rv"]  += hausdorff_distance_95(preds_np, masks_np, 1)
            sums["hd95_myo"] += hausdorff_distance_95(preds_np, masks_np, 2)

        n_batches += 1

    n = max(n_batches, 1)
    metrics = {k: v / n for k, v in sums.items()}

    # Aggregate
    metrics["mean_dice"] = (metrics["dice_lv"] + metrics["dice_rv"] + metrics["dice_myo"]) / 3
    metrics["mean_iou"]  = (metrics["iou_lv"]  + metrics["iou_rv"]  + metrics["iou_myo"]) / 3
    if compute_hausdorff:
        metrics["mean_hd95"] = (metrics["hd95_lv"] + metrics["hd95_rv"] + metrics["hd95_myo"]) / 3

    return metrics


# -----------------------------------------------------------------------------
# Batch-level helper (used in inference)
# -----------------------------------------------------------------------------

def compute_metrics_from_arrays(
    pred: np.ndarray,
    target: Optional[np.ndarray] = None,
) -> Dict[str, float]:
    """
    Compute metrics from numpy arrays (H, W) integer class maps.
    If target is None, returns empty/zero metrics dict.
    """
    if target is None:
        return {
            "dice_lv": None, "dice_rv": None, "dice_myo": None,
            "iou_lv":  None, "iou_rv":  None, "iou_myo":  None,
            "mean_dice": None, "mean_iou": None,
        }

    pred_t   = torch.from_numpy(pred.astype(np.int64)).unsqueeze(0)
    target_t = torch.from_numpy(target.astype(np.int64)).unsqueeze(0)

    d_lv  = dice_coefficient(pred_t, target_t, 3)
    d_rv  = dice_coefficient(pred_t, target_t, 1)
    d_myo = dice_coefficient(pred_t, target_t, 2)
    i_lv  = iou_score(pred_t, target_t, 3)
    i_rv  = iou_score(pred_t, target_t, 1)
    i_myo = iou_score(pred_t, target_t, 2)

    return {
        "dice_lv":   round(d_lv,  4),
        "dice_rv":   round(d_rv,  4),
        "dice_myo":  round(d_myo, 4),
        "iou_lv":    round(i_lv,  4),
        "iou_rv":    round(i_rv,  4),
        "iou_myo":   round(i_myo, 4),
        "mean_dice": round((d_lv + d_rv + d_myo) / 3, 4),
        "mean_iou":  round((i_lv + i_rv + i_myo) / 3, 4),
    }


# -----------------------------------------------------------------------------
# Confidence scoring (when no GT is available)
# -----------------------------------------------------------------------------

def compute_confidence_scores(
    logits: torch.Tensor,
) -> Dict[str, float]:
    """
    Estimate segmentation confidence from softmax probabilities.
    Returns per-class mean confidence and overall entropy.
    """
    probs = F.softmax(logits, dim=1)  # (B, C, H, W)
    preds = probs.argmax(dim=1)       # (B, H, W)

    scores = {}
    class_names = ["background", "rv", "myocardium", "lv"]
    for c, name in enumerate(class_names):
        mask = (preds == c)
        if mask.any():
            class_probs = probs[:, c][mask]
            scores[f"conf_{name}"] = round(class_probs.mean().item(), 4)
        else:
            scores[f"conf_{name}"] = 0.0

    # Mean entropy (lower = more confident)
    entropy = -(probs * (probs + 1e-8).log()).sum(dim=1).mean().item()
    scores["mean_entropy"] = round(entropy, 4)
    scores["mean_confidence"] = round(1.0 - entropy / np.log(len(class_names)), 4)

    return scores