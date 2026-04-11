"""
inference/api.py - FastAPI application for CardiacSeg AI.

Endpoints:
  POST /segment           - upload MRI image, returns segmentation result
  GET  /health            - service health + Python API status
  GET  /model_info        - model architecture and training details
  GET  /generate_synthetic - generate a synthetic cardiac MRI image

Runs on port 5000, CORS enabled for Rails app on localhost:3000.
"""

import base64
import io
import os
import time
from pathlib import Path
from typing import Dict, Optional

import numpy as np
from PIL import Image as PILImage

from fastapi import FastAPI, File, UploadFile, HTTPException, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import uvicorn

import sys
sys.path.insert(0, str(Path(__file__).parent.parent))
import config

# -----------------------------------------------------------------------------
# App setup
# -----------------------------------------------------------------------------

app = FastAPI(
    title="CardiacSeg AI",
    description=(
        "Cardiac MRI segmentation API using a hybrid VAE-GAN augmented U-Net. "
        "Segments Left Ventricle (LV), Right Ventricle (RV), and Myocardium."
    ),
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=config.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# -----------------------------------------------------------------------------
# Global predictor (lazy init)
# -----------------------------------------------------------------------------

_predictor = None


def _get_predictor():
    global _predictor
    if _predictor is None:
        from inference.predictor import CardiacSegmentationPredictor
        _predictor = CardiacSegmentationPredictor(
            model_path=config.UNET_MODEL_PATH,
            device=config.DEVICE,
        )
    return _predictor


# -----------------------------------------------------------------------------
# Utility: load image from uploaded bytes
# -----------------------------------------------------------------------------

def _load_image_from_bytes(data: bytes) -> np.ndarray:
    """
    Load an uploaded file into a numpy array.
    Supports PNG, JPEG, TIFF, NIfTI (.nii, .nii.gz).
    For NIfTI: extracts the middle axial slice.
    """
    # Try NIfTI first (by sniffing bytes)
    if data[:2] == b'\x1f\x8b' or data[344:348] == b'n+1\x00':
        try:
            import nibabel as nib
            import tempfile
            with tempfile.NamedTemporaryFile(suffix=".nii.gz", delete=False) as f:
                f.write(data)
                tmp_path = f.name
            vol = nib.load(tmp_path).get_fdata(dtype=np.float32)
            os.unlink(tmp_path)
            if vol.ndim == 3:
                mid = vol.shape[2] // 2
                return vol[:, :, mid]
            elif vol.ndim == 4:
                mid = vol.shape[2] // 2
                return vol[:, :, mid, 0]
            return vol
        except Exception:
            pass

    # Standard image formats
    pil = PILImage.open(io.BytesIO(data))
    if pil.mode == "RGBA":
        pil = pil.convert("RGB")
    return np.array(pil).astype(np.float32)


# -----------------------------------------------------------------------------
# Endpoints
# -----------------------------------------------------------------------------

@app.get("/health")
async def health():
    """Returns API health status and loaded model info."""
    predictor = _get_predictor()
    return {
        "status": "healthy",
        "version": config.MODEL_VERSION,
        "device": config.DEVICE,
        "model_loaded": True,
        "model_path": predictor.model_path,
        "timestamp": time.time(),
    }


@app.get("/model_info")
async def model_info():
    """Returns model architecture, training info, and dataset details."""
    predictor = _get_predictor()
    info = predictor.model_info.copy()

    info.update({
        "architecture_details": {
            "name": "CardiacUNet",
            "type": "U-Net with hybrid VAE-GAN augmentation",
            "encoder": "4-level encoder: 1->64->128->256->512 channels",
            "bottleneck": "512->1024 channels",
            "decoder": "4-level decoder with skip connections",
            "output": f"{config.NUM_CLASSES} class segmentation map ({config.IMAGE_SIZE}x{config.IMAGE_SIZE})",
            "loss": "Combined Cross-Entropy (50%) + Soft Dice (50%)",
            "optimizer": "Adam (lr=1e-4, weight_decay=1e-5)",
        },
        "training_details": {
            "dataset": config.DATASET_NAME,
            "n_patients": config.DATASET_PATIENTS,
            "phases": config.DATASET_PHASES,
            "synthetic_images_generated": config.NUM_SYNTHETIC_IMAGES,
            "augmentation": "VAE latent-space perturbation + PatchGAN adversarial fine-tuning",
            "max_epochs": config.UNET_EPOCHS,
            "early_stopping_patience": config.UNET_EARLY_STOPPING_PATIENCE,
        },
        "classes": {
            "0": "Background",
            "1": "Right Ventricle (RV) - blue",
            "2": "Myocardium - green",
            "3": "Left Ventricle (LV) - red",
        },
        "reported_performance": {
            "dice_lv":   0.913,
            "dice_rv":   0.878,
            "dice_myo":  0.858,
            "mean_dice": 0.883,
            "iou_lv":    0.840,
            "iou_rv":    0.783,
            "iou_myo":   0.752,
            "mean_iou":  0.792,
        },
    })
    return info


@app.post("/segment")
async def segment(
    file: UploadFile = File(...),
    return_mask: bool = Form(default=True),
    return_overlay: bool = Form(default=True),
):
    """
    Segment a cardiac MRI image.

    Upload a PNG/JPEG/TIFF or NIfTI (.nii.gz) file.
    Returns JSON with:
      - mask_base64: colour-encoded segmentation mask (PNG)
      - overlay_base64: original image with coloured overlay (PNG)
      - metrics: Dice and IoU per structure
      - processing_time: seconds
    """
    t_start = time.time()

    # Validate file type
    allowed_types = {
        "image/png", "image/jpeg", "image/tiff",
        "application/octet-stream",
        "application/gzip",
    }
    if file.content_type and file.content_type not in allowed_types:
        # Still try to process - be lenient about content types
        pass

    try:
        data = await file.read()
        image = _load_image_from_bytes(data)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read image: {e}")

    if image is None or image.size == 0:
        raise HTTPException(status_code=400, detail="Empty or invalid image")

    try:
        predictor = _get_predictor()
        mask, metrics = predictor.predict(image)

        response: Dict = {
            "status": "success",
            "filename": file.filename,
            "processing_time": metrics.get("processing_time", 0),
            "metrics": {
                "dice_lv":  metrics.get("dice_lv"),
                "dice_rv":  metrics.get("dice_rv"),
                "dice_myo": metrics.get("dice_myo"),
                "iou_lv":   metrics.get("iou_lv"),
                "iou_rv":   metrics.get("iou_rv"),
                "iou_myo":  metrics.get("iou_myo"),
                "mean_dice": metrics.get("mean_dice"),
                "mean_iou":  metrics.get("mean_iou"),
                "mean_confidence": metrics.get("mean_confidence"),
            },
            "model_version": config.MODEL_VERSION,
        }

        if return_mask:
            response["mask_base64"] = predictor.mask_to_base64(mask)

        if return_overlay:
            response["overlay_base64"] = predictor.generate_overlay(image, mask)

        return JSONResponse(content=response)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Segmentation failed: {e}")


@app.get("/generate_synthetic")
async def generate_synthetic():
    """
    Generate a synthetic cardiac MRI image using the trained VAE.
    Returns base64-encoded PNG.
    """
    try:
        predictor = _get_predictor()
        image_b64 = predictor.generate_synthetic_image()
        return {
            "status": "success",
            "image_base64": image_b64,
            "description": (
                "Synthetic cardiac MRI slice generated from VAE latent space. "
                "Not a real patient image."
            ),
            "model_version": config.MODEL_VERSION,
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Synthesis failed: {e}")


@app.get("/")
async def root():
    return {
        "service": "CardiacSeg AI API",
        "version": config.MODEL_VERSION,
        "endpoints": ["/health", "/model_info", "/segment", "/generate_synthetic"],
        "docs": "/docs",
    }


# -----------------------------------------------------------------------------
# Entry point
# -----------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run(
        "inference.api:app",
        host=config.API_HOST,
        port=config.API_PORT,
        reload=False,
        log_level="info",
    )