"""
config.py - Central configuration for CardiacSeg AI pipeline.
All paths, hyperparameters, and thresholds are defined here.
"""

import os
from pathlib import Path

# ---------------------------------------------
# Base directories
# ---------------------------------------------
BASE_DIR = Path(__file__).parent.resolve()
DATA_DIR = BASE_DIR / "data" / "acdc"
PROCESSED_DIR = BASE_DIR / "data" / "processed"
SYNTHETIC_DIR = BASE_DIR / "data" / "synthetic"
RESULTS_DIR = BASE_DIR / "results"
CHECKPOINTS_DIR = BASE_DIR / "checkpoints"
LOGS_DIR = BASE_DIR / "logs"

# Create directories if they don't exist
for _dir in [DATA_DIR, PROCESSED_DIR, SYNTHETIC_DIR, RESULTS_DIR, CHECKPOINTS_DIR, LOGS_DIR]:
    _dir.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------
# Model checkpoint paths
# ---------------------------------------------
VAE_MODEL_PATH = CHECKPOINTS_DIR / "vae_best.pth"
GAN_MODEL_PATH = CHECKPOINTS_DIR / "gan_best.pth"
UNET_BASELINE_PATH = CHECKPOINTS_DIR / "unet_baseline.pth"
UNET_AUGMENTED_PATH = CHECKPOINTS_DIR / "unet_augmented.pth"
UNET_MODEL_PATH = UNET_AUGMENTED_PATH  # default to augmented

# ---------------------------------------------
# Image settings
# ---------------------------------------------
IMAGE_SIZE = 256           # target spatial size (H x W)
IMAGE_CHANNELS = 1         # greyscale MRI
NUM_CLASSES = 4            # 0=background, 1=RV, 2=myocardium, 3=LV
CLASS_NAMES = ["Background", "RV", "Myocardium", "LV"]
CLASS_COLORS = {
    0: (0, 0, 0),          # background - black
    1: (0, 0, 255),        # RV - blue
    2: (0, 255, 0),        # myocardium - green
    3: (255, 0, 0),        # LV - red
}

# ---------------------------------------------
# Preprocessing
# ---------------------------------------------
INTENSITY_MIN = -1000.0
INTENSITY_MAX = 1000.0
NORMALIZATION = "z_score"   # "z_score" | "min_max"
CLIP_PERCENTILE_LOW = 1.0
CLIP_PERCENTILE_HIGH = 99.0

# ---------------------------------------------
# Data split
# ---------------------------------------------
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42

# ---------------------------------------------
# DataLoader
# ---------------------------------------------
BATCH_SIZE = 8
NUM_WORKERS = 4
PIN_MEMORY = True

# ---------------------------------------------
# VAE hyperparameters
# ---------------------------------------------
VAE_LATENT_DIM = 64
VAE_BASE_CHANNELS = 32
VAE_LEARNING_RATE = 1e-3
VAE_EPOCHS = 100
VAE_KL_WEIGHT = 1e-4          # beta weighting for KL term
VAE_RECON_WEIGHT = 1.0
VAE_MSE_THRESHOLD = 0.05      # flag poor quality if MSE > this
VAE_SSIM_THRESHOLD = 0.70     # flag poor quality if SSIM < this

# ---------------------------------------------
# GAN hyperparameters
# ---------------------------------------------
GAN_LEARNING_RATE_G = 2e-4
GAN_LEARNING_RATE_D = 2e-4
GAN_EPOCHS = 50
GAN_LAMBDA_RECON = 10.0       # reconstruction loss weight (pix2pix style)
GAN_LAMBDA_FEAT = 5.0
GAN_N_CRITIC = 1
GAN_QUALITY_THRESHOLD_DICE = 0.70   # fallback if dice < this

# ---------------------------------------------
# U-Net hyperparameters
# ---------------------------------------------
UNET_BASE_CHANNELS = 64
UNET_LEARNING_RATE = 1e-4
UNET_WEIGHT_DECAY = 1e-5
UNET_EPOCHS = 150
UNET_EARLY_STOPPING_PATIENCE = 20
UNET_LR_SCHEDULER_PATIENCE = 10
UNET_LR_SCHEDULER_FACTOR = 0.5

# Loss weights (combined CE + Dice)
UNET_CE_WEIGHT = 0.5
UNET_DICE_WEIGHT = 0.5

# ---------------------------------------------
# Synthetic data generation
# ---------------------------------------------
NUM_SYNTHETIC_IMAGES = 200    # images to generate for augmentation
SYNTHETIC_NOISE_STD = 0.1     # latent space perturbation std

# ---------------------------------------------
# Evaluation thresholds
# ---------------------------------------------
GOOD_DICE_THRESHOLD = 0.75
GOOD_IOU_THRESHOLD = 0.60

# ---------------------------------------------
# FastAPI settings
# ---------------------------------------------
API_HOST = "0.0.0.0"
API_PORT = 5000
ALLOWED_ORIGINS = [
    "http://localhost:3000",
    "http://127.0.0.1:3000",
    "http://localhost:5000",
]

# ---------------------------------------------
# HuggingFace / fallback model
# ---------------------------------------------
HF_MONAI_MODEL = "hf-hub:monai/wholeBody_ct_segmentation"
HF_CACHE_DIR = CHECKPOINTS_DIR / "hf_cache"
HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------
# Quality flags file
# ---------------------------------------------
QUALITY_FLAGS_PATH = RESULTS_DIR / "quality_flags.json"

# ---------------------------------------------
# Metrics output
# ---------------------------------------------
METRICS_JSON_PATH = RESULTS_DIR / "metrics.json"

# ---------------------------------------------
# Device
# ---------------------------------------------
import torch
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ---------------------------------------------
# Model version / metadata
# ---------------------------------------------
MODEL_VERSION = "CardiacSeg-v1.0"
MODEL_DESCRIPTION = (
    "Hybrid VAE + domain-adapted GAN augmentation pipeline for "
    "cardiac MRI segmentation on the ACDC dataset."
)
DATASET_NAME = "ACDC (Automated Cardiac Diagnosis Challenge)"
DATASET_PATIENTS = 100
DATASET_PHASES = ["ED", "ES"]
