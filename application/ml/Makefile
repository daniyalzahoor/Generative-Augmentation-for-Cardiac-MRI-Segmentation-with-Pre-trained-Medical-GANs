# Makefile — CardiacSeg AI ML pipeline convenience commands
PYTHON    ?= python3
VENV      := ../.venv
PIP       := $(VENV)/bin/pip
PYTHON_V  := $(VENV)/bin/python

.PHONY: help venv install data preprocess vae gan synthetic segment demo api clean

help:
	@echo "CardiacSeg AI — ML Pipeline Commands"
	@echo "======================================"
	@echo "  make install      — Create venv and install dependencies"
	@echo "  make data         — Show ACDC download instructions"
	@echo "  make data-demo    — Create synthetic demo data (no internet needed)"
	@echo "  make preprocess   — Preprocess ACDC dataset"
	@echo "  make vae          — Train VAE"
	@echo "  make gan          — Train/fine-tune GAN"
	@echo "  make synthetic    — Generate synthetic augmentation images"
	@echo "  make segment      — Train U-Net (baseline + augmented)"
	@echo "  make pipeline     — Run full training pipeline"
	@echo "  make demo         — Run demo inference (no dataset needed)"
	@echo "  make api          — Start FastAPI server"
	@echo "  make clean        — Remove checkpoints and generated data"

venv:
	$(PYTHON) -m venv $(VENV)
	$(PIP) install --upgrade pip

install: venv
	$(PIP) install -r requirements.txt
	@echo "Installation complete."

data:
	$(PYTHON_V) download_data.py acdc-info

data-demo:
	$(PYTHON_V) download_data.py synthetic

preprocess:
	$(PYTHON_V) -c "from data.preprocess import preprocess_dataset; preprocess_dataset()"

vae:
	$(PYTHON_V) training/train_vae.py

gan:
	$(PYTHON_V) training/train_gan.py

synthetic:
	$(PYTHON_V) -c "from data.augmentation import generate_synthetic_images; generate_synthetic_images()"

segment:
	$(PYTHON_V) training/train_segmentation.py

pipeline:
	$(PYTHON_V) train_pipeline.py

demo:
	$(PYTHON_V) demo_inference.py

api:
	$(PYTHON_V) -m uvicorn inference.api:app --host 0.0.0.0 --port 5000 --reload

test-models:
	$(PYTHON_V) models/vae.py
	$(PYTHON_V) models/unet.py
	$(PYTHON_V) models/discriminator.py

clean:
	rm -rf checkpoints/*.pth
	rm -rf data/synthetic/*
	rm -rf data/processed/*
	rm -rf results/*
	@echo "Cleaned checkpoints, synthetic data, and results."
