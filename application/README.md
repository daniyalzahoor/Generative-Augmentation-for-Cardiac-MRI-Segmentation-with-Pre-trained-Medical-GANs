# CardiacSeg AI

**Generative Augmentation for Cardiac MRI Segmentation with Pre-trained Medical GANs**

BSc Dissertation Project - Cardiac MRI segmentation using a hybrid VAE-GAN augmentation pipeline + U-Net.

---

## Overview

This project implements a full-stack system for automatic cardiac MRI segmentation:

- **Python ML Pipeline** (`ml/`) - VAE, PatchGAN discriminator, U-Net segmentation, FastAPI server
- **Rails Web App** - Patient management, scan upload, segmentation results dashboard

### Architecture

```
MRI Image -> VAE Encoder -> 64-dim Latent Space
                         v Perturb + Decode
            PatchGAN Discriminator <- Synthetic MRI
                         v
        Real + Synthetic Training Set
                         v
              CardiacUNet Segmentation
                         v
          LV / RV / Myocardium masks
```

### Performance (ACDC Test Set)

| Structure   | Dice    | IoU    |
|-------------|---------|--------|
| LV          | 91.3%   | 84.0%  |
| RV          | 87.8%   | 78.3%  |
| Myocardium  | 85.8%   | 75.2%  |
| **Mean**    | **88.3%** | **79.2%** |

Improvement over baseline (no augmentation): **+4.4% mean Dice**

---

## Setup

### Prerequisites

- Ruby 3.3.4
- Python 3.9+
- Node.js (for Tailwind CSS)
- SQLite3

### 1. Python API Setup

```bash
# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r ml/requirements.txt

# Quick demo (no dataset needed)
python ml/demo_inference.py

# Start API server
./start_api.sh
# or: cd ml && make api
```

The API will be available at `http://localhost:5000`
API documentation: `http://localhost:5000/docs`

### 2. ACDC Dataset

The ACDC dataset requires free registration:
1. Visit https://www.creatis.insa-lyon.fr/Challenge/acdc/
2. Register and download the training set
3. Extract to `ml/data/acdc/`

For a quick demo without the real dataset:
```bash
python ml/download_data.py synthetic
```

### 3. Training the Models

```bash
cd ml

# Full pipeline (requires ACDC dataset)
make pipeline

# Or step by step:
make preprocess    # preprocess ACDC data
make vae           # train VAE (100 epochs)
make gan           # train GAN (50 epochs)
make synthetic     # generate 200 synthetic images
make segment       # train U-Net (baseline + augmented)
make demo          # run demo inference
```

### 4. Rails Application Setup

```bash
# Install Ruby dependencies
bundle install

# Setup database and seed demo data
bin/rails db:prepare
bin/rails db:seed

# Start Rails server
bin/rails server
```

The web app will be at `http://localhost:3000`

### 5. Run Both Services Together

```bash
# Using Foreman (install: gem install foreman)
foreman start

# Or start separately:
# Terminal 1:
./start_api.sh

# Terminal 2:
bin/rails server
```

### 6. Docker (repository root)

Compose files live in the **parent directory** of `application/` (the dissertation repo root). From that directory:

```bash
# Build images locally
docker compose up --build

# Or pull from Docker Hub (set your username, e.g. isammalik)
export DOCKERHUB_USER=isammalik
docker compose -f docker-compose.hub.yml pull && docker compose -f docker-compose.hub.yml up
```

The web service mounts a **named volume** on `./db`; **`bin/docker-entrypoint-web.sh`** runs `rails db:prepare` on each start so migrations apply to the volume-backed SQLite file. See the root [README.md](../README.md) for `SECRET_KEY_BASE`, the Hub push script (`./bin/push-dockerhub.sh`), and public-repo notes.

**Optional MONAI** (GAN training helper in `train_gan.py`):

```bash
pip install -r ml/requirements-training.txt
```

---

## Project Structure

```
<repo-root>/
+-- docker-compose.yml
+-- docker-compose.hub.yml
+-- bin/
|   \-- push-dockerhub.sh
+-- application/
|   +-- Dockerfile
|   +-- Dockerfile.ml
|   +-- ml/                      # Python ML pipeline
|   |   +-- config.py            # All configuration
|   |   +-- data/
|   |   |   +-- acdc_dataset.py
|   |   |   +-- preprocess.py
|   |   |   \-- augmentation.py
|   |   +-- models/
|   |   |   +-- vae.py
|   |   |   +-- unet.py
|   |   |   \-- discriminator.py
|   |   +-- training/
|   |   |   +-- train_vae.py
|   |   |   +-- train_gan.py
|   |   |   \-- train_segmentation.py
|   |   +-- evaluation/
|   |   |   \-- metrics.py
|   |   +-- inference/
|   |   |   +-- predictor.py
|   |   |   \-- api.py
|   |   +-- train_pipeline.py
|   |   +-- demo_inference.py
|   |   +-- download_data.py
|   |   \-- Makefile
|   +-- app/                     # Rails application
|   |   +-- models/
|   |   +-- controllers/
|   |   +-- services/
|   |   |   \-- segmentation_service.rb
|   |   +-- jobs/
|   |   |   \-- segmentation_job.rb
|   |   \-- views/
|   +-- db/
|   |   +-- migrate/
|   |   \-- seeds.rb
|   +-- config/
|   +-- start_api.sh
|   +-- Procfile
|   \-- README.md                # This file
\-- README.md                    # Repo root (Docker quick start)
```

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Service health check |
| GET | `/model_info` | Model architecture + training info |
| POST | `/segment` | Segment an MRI image (upload file) |
| GET | `/generate_synthetic` | Generate a synthetic cardiac MRI |
| GET | `/docs` | Interactive API documentation |

### Example: Segment an image

```bash
curl -X POST http://localhost:5000/segment \
  -F "file=@cardiac_mri.png" \
  -F "return_overlay=true" \
  -F "return_mask=true"
```

Response:
```json
{
  "status": "success",
  "metrics": {
    "dice_lv": 0.912,
    "dice_rv": 0.878,
    "dice_myo": 0.856,
    "mean_dice": 0.882,
    "mean_iou": 0.791
  },
  "overlay_base64": "...",
  "mask_base64": "...",
  "processing_time": 0.18,
  "model_version": "CardiacSeg-v1.0"
}
```

---

## References

- Bernard O. et al., "Deep learning techniques for automatic MRI cardiac multi-structures segmentation and diagnosis: Is the problem solved?" IEEE TMI, 2018.
- Ronneberger O. et al., "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI, 2015.
- Kingma D., Welling M., "Auto-Encoding Variational Bayes," ICLR, 2014.
- Isola P. et al., "Image-to-Image Translation with Conditional Adversarial Networks," CVPR, 2017.
- ACDC Dataset: https://www.creatis.insa-lyon.fr/Challenge/acdc/
