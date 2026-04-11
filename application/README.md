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

## Docker

All Compose files live in the **repository root** (the directory that contains `application/` and `docker-compose.yml`). Images bundle the Rails app and the FastAPI ML service; U-Net weights ship under `application/ml/checkpoints/` in git.

### Local build and run

```bash
# From repo root (not inside application/)
docker compose up --build
```

- **Web**: [http://localhost:3000](http://localhost:3000) (production mode, `RAILS_FORCE_SSL=false` for HTTP).
- **ML API**: [http://localhost:5000](http://localhost:5000) (OpenAPI at `/docs`).

The `web` service uses **named volumes** for `./application/db` and `./application/storage` so the SQLite database created at image build time is not the one you run with. On each start, **`bin/docker-entrypoint-web.sh`** runs `rails db:prepare` (migrations + DB create) before Puma starts.

Optional demo data:

```bash
docker compose run --rm web bundle exec rails db:seed
```

Override secrets via a root `.env` file (see `../.env.example`). `SECRET_KEY_BASE` defaults to a development placeholder in Compose; set a real value for anything exposed beyond localhost (`cd application && bin/rails secret`).

### Pull pre-built images from Docker Hub

Images are tagged `DOCKERHUB_USER/cardiacseg-ml-api:latest` and `DOCKERHUB_USER/cardiacseg-rails-app:latest` (no hardcoded namespace). **Repositories must be public** on Docker Hub for anonymous `docker pull`.

```bash
export DOCKERHUB_USER=isammalik   # your Docker Hub username
docker compose -f docker-compose.hub.yml pull
docker compose -f docker-compose.hub.yml up
```

### Publish multi-arch images (amd64 + arm64)

From the repository root, with Docker Buildx available and `docker login` completed:

```bash
export DOCKERHUB_USER=isammalik
./bin/push-dockerhub.sh
```

The script uses `DOCKERHUB_USER` if set; otherwise it tries to infer your Docker Hub username from `~/.docker/config.json` (`auths`, `credHelpers`, `credsStore`). It builds with `--platform linux/amd64,linux/arm64`, `--push`, and `--provenance=false`. After the first push, open the printed Hub **Settings** links and set **Visibility → Public** for both repositories.

---

## Setup (without Docker)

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
# Optional (GAN / Hugging Face helpers in train_gan.py, download_data.py):
# pip install -r ml/requirements-extras.txt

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

---

## Project Structure

```
<repo-root>/
|-- docker-compose.yml            # Local build (build:)
|-- docker-compose.hub.yml       # Pull-only images (${DOCKERHUB_USER}/...)
|-- bin/
|   \-- push-dockerhub.sh        # buildx multi-arch push
\-- application/
    +-- ml/                       # Python ML pipeline
|   +-- config.py                # All configuration
|   +-- data/
|   |   +-- acdc_dataset.py      # ACDC PyTorch Dataset
|   |   +-- preprocess.py        # Preprocessing utilities
|   |   \-- augmentation.py      # Augmentation + synthetic generation
|   +-- models/
|   |   +-- vae.py               # CardiacVAE (Encoder + Decoder)
|   |   +-- unet.py              # CardiacUNet (segmentation)
|   |   \-- discriminator.py     # PatchGAN discriminator
|   +-- training/
|   |   +-- train_vae.py         # VAE training script
|   |   +-- train_gan.py         # GAN training/fine-tuning
|   |   \-- train_segmentation.py # U-Net training (baseline + aug)
|   +-- evaluation/
|   |   \-- metrics.py           # Dice, IoU, evaluation functions
|   +-- inference/
|   |   +-- predictor.py         # CardiacSegmentationPredictor
|   |   \-- api.py               # FastAPI application
|   +-- train_pipeline.py        # Master training pipeline
|   +-- demo_inference.py        # Quick demo (no dataset needed)
|   +-- download_data.py         # Dataset setup helper
|   \-- Dockerfile              # ML API image
|   \-- Makefile                 # Convenience commands
|
+-- Dockerfile                   # Rails image (entrypoint: db:prepare)
+-- app/                         # Rails application
|   +-- models/                  # Patient, MriScan, SegmentationResult
|   +-- controllers/             # Dashboard, Patients, Scans, Results
|   +-- services/
|   |   \-- segmentation_service.rb  # Python API client
|   +-- jobs/
|   |   \-- segmentation_job.rb  # Async segmentation job
|   \-- views/                   # ERB templates with Tailwind CSS
|
+-- db/
|   +-- migrate/                 # Database migrations
|   \-- seeds.rb                 # Demo data
|
+-- config/
|   +-- routes.rb                # URL routing
|   \-- ...                      # Standard Rails config
|
+-- start_api.sh                 # Start Python API
+-- Procfile                     # Run both services
\-- README.md                    # This file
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
