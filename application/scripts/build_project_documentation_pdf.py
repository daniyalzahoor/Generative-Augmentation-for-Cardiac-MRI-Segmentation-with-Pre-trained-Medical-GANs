#!/usr/bin/env python3
"""
Generates CardiacSeg project technical documentation as a PDF.
Run from repo: python application/scripts/build_project_documentation_pdf.py
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import (
    HRFlowable,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

OUT_PATH = Path(__file__).resolve().parent.parent / "docs" / "CardiacSeg_Project_Technical_Documentation.pdf"


def heading(text, level=1):
    styles = getSampleStyleSheet()
    if level == 1:
        return Paragraph(f"<b><font size=16>{text}</font></b>", styles["Heading1"])
    if level == 2:
        return Paragraph(f"<b><font size=13>{text}</font></b>", styles["Heading2"])
    return Paragraph(f"<b>{text}</b>", styles["Heading3"])


def body(text):
    st = ParagraphStyle(
        name="BodyJustify",
        parent=getSampleStyleSheet()["Normal"],
        fontSize=10,
        leading=14,
        alignment=TA_JUSTIFY,
        spaceAfter=8,
    )
    return Paragraph(text.replace("\n", "<br/>"), st)


def build_story():
    s = []
    s.append(Spacer(1, 1.5 * cm))
    s.append(heading("CardiacSeg AI — Complete System Documentation", 1))
    s.append(
        body(
            "This document describes the full-stack CardiacSeg system: a cardiac magnetic resonance "
            "imaging (MRI) segmentation pipeline implemented in Python (PyTorch) with a Ruby on Rails "
            "web application for clinical-style workflow management. The system segments four semantic "
            "classes per 2-D slice: background, right ventricle (RV), myocardium, and left ventricle (LV)."
        )
    )
    s.append(body("<i>Version note:</i> Documentation reflects the codebase structure under <b>application/</b>."))
    s.append(Spacer(1, 0.4 * cm))
    s.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
    s.append(Spacer(1, 0.3 * cm))

    # --- 1. High-level architecture ---
    s.append(heading("1. High-level architecture", 2))
    s.append(
        body(
            "The solution has two cooperating runtimes. First, a <b>Python inference and training stack</b> "
            "under <b>ml/</b> implements data loading, model definitions, training loops, evaluation metrics, "
            "and a FastAPI HTTP service for segmentation. Second, a <b>Rails 7 application</b> under "
            "<b>app/</b> provides patient records, MRI scan uploads (Active Storage), background jobs that "
            "invoke segmentation, and dashboards for results and model performance."
        )
    )
    s.append(
        body(
            "End-to-end data flow: (1) User uploads an image or volume slice via the web UI. (2) Rails stores "
            "the file on <b>MriScan</b> and enqueues <b>SegmentationJob</b>. (3) The job calls "
            "<b>SegmentationService</b>, which POSTs the file to the Python service <b>/segment</b>. "
            "(4) The service preprocesses the array, runs the segmentation network, and returns mask and "
            "overlay images as Base64 PNG together with optional metric fields. (5) Rails persists outputs on "
            "<b>SegmentationResult</b> and marks the scan completed or failed."
        )
    )

    # --- 2. Python ML configuration ---
    s.append(heading("2. Central configuration (ml/config.py)", 2))
    s.append(
        body(
            "<b>config.py</b> is the single source of truth for filesystem layout, class semantics, "
            "hyperparameters, and API binding. It defines <b>BASE_DIR</b> and derived directories: "
            "<b>DATA_DIR</b> for raw ACDC-style NIfTI trees, <b>PROCESSED_DIR</b> for cached numpy volumes "
            "and <b>split.json</b>, <b>SYNTHETIC_DIR</b> for generated augmentation pairs, <b>CHECKPOINTS_DIR</b> "
            "for model weights, <b>RESULTS_DIR</b> for metrics JSON and quality flags, and <b>LOGS_DIR</b>."
        )
    )
    s.append(
        body(
            "Semantic segmentation uses <b>NUM_CLASSES = 4</b> with labels 0–3 and human-readable "
            "<b>CLASS_NAMES</b>. Image tensors are single-channel greyscale at <b>IMAGE_SIZE = 256</b>. "
            "Intensity handling uses percentile clipping (<b>CLIP_PERCENTILE_LOW/HIGH</b>) and "
            "<b>NORMALIZATION</b> (z-score by default). Train/validation/test splits are controlled by "
            "<b>TRAIN_RATIO</b>, <b>VAL_RATIO</b>, <b>TEST_RATIO</b>, and <b>RANDOM_SEED</b> for reproducibility."
        )
    )
    s.append(
        body(
            "Training hyperparameters are grouped by subsystem: VAE (<b>VAE_LATENT_DIM</b>, "
            "<b>VAE_EPOCHS</b>, <b>VAE_KL_WEIGHT</b>, reconstruction quality thresholds), GAN "
            "(learning rates for generator and discriminator, <b>GAN_LAMBDA_RECON</b>, adversarial schedule), "
            "and U-Net (<b>UNET_BASE_CHANNELS</b>, Adam with weight decay, <b>ReduceLROnPlateau</b>-related "
            "patience and factor, combined CE and Dice loss weights). The FastAPI server binds to "
            "<b>API_HOST</b>/<b>API_PORT</b> with <b>ALLOWED_ORIGINS</b> for the Rails origin."
        )
    )

    # --- 3. Data layer ---
    s.append(PageBreak())
    s.append(heading("3. Data ingestion and preprocessing", 2))

    s.append(heading("3.1 ACDC slice dataset (ml/data/acdc_dataset.py)", 3))
    s.append(
        body(
            "<b>ACDCSliceDataset</b> walks patient directories, reads <b>Info.cfg</b> to resolve ED/ES frame "
            "indices, pairs each frame NIfTI with its <b>_gt</b> ground truth, and expands 3-D volumes into "
            "2-D axial slices. Slices with no foreground labels are skipped. Each item returns a float tensor "
            "<b>[1, H, W]</b> and a long mask <b>[H, W]</b>. Resizing uses bilinear interpolation for images and "
            "nearest-neighbour for masks to preserve label integrity. On-the-fly augmentation includes flips, "
            "small rotations, brightness scaling, and Gaussian noise."
        )
    )
    s.append(
        body(
            "<b>ACDCPatientDataset</b> yields full volumes for volumetric workflows. "
            "<b>SyntheticAugmentedDataset</b> concatenates a real slice dataset with disk-backed synthetic "
            "<b>_image.npy</b> / <b>_mask.npy</b> pairs. <b>get_patient_ids</b> and <b>train_val_test_split</b> "
            "perform patient-level stratification so slices from the same subject do not leak across splits."
        )
    )

    s.append(heading("3.2 Preprocessing cache (ml/data/preprocess.py)", 3))
    s.append(
        body(
            "<b>preprocess_dataset</b> resizes entire volumes, applies slice-wise windowing and normalisation, "
            "writes <b>split.json</b>, and saves per-patient <b>ED_image.npy</b>, <b>ED_gt.npy</b>, and ES "
            "counterparts. <b>PreprocessedSliceDataset</b> memory-maps these files and exposes the same "
            "tensor interface as the live NIfTI dataset but with lower I/O cost. <b>make_dataloaders</b> "
            "builds train/val/test PyTorch <b>DataLoader</b> instances with shuffling, worker count, and "
            "pin-memory settings from config."
        )
    )

    s.append(heading("3.3 Augmentation and synthetic data (ml/data/augmentation.py)", 3))
    s.append(
        body(
            "<b>CardiacAugmentation</b> implements a richer augmentation stack: elastic deformation "
            "(Simard-style), random scaling with centre crop/pad, and the same geometric/intensity transforms "
            "as the dataset class."
        )
    )
    s.append(
        body(
            "<b>generate_synthetic_images</b> loads the trained <b>CardiacVAE</b>, encodes real batches to "
            "latent means, adds Gaussian perturbations in latent space, decodes to synthetic appearance while "
            "reusing the real slice’s mask—yielding additional training diversity. If the VAE checkpoint is "
            "missing or a dataloader cannot be built, <b>_generate_random_synthetic</b> creates procedurally "
            "parameterised elliptical anatomy (LV, myocardial ring, RV) with noise and z-score normalisation, "
            "which also supports demonstration runs without full clinical data."
        )
    )

    # --- 4. Models ---
    s.append(PageBreak())
    s.append(heading("4. Neural network architectures", 2))

    s.append(heading("4.1 Variational autoencoder (ml/models/vae.py)", 3))
    s.append(
        body(
            "<b>CardiacVAE</b> compresses a <b>256×256</b> greyscale slice through strided convolutions "
            "(LeakyReLU, batch norm) into a flat feature vector, then two linear heads output <b>mu</b> and "
            "<b>logvar</b> for a <b>latent_dim</b>-dimensional Gaussian. The decoder projects latent vectors "
            "back to a spatial feature map and upsamples with transposed convolutions to reconstruct a "
            "<b>tanh</b>-bounded image. Training minimises MSE reconstruction plus a weighted KL term toward "
            "a standard normal prior (<b>vae_loss</b>). The reparameterisation trick enables backpropagation "
            "through stochastic sampling."
        )
    )

    s.append(heading("4.2 PatchGAN discriminator (ml/models/discriminator.py)", 3))
    s.append(
        body(
            "<b>PatchDiscriminator</b> is a stack of strided convolutions with instance normalisation "
            "(except the first block) producing a grid of patch-wise real/fake scores—favouring high-frequency "
            "realism. <b>GANLoss</b> supports least-squares GAN objectives used in the training script for "
            "stable optimisation."
        )
    )

    s.append(heading("4.3 U-Net segmenter (ml/models/unet.py)", 3))
    s.append(
        body(
            "<b>CardiacUNet</b> follows the encoder–bottleneck–decoder pattern with skip connections. "
            "Each level uses <b>DoubleConv</b> (two <b>3×3</b> convolutions, batch norm, ReLU). Downsampling "
            "is max-pooling; upsampling uses bilinear resize or transpose convolution per configuration. "
            "The output head is <b>1×1</b> convolution to <b>NUM_CLASSES</b> logits. "
            "<b>SegmentationLoss</b> combines cross-entropy with a soft Dice loss averaged over foreground "
            "classes (RV, myocardium, LV), which is critical for class imbalance in medical slices."
        )
    )

    # --- 5. Training ---
    s.append(heading("5. Training pipelines", 2))

    s.append(heading("5.1 Master orchestration (ml/train_pipeline.py)", 3))
    s.append(
        body(
            "The CLI script sequences: verify ACDC data presence, optional preprocessing, VAE training, "
            "VAE–GAN joint refinement, synthetic image generation, dual U-Net training (baseline vs augmented), "
            "and a printed summary from <b>metrics.json</b>. Flags allow skipping individual stages for "
            "iterative experimentation."
        )
    )

    s.append(heading("5.2 VAE training (ml/training/train_vae.py)", 3))
    s.append(
        body(
            "Builds train/validation loaders from preprocessed slices or synthetic tensors. Uses Adam with "
            "cosine annealing, gradient clipping, and linear KL warmup. Validation tracks MSE and an SSIM "
            "approximation implemented in pure PyTorch. The best checkpoint by validation loss is written to "
            "<b>vae_best.pth</b>; poor reconstruction triggers entries in <b>quality_flags.json</b>."
        )
    )

    s.append(heading("5.3 GAN phase (ml/training/train_gan.py)", 3))
    s.append(
        body(
            "Treats the VAE as the generator: discriminator updates alternate with generator updates combining "
            "VAE reconstruction, adversarial loss, and an optional perceptual-style term when a feature network "
            "is available. Checkpoints merge generator and discriminator weights; the generator weights are "
            "also synced back to the VAE path for downstream synthetic generation."
        )
    )

    s.append(heading("5.4 Segmentation training (ml/training/train_segmentation.py)", 3))
    s.append(
        body(
            "Trains two U-Nets: one on real data only, one on real data concatenated with synthetic "
            "<b>.npy</b> pairs (or on-the-fly procedural slices if synthetic files are absent). Uses Adam, "
            "<b>ReduceLROnPlateau</b> on mean validation Dice, early stopping, and saves <b>unet_baseline.pth</b> "
            "and <b>unet_augmented.pth</b>. The stronger validation model is copied to the primary "
            "<b>UNET_MODEL_PATH</b> for inference. Full comparison statistics are serialised to "
            "<b>ml/results/metrics.json</b>."
        )
    )

    s.append(heading("5.5 Evidence utilities (ml/build_evidence.py, ml/generate_evidence.py)", 3))
    s.append(
        body(
            "These scripts regenerate plots, JSON metrics summaries, and training histories for dissertation "
            "or reporting workflows, optionally using smaller resolutions for faster CPU runs while preserving "
            "the same architectural classes."
        )
    )

    # --- 6. Inference & API ---
    s.append(PageBreak())
    s.append(heading("6. Inference and HTTP API", 2))

    s.append(heading("6.1 CardiacSegmentationPredictor (ml/inference/predictor.py)", 3))
    s.append(
        body(
            "Loads <b>CardiacUNet</b> weights, normalises arbitrary input shapes (RGB collapsed to luminance, "
            "multi-channel reduced), resizes to model input, applies the same percentile window and z-score "
            "as training, runs forward pass, optionally averages logits under horizontal/vertical flips "
            "(test-time augmentation), and maps softmax argmax back to original resolution via nearest resize. "
            "With ground truth, it reports Dice and IoU per structure; without, it exposes softmax-based "
            "confidence and entropy. <b>generate_overlay</b> composites semi-transparent class colours for UI display."
        )
    )

    s.append(heading("6.2 FastAPI application (ml/inference/api.py)", 3))
    s.append(
        body(
            "Exposes <b>/health</b>, <b>/model_info</b>, <b>/segment</b> (multipart upload), "
            "<b>/generate_synthetic</b> (VAE sampling or procedural fallback), and OpenAPI docs. CORS is "
            "configured for local Rails. Uploaded bytes may be standard images or NIfTI; volumes yield a "
            "middle axial slice for 2-D segmentation."
        )
    )

    s.append(heading("6.3 Command-line demo (ml/demo_inference.py)", 3))
    s.append(
        body(
            "Runs the predictor on seeded procedural slices, saves original, ground truth, prediction, overlay, "
            "and comparison figures under <b>ml/results/demo_output</b>, and summarises aggregate Dice/IoU "
            "when labels exist."
        )
    )

    # --- 7. Evaluation ---
    s.append(heading("7. Evaluation metrics (ml/evaluation/metrics.py)", 2))
    s.append(
        body(
            "<b>dice_coefficient</b> and <b>iou_score</b> implement per-class overlap with smoothing. "
            "<b>evaluate_model</b> aggregates batch-wise statistics into mean Dice/IoU for LV, RV, and "
            "myocardium, plus precision and recall; optional 95th-percentile Hausdorff distance uses "
            "distance transforms. <b>compute_confidence_scores</b> derives uncertainty proxies from softmax "
            "when no reference mask is available."
        )
    )

    # --- 8. Rails ---
    s.append(PageBreak())
    s.append(heading("8. Ruby on Rails application", 2))

    s.append(heading("8.1 Domain models", 3))
    s.append(
        body(
            "<b>Patient</b> stores demographics and a unique <b>patient_id</b>; <b>has_many :mri_scans</b>. "
            "<b>MriScan</b> (routed as “Scan”) belongs to a patient, holds status workflow "
            "(pending → processing → completed/failed), optional ED/ES type, and <b>has_one_attached :image</b> "
            "via Active Storage. <b>SegmentationResult</b> stores scalar metrics, model version, processing time, "
            "and long-text Base64 overlay and mask payloads plus raw JSON metrics for auditing."
        )
    )

    s.append(heading("8.2 SegmentationService (app/services/segmentation_service.rb)", 3))
    s.append(
        body(
            "This is the critical integration layer: <b>segment(scan)</b> downloads the stored blob, posts "
            "multipart form data to <b>PYTHON_API_URL/segment</b> (default <b>http://localhost:5000</b>), "
            "parses JSON, and upserts <b>SegmentationResult</b> before marking the scan completed. "
            "Failures mark the scan failed and log errors. <b>health_check</b> and <b>model_info</b> proxy "
            "GET requests for dashboards. <b>demo_segment</b> fabricates plausible metrics when no image is "
            "attached, preserving UI demos without the Python service."
        )
    )

    s.append(heading("8.3 Background processing (app/jobs/segmentation_job.rb)", 3))
    s.append(
        body(
            "<b>SegmentationJob</b> loads the scan by id, calls the real segmentation path when an image exists, "
            "otherwise demo mode, with polynomial backoff retries on transient errors."
        )
    )

    s.append(heading("8.4 Controllers and routes", 3))
    s.append(
        body(
            "<b>ScansController</b> handles CRUD, optional auto-queue on create, and a member <b>segment</b> "
            "action that transitions to processing and enqueues the job. <b>ApplicationController</b> probes "
            "API health for a global <b>@api_online</b> flag. <b>Api::ScansController#status</b> returns JSON "
            "for polling: status, metrics hash, and overlay. <b>DashboardController</b> aggregates counts and "
            "recent activity; <b>ModelPerformanceController</b> merges reported benchmarks with database "
            "averages and live <b>model_info</b> when reachable."
        )
    )

    s.append(heading("8.5 Front-end behaviour (Stimulus)", 3))
    s.append(
        body(
            "<b>segmentation_controller.js</b> disables the run button and polls <b>/api/scans/:id/status</b> "
            "every three seconds until completion or failure, then reloads. <b>upload_controller.js</b> adds "
            "drag-and-drop and client-side image preview for uploads."
        )
    )

    s.append(heading("8.6 Database schema", 3))
    s.append(
        body(
            "SQLite (per <b>schema.rb</b>) tables: <b>patients</b>, <b>mri_scans</b> with foreign key to patients, "
            "<b>segmentation_results</b> with foreign key to mri_scans, and Active Storage tables for blobs and "
            "attachments."
        )
    )

    # --- 9. Critical path summary ---
    s.append(PageBreak())
    s.append(heading("9. Most critical code paths (summary)", 2))
    data = [
        ["Area", "File(s)", "Why it matters"],
        [
            "Configuration",
            "ml/config.py",
            "Unifies paths, class IDs, hyperparameters, and API settings.",
        ],
        [
            "Training data contract",
            "acdc_dataset.py, preprocess.py",
            "Correct splits and label-preserving resize define learning signal quality.",
        ],
        [
            "Augmentation / synthetic",
            "augmentation.py",
            "Latent perturbation + masks couples realism with supervised labels.",
        ],
        [
            "Segmentation model + loss",
            "unet.py",
            "CE+Dice addresses imbalance; U-Net capacity matches 256² cardiac slices.",
        ],
        [
            "Training loop",
            "train_segmentation.py",
            "Baseline vs augmented comparison and checkpoint selection.",
        ],
        [
            "Inference",
            "predictor.py",
            "Training–inference parity in preprocessing; overlays for clinicians.",
        ],
        [
            "Service API",
            "api.py",
            "Stable HTTP contract for the Rails job and external clients.",
        ],
        [
            "Rails bridge",
            "segmentation_service.rb, segmentation_job.rb",
            "Production coupling between web tier and GPU/CPU inference.",
        ],
    ]
    t = Table(data, colWidths=[3.2 * cm, 4.8 * cm, 8.5 * cm])
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2c5282")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
            ]
        )
    )
    s.append(t)
    s.append(Spacer(1, 0.5 * cm))

    s.append(heading("10. Operational notes", 2))
    s.append(
        body(
            "Run the FastAPI process before enqueueing real segmentations. Set <b>PYTHON_API_URL</b> in the "
            "Rails environment when deploying across hosts. Train or copy checkpoints into "
            "<b>ml/checkpoints/</b> so <b>UNET_MODEL_PATH</b> resolves. For full ACDC training, place extracted "
            "data under <b>ml/data/acdc/</b> and execute <b>train_pipeline.py</b>; <b>download_data.py</b> "
            "documents official registration steps and optional public cardiac datasets for smoke tests."
        )
    )

    # --- Appendix A: File inventory ---
    s.append(PageBreak())
    s.append(heading("Appendix A — Source file inventory (application/)", 2))
    s.append(
        body(
            "The following tables map each major source file to its responsibility. Minor boilerplate "
            "(default Rails initialisers, cable, mailer layouts) is omitted."
        )
    )

    ml_files = [
        ["ml/config.py", "Paths, class IDs, hyperparameters, device, API host/port."],
        ["ml/train_pipeline.py", "End-to-end training CLI and step orchestration."],
        ["ml/data/acdc_dataset.py", "NIfTI IO, Info.cfg parsing, slice/volume datasets, synthetic merge."],
        ["ml/data/preprocess.py", "Normalisation, resize, cached .npy export, PreprocessedSliceDataset."],
        ["ml/data/augmentation.py", "Augmentation class, VAE latent synthetic generation, procedural slices."],
        ["ml/models/vae.py", "Encoder, decoder, CardiacVAE, ELBO loss."],
        ["ml/models/discriminator.py", "PatchGAN, GANLoss."],
        ["ml/models/unet.py", "CardiacUNet, SegmentationLoss (CE + soft Dice)."],
        ["ml/training/train_vae.py", "VAE training loop, SSIM/MSE validation, checkpointing."],
        ["ml/training/train_gan.py", "VAE-as-generator + discriminator joint optimisation."],
        ["ml/training/train_segmentation.py", "Dual U-Net training, metrics.json, early stopping."],
        ["ml/evaluation/metrics.py", "Dice, IoU, Hausdorff, evaluate_model, confidence scores."],
        ["ml/inference/predictor.py", "CardiacSegmentationPredictor, preprocess/postprocess, overlay."],
        ["ml/inference/api.py", "FastAPI routes: health, model_info, segment, synthetic."],
        ["ml/demo_inference.py", "CLI demo with saved PNG outputs."],
        ["ml/download_data.py", "ACDC instructions, optional dataset download helpers."],
        ["ml/build_evidence.py", "Plots and JSON evidence from checkpoints."],
        ["ml/generate_evidence.py", "Faster evidence pipeline with training curves."],
    ]
    t_ml = Table([["Path (under ml/)", "Role"]] + ml_files, colWidths=[4.2 * cm, 12.3 * cm])
    t_ml.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#2d3748")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.2, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f7fafc")]),
            ]
        )
    )
    s.append(t_ml)
    s.append(Spacer(1, 0.35 * cm))

    rb_files = [
        ["app/models/patient.rb", "Patient validations, associations, aggregates."],
        ["app/models/mri_scan.rb", "Scan workflow, Active Storage image, status helpers."],
        ["app/models/segmentation_result.rb", "Metrics fields, quality helpers, JSON accessors."],
        ["app/services/segmentation_service.rb", "HTTParty client to Python API; demo fallback."],
        ["app/jobs/segmentation_job.rb", "Async segmentation entry point."],
        ["app/controllers/application_controller.rb", "Global API health probe."],
        ["app/controllers/dashboard_controller.rb", "Home dashboard statistics."],
        ["app/controllers/patients_controller.rb", "Patient CRUD."],
        ["app/controllers/scans_controller.rb", "Scan CRUD, enqueue segmentation."],
        ["app/controllers/results_controller.rb", "Results index with sortable columns."],
        ["app/controllers/model_performance_controller.rb", "Benchmarks + live model_info."],
        ["app/controllers/pages_controller.rb", "Static about page."],
        ["app/controllers/api/scans_controller.rb", "JSON polling endpoint for job UI."],
        ["config/routes.rb", "REST routes, API namespace, model_performance path."],
        ["db/schema.rb", "Authoritative SQLite schema."],
        ["db/seeds.rb", "Three demo patients, scans, pre-filled metrics for UI testing."],
        ["app/javascript/controllers/segmentation_controller.js", "Polling after segmentation start."],
        ["app/javascript/controllers/upload_controller.js", "Drag-drop and preview."],
    ]
    t_rb = Table([["Rails path", "Role"]] + rb_files, colWidths=[5.5 * cm, 11 * cm])
    t_rb.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#276749")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("GRID", (0, 0), (-1, -1), 0.2, colors.grey),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f0fff4")]),
            ]
        )
    )
    s.append(t_rb)

    # --- Appendix B: Label and hyperparameter reference ---
    s.append(PageBreak())
    s.append(heading("Appendix B — Class encoding and key hyperparameters", 2))
    lbl = [
        ["Label ID", "Structure", "Overlay colour (conceptual)"],
        ["0", "Background", "Transparent / black in mask PNG"],
        ["1", "Right ventricle (RV)", "Blue channel emphasis"],
        ["2", "Myocardium", "Green channel emphasis"],
        ["3", "Left ventricle (LV)", "Red channel emphasis"],
    ]
    t_l = Table(lbl, colWidths=[2.2 * cm, 5.5 * cm, 8.8 * cm])
    t_l.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#744210")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.whitesmoke),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 8),
                ("GRID", (0, 0), (-1, -1), 0.2, colors.grey),
            ]
        )
    )
    s.append(t_l)
    s.append(Spacer(1, 0.3 * cm))
    s.append(
        body(
            "Default training knobs from <b>config.py</b> (adjust for hardware): VAE latent size 64, base "
            "channels 32, 100 epochs, KL weight 1e-4; GAN 50 epochs with pix2pix-style reconstruction weight "
            "10 on the perceptual/L1 path; U-Net base channels 64, 150 max epochs, early stopping patience 20, "
            "learning rate 1e-4 with weight decay 1e-5, CE and Dice equally weighted. Batch size 8, four "
            "DataLoader workers, 200 synthetic images requested per augmentation generation pass."
        )
    )

    s.append(heading("Appendix C — Database seed data semantics", 2))
    s.append(
        body(
            "<b>db/seeds.rb</b> creates three fictional patients (DCM, normal, HCM narratives) and several "
            "<b>MriScan</b> rows: most include completed <b>SegmentationResult</b> rows with realistic Dice/IoU "
            "scalars and JSON <b>raw_metrics</b>; one scan remains <b>pending</b> to exercise the processing "
            "state in the UI. No binary image blobs are attached in seeds—real segmentation jobs require user "
            "upload through Active Storage."
        )
    )

    s.append(heading("Appendix D — REST and JSON contracts", 2))
    s.append(
        body(
            "<b>POST /segment</b> (Python): multipart field <b>file</b> plus optional boolean form fields "
            "<b>return_mask</b>, <b>return_overlay</b>. Success JSON includes Base64 PNGs, per-structure "
            "metrics when computable, processing time, and <b>model_version</b>. "
            "<b>GET /api/scans/:id/status</b> (Rails): returns scan <b>status</b>, <b>metrics</b> hash from "
            "<b>SegmentationResult#metrics_hash</b>, and <b>overlay</b> Base64 for quick client display."
        )
    )

    s.append(Spacer(1, 0.8 * cm))
    s.append(body("<i>Document generated for the CardiacSeg dissertation codebase.</i>"))

    return s


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(OUT_PATH),
        pagesize=A4,
        rightMargin=2 * cm,
        leftMargin=2 * cm,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
        title="CardiacSeg Technical Documentation",
        author="Project Documentation",
    )
    doc.build(build_story())
    print(f"Wrote: {OUT_PATH}")


if __name__ == "__main__":
    main()
