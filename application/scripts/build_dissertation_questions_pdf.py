#!/usr/bin/env python3
"""
Generates a PDF answering five dissertation-style questions about CardiacSeg AI.
Run from repo: python application/scripts/build_dissertation_questions_pdf.py

Requires: pip install reportlab
"""

from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import HRFlowable, PageBreak, Paragraph, SimpleDocTemplate, Spacer

OUT_PATH = Path(__file__).resolve().parent.parent / "docs" / "CardiacSeg_Five_Questions_Detailed_Answers.pdf"


def heading(text, level=1):
    styles = getSampleStyleSheet()
    if level == 1:
        return Paragraph(f"<b><font size=15>{text}</font></b>", styles["Heading1"])
    if level == 2:
        return Paragraph(f"<b><font size=12>{text}</font></b>", styles["Heading2"])
    return Paragraph(f"<b>{text}</b>", styles["Heading3"])


def body(text):
    st = ParagraphStyle(
        name="BodyJustify",
        parent=getSampleStyleSheet()["Normal"],
        fontSize=10,
        leading=14,
        alignment=TA_JUSTIFY,
        spaceAfter=10,
    )
    safe = (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace("\n", "<br/>")
    )
    return Paragraph(safe, st)


def build_story():
    s = []
    s.append(Spacer(1, 1.2 * cm))
    s.append(heading("CardiacSeg AI — Five Detailed Answers", 1))
    s.append(
        body(
            "This document answers five questions about the BSc dissertation project "
            "<b>CardiacSeg AI</b>: <i>Generative Augmentation for Cardiac MRI Segmentation with "
            "Pre-trained Medical GANs</i>. The answers are grounded in the repository under "
            "<b>application/</b> (Python ML stack in <b>ml/</b>, Ruby on Rails web app, Docker, "
            "and documentation). Date of generation: May 2026."
        )
    )
    s.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
    s.append(Spacer(1, 0.25 * cm))

    # Q1
    s.append(heading("1. Why did you choose this project?", 2))
    s.append(
        body(
            "<b>Clinical and scientific motivation.</b> Cardiac MRI is central to diagnosing and "
            "monitoring heart disease, yet manual contouring of the left ventricle (LV), right "
            "ventricle (RV), and myocardium is slow and operator-dependent. Automating segmentation "
            "reduces workload, improves repeatability, and can support research and clinical workflows "
            "when validated appropriately. The project targets this problem directly."
        )
    )
    s.append(
        body(
            "<b>Research novelty within an undergraduate scope.</b> The codebase implements more than "
            "a plain U-Net: it combines a variational autoencoder (VAE), a PatchGAN-style discriminator, "
            "and synthetic data generation in latent space, then trains a segmentation network on "
            "real plus synthetic slices. That hybrid (documented in application/README.md) is a "
            "defensible dissertation story: generative models as <i>data augmentation</i> rather than "
            "only as standalone image synthesis."
        )
    )
    s.append(
        body(
            "<b>Reproducible public benchmark.</b> Configuration and docs centre on the ACDC "
            "(Automated Cardiac Diagnosis Challenge) dataset — a widely cited cine MRI benchmark with "
            "standardised labels — so results can be compared to prior literature (e.g. Bernard et al., "
            "IEEE TMI 2018, referenced in the README)."
        )
    )
    s.append(
        body(
            "<b>Full-stack engineering value.</b> The work is not only a notebook experiment: it ships "
            "a FastAPI service (<b>ml/inference/api.py</b>), a trained <b>CardiacUNet</b> checkpoint, "
            "Docker Compose for local deployment, and a Rails application for patients, scan upload, "
            "background jobs (<b>SegmentationJob</b>), and dashboards. That end-to-end design demonstrates "
            "how ML integrates into a realistic application boundary (HTTP, storage, async jobs)."
        )
    )
    s.append(
        body(
            "<b>Practical fallback paths.</b> The pipeline tolerates missing institutional data: "
            "<b>download_data.py</b> documents ACDC registration, optional Medical Segmentation Decathlon "
            "Task02_Heart, HuggingFace demo data, and local synthetic NIfTI generation. "
            "<b>train_segmentation.py</b> can fall back to procedural synthetic slices. That resilience "
            "matters for a dissertation that must be demonstrable on a marker’s machine."
        )
    )

    s.append(PageBreak())

    # Q2
    s.append(heading("2. What is the future of this project?", 2))
    s.append(
        body(
            "<b>Technical roadmap.</b> The current system segments 2-D axial slices at 256×256 with "
            "four classes (background, RV, myocardium, LV) per <b>ml/config.py</b>. Natural extensions "
            "are: (i) full 3-D or 2.5-D architectures and slice propagation for volumetric consistency; "
            "(ii) stronger generative models (diffusion, consistency models) replacing or augmenting the "
            "VAE latent perturbation in <b>augmentation.py</b>; (iii) domain adaptation when scanners, "
            "sequences, or patient populations differ from ACDC; (iv) uncertainty quantification beyond "
            "softmax entropy in <b>evaluation/metrics.py</b> (e.g. MC dropout, deep ensembles)."
        )
    )
    s.append(
        body(
            "<b>Product and deployment.</b> Docker Hub workflows and multi-arch images (README) point "
            "toward containerised deployment. Future work would add authentication, audit logs, "
            "role-based access for clinical vs research users, and configuration for <b>PYTHON_API_URL</b> "
            "across hosts. Integration with hospital PACS or DICOM nodes would replace ad-hoc PNG upload "
            "with standards-based ingestion (the API already attempts NIfTI handling in <b>api.py</b>)."
        )
    )
    s.append(
        body(
            "<b>Regulatory and ethical path.</b> Any clinical use would require prospectively defined "
            "validation on external cohorts, bias analysis across pathologies (ACDC includes NOR, DCM, "
            "HCM, MINF, RV subgroups per download_data.py text), and governance aligned with local "
            "medical device or research-software policy. The present system is positioned as research "
            "and education software, not a certified medical device."
        )
    )
    s.append(
        body(
            "<b>Research extensions.</b> The GAN training script (<b>train_gan.py</b>) already sketches "
            "integration with MONAI/HuggingFace feature extractors and fallback fine-tuning. A future "
            "version could unify pre-trained backbones for the segmenter itself (e.g. encoder replaced "
            "with a medical imaging transformer) while keeping the Rails API contract stable."
        )
    )

    s.append(PageBreak())

    # Q3
    s.append(heading("3. Why do we use this model (architecture)?", 2))
    s.append(
        body(
            "The <i>segmentation</i> model that answers the clinical question is <b>CardiacUNet</b> "
            "(<b>ml/models/unet.py</b>): a U-Net with a four-level encoder–decoder, skip connections, "
            "double conv blocks (convolution, batch normalisation, ReLU), and a 1×1 head outputting "
            "logits for four classes. Ronneberger et al. (MICCAI 2015) established U-Net as a strong "
            "default for biomedical segmentation; it remains highly competitive for many MRI tasks "
            "because skip connections preserve fine spatial detail for chamber boundaries."
        )
    )
    s.append(
        body(
            "<b>Loss function suited to class imbalance.</b> Medical slices are dominated by "
            "background pixels. The project uses <b>SegmentationLoss</b>: 50% weighted cross-entropy "
            "plus 50% soft Dice averaged over foreground classes (RV, myocardium, LV). Dice overlap "
            "directly aligns with the metrics reported in evaluation (Dice and IoU per structure), "
            "and mitigates gradient dilution on small structures."
        )
    )
    s.append(
        body(
            "<b>Supporting generative models (VAE + discriminator).</b> <b>CardiacVAE</b> "
            "(<b>ml/models/vae.py</b>) learns a low-dimensional latent representation of intensity "
            "appearance; <b>generate_synthetic_images</b> in <b>augmentation.py</b> encodes real slices, "
            "perturbs latents with Gaussian noise, decodes synthetic appearance, and <i>reuses the real "
            "mask</i> — yielding extra training inputs without inventing labels. <b>train_gan.py</b> "
            "treats the VAE as a generator and trains a <b>PatchDiscriminator</b> (<b>discriminator.py</b>) "
            "with least-squares GAN losses to encourage realistic high-frequency texture while VAE losses "
            "maintain latent structure. This design is documented in the README architecture diagram "
            "(MRI → VAE latent → perturb → decode; discriminator; combined training set → U-Net)."
        )
    )
    s.append(
        body(
            "<b>Inference parity.</b> <b>CardiacSegmentationPredictor</b> (<b>predictor.py</b>) applies "
            "the same percentile clipping and z-score normalisation as training, resizes to 256, and "
            "optional test-time augmentation (flip averaging). That closes the train–test gap that "
            "otherwise degrades deployed models."
        )
    )

    s.append(PageBreak())

    # Q4
    s.append(heading("4. What dataset do we train this model on?", 2))
    s.append(
        body(
            "<b>Primary dataset: ACDC.</b> The canonical training data is the <b>Automated Cardiac "
            "Diagnosis Challenge (ACDC)</b> training set. <b>ml/config.py</b> sets <b>DATASET_NAME</b> "
            "to \"ACDC\" and documents 100 patients and phases ED (end-diastole) and ES (end-systole). "
            "Raw data are expected under <b>ml/data/acdc/</b> as per-patient folders "
            "(patient001, …) containing NIfTI volumes <b>patientXXX_frameYY.nii.gz</b>, matching ground "
            "truth <b>_gt.nii.gz</b> files, and <b>Info.cfg</b> marking which frame indices correspond "
            "to ED and ES."
        )
    )
    s.append(
        body(
            "<b>How slices enter training.</b> <b>ACDCSliceDataset</b> (<b>acdc_dataset.py</b>) loads each "
            "selected 3-D volume, iterates axial slices, skips slices with empty labels, resizes images "
            "with bilinear interpolation and masks with nearest-neighbour (to avoid fractional class "
            "labels), and applies percentile windowing plus z-score normalisation. "
            "<b>preprocess.py</b> can materialise cached <b>.npy</b> volumes and a patient-level "
            "<b>split.json</b> (default 70% train, 15% validation, 15% test, seed 42) so that all slices "
            "from one patient stay in one split — critical to avoid optimistic leakage."
        )
    )
    s.append(
        body(
            "<b>Synthetic and auxiliary data.</b> When ACDC is absent, the pipeline uses procedurally "
            "generated elliptical \"phantom\" cardiac slices (<b>_make_synthetic_cardiac_slice</b>) or "
            "small synthetic NIfTI cohorts from <b>download_data.py</b>. The Medical Segmentation "
            "Decathlon Task02_Heart is mentioned as a freely downloadable alternative, with the caveat "
            "that its labels target the left atrium, not the full LV/RV/myocardium protocol of ACDC. "
            "Augmented U-Net training concatenates real <b>PreprocessedSliceDataset</b> slices with "
            "on-disk synthetic <b>_image.npy</b> / <b>_mask.npy</b> pairs produced by the VAE path."
        )
    )

    s.append(PageBreak())

    # Q5
    s.append(heading("5. What is the outcome of this project?", 2))
    s.append(
        body(
            "<b>Quantitative segmentation performance (documented target).</b> The project README "
            "reports ACDC test-set performance for the augmented U-Net: LV Dice 91.3%, RV 87.8%, "
            "myocardium 85.8%, mean Dice 88.3%, and mean IoU 79.2%, with approximately +4.4 percentage "
            "points mean Dice improvement over a baseline trained without the synthetic augmentation. "
            "These figures summarise the intended scientific outcome of the augmentation pipeline; "
            "your own <b>ml/results/metrics.json</b> after training may differ if runs used synthetic "
            "fallback data or fewer epochs."
        )
    )
    s.append(
        body(
            "<b>Software artefacts.</b> Trained weights ship under <b>ml/checkpoints/</b> "
            "(e.g. <b>unet_augmented.pth</b> as the default <b>UNET_MODEL_PATH</b>). Training writes "
            "comparison JSON, per-run histories, and optional evidence plots under <b>ml/evidence/</b> "
            "via helper scripts. The FastAPI service exposes <b>/health</b>, <b>/model_info</b>, "
            "<b>/segment</b>, and <b>/generate_synthetic</b> with OpenAPI at <b>/docs</b>."
        )
    )
    s.append(
        body(
            "<b>Application outcome.</b> The Rails app provides patient records, MRI scan records with "
            "Active Storage attachments, asynchronous <b>SegmentationJob</b> execution, persisted "
            "<b>SegmentationResult</b> rows (Dice, IoU, processing time, model version, Base64 overlay and "
            "mask), dashboard and model performance views, and a Stimulus controller that polls "
            "<b>/api/scans/:id/status</b> until segmentation completes. Docker Compose orchestrates "
            "the web tier and ML API together for reproducible demos."
        )
    )
    s.append(
        body(
            "<b>Educational and dissertation outcome.</b> The repository demonstrates the full cycle: "
            "data governance and splitting, generative augmentation, discriminative segmentation, "
            "offline evaluation metrics (Dice, IoU, optional Hausdorff in <b>metrics.py</b>), online "
            "inference with confidence proxies when ground truth is absent, and integration into a web "
            "application — a coherent outcome suitable for a BSc dissertation in computer science or "
            "medical informatics."
        )
    )

    s.append(Spacer(1, 0.6 * cm))
    s.append(HRFlowable(width="100%", thickness=0.5, color=colors.grey))
    s.append(
        body(
            "<i>References in code/docs:</i> application/README.md; ACDC URL "
            "https://www.creatis.insa-lyon.fr/Challenge/acdc/ ; Bernard O. et al., IEEE TMI 2018; "
            "Ronneberger et al., U-Net MICCAI 2015; Kingma and Welling, VAE; Isola et al., pix2pix/CVPR "
            "2017 (PatchGAN lineage)."
        )
    )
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
        title="CardiacSeg — Five Questions",
        author="Dissertation Supplement",
    )
    doc.build(build_story())
    print(f"Wrote: {OUT_PATH}")


if __name__ == "__main__":
    main()
