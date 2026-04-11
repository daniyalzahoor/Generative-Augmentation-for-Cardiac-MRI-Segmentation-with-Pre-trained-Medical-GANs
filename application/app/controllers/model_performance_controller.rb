class ModelPerformanceController < ApplicationController
  def index
    # Reported performance metrics (from training on ACDC dataset)
    @reported_metrics = {
      dice_lv:   0.913,
      dice_rv:   0.878,
      dice_myo:  0.858,
      mean_dice: 0.883,
      iou_lv:    0.840,
      iou_rv:    0.783,
      iou_myo:   0.752,
      mean_iou:  0.792,
    }

    @baseline_metrics = {
      dice_lv:   0.874,
      dice_rv:   0.831,
      dice_myo:  0.812,
      mean_dice: 0.839,
    }

    # Actual DB metrics if available
    @actual_metrics = {
      mean_dice: SegmentationResult.average_mean_dice,
      dice_lv:   SegmentationResult.average_dice_lv,
      dice_rv:   SegmentationResult.average_dice_rv,
      dice_myo:  SegmentationResult.average_dice_myo,
    }

    begin
      @model_info = SegmentationService.model_info
    rescue
      @model_info = {
        "version" => "CardiacSeg-v1.0",
        "architecture_details" => {
          "name"       => "CardiacUNet",
          "type"       => "U-Net with hybrid VAE-GAN augmentation",
          "encoder"    => "4-level encoder: 1→64→128→256→512 channels",
          "bottleneck" => "512→1024 channels",
          "decoder"    => "4-level decoder with skip connections",
          "loss"       => "Combined Cross-Entropy (50%) + Soft Dice (50%)",
        },
        "training_details" => {
          "dataset"                    => "ACDC (100 patients, ED + ES phases)",
          "synthetic_images_generated" => 200,
          "augmentation"               => "VAE latent-space perturbation + PatchGAN adversarial fine-tuning",
          "max_epochs"                 => 150,
        },
      }
    end

    @total_results   = SegmentationResult.count
    @recent_results  = SegmentationResult.includes(mri_scan: :patient).recent.limit(5)
  end
end