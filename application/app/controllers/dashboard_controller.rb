class DashboardController < ApplicationController
  def index
    @total_patients  = Patient.count
    @total_scans     = MriScan.count
    @completed_scans = MriScan.completed.count
    @pending_scans   = MriScan.pending.count
    @failed_scans    = MriScan.failed.count

    @average_dice    = SegmentationResult.average_mean_dice
    @average_dice_lv  = SegmentationResult.average_dice_lv
    @average_dice_rv  = SegmentationResult.average_dice_rv
    @average_dice_myo = SegmentationResult.average_dice_myo

    @recent_scans    = MriScan.includes(:patient, :segmentation_result)
                              .recent.limit(10)

    @recent_results  = SegmentationResult.includes(mri_scan: :patient)
                                         .completed.recent.limit(5)

    # Model performance info
    @model_version   = "CardiacSeg Model v1.0"
    @model_mean_dice = @average_dice || 0.883
  end
end