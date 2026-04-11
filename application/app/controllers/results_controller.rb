class ResultsController < ApplicationController
  def index
    @results = SegmentationResult.includes(mri_scan: :patient)
                                  .completed
                                  .recent

    # Sorting
    sort_col = params[:sort] || "created_at"
    sort_dir = params[:dir]  == "asc" ? "asc" : "desc"
    allowed_sorts = %w[mean_dice dice_lv dice_rv dice_myo mean_iou created_at processing_time]
    sort_col = "created_at" unless allowed_sorts.include?(sort_col)
    @results = @results.order("#{sort_col} #{sort_dir}")

    @average_dice     = @results.average(:mean_dice)&.round(4)
    @average_dice_lv  = @results.average(:dice_lv)&.round(4)
    @average_dice_rv  = @results.average(:dice_rv)&.round(4)
    @average_dice_myo = @results.average(:dice_myo)&.round(4)
  end

  def show
    @result = SegmentationResult.includes(mri_scan: :patient).find(params[:id])
    @scan   = @result.mri_scan
    @patient = @scan.patient
  end
end