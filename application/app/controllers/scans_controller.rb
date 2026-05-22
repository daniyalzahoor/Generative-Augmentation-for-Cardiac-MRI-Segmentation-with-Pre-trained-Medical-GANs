class ScansController < ApplicationController
  before_action :set_scan,    only: [:show, :destroy, :segment]
  before_action :set_patient, only: [:new, :create], if: -> { params[:patient_id].present? }

  def index
    @scans = MriScan.includes(:patient, :segmentation_result).recent
    @scans = @scans.where(status: params[:status]) if params[:status].present?
    @scans = @scans.where(patient_id: params[:patient_id]) if params[:patient_id].present?
  end

  def show
    @result = @scan.segmentation_result
  end

  def new
    @scan    = MriScan.new
    @scan.patient = @patient if @patient
    @patients = Patient.ordered
  end

  def create
    @scan = MriScan.new(scan_params)
    @scan.status = "pending"
    if @scan.save
      if @scan.original_filename.blank? && @scan.image.attached?
        @scan.update_column(:original_filename, @scan.image.blob.filename.to_s)
      end
      if params[:auto_segment] == "1"
        SegmentationJob.perform_later(@scan.id)
        @scan.mark_processing!
        redirect_to @scan, notice: "Scan uploaded and queued for segmentation."
      else
        redirect_to @scan, notice: "Scan uploaded. Click 'Run Segmentation' when ready."
      end
    else
      @patients = Patient.ordered
      render :new, status: :unprocessable_entity
    end
  end

  def destroy
    @scan.destroy
    redirect_to scans_path, notice: "Scan deleted."
  end

  def segment
    if @scan.completed?
      return redirect_to @scan, alert: "This scan has already been segmented."
    end

    @scan.mark_processing!
    SegmentationJob.perform_later(@scan.id)

    respond_to do |format|
      format.html { redirect_to @scan, notice: "Segmentation started. Results will appear shortly." }
      format.json { render json: { status: "processing", scan_id: @scan.id } }
    end
  end

  private

  def set_scan
    @scan = MriScan.find(params[:id])
  end

  def set_patient
    @patient = Patient.find(params[:patient_id])
  end

  def scan_params
    params.require(:scan).permit(:patient_id, :scan_date, :scan_type, :notes, :original_filename, :image)
  end
end