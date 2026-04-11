class PatientsController < ApplicationController
  before_action :set_patient, only: [:show, :edit, :update, :destroy]

  def index
    @patients = Patient.ordered
    @patients = @patients.where("name LIKE ? OR patient_id LIKE ?",
                                "%#{params[:q]}%", "%#{params[:q]}%") if params[:q].present?
    @patients = @patients.includes(:mri_scans)
  end

  def show
    @scans = @patient.mri_scans.includes(:segmentation_result).recent
  end

  def new
    @patient = Patient.new
  end

  def create
    @patient = Patient.new(patient_params)
    if @patient.save
      redirect_to @patient, notice: "Patient #{@patient.name} created successfully."
    else
      render :new, status: :unprocessable_entity
    end
  end

  def edit; end

  def update
    if @patient.update(patient_params)
      redirect_to @patient, notice: "Patient updated successfully."
    else
      render :edit, status: :unprocessable_entity
    end
  end

  def destroy
    @patient.destroy
    redirect_to patients_path, notice: "Patient deleted."
  end

  private

  def set_patient
    @patient = Patient.find(params[:id])
  end

  def patient_params
    params.require(:patient).permit(:name, :patient_id, :age, :gender, :notes)
  end
end