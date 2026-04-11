class Patient < ApplicationRecord
  has_many :mri_scans, dependent: :destroy
  has_many :segmentation_results, through: :mri_scans

  validates :name,       presence: true
  validates :patient_id, presence: true, uniqueness: { case_sensitive: false }
  validates :gender,     inclusion: { in: %w[Male Female Other Unknown], allow_blank: true }
  validates :age,        numericality: { only_integer: true, greater_than: 0, less_than: 130, allow_nil: true }

  before_validation :upcase_patient_id

  scope :ordered,    -> { order(:name) }
  scope :recent,     -> { order(created_at: :desc) }
  scope :with_scans, -> { joins(:mri_scans).distinct }

  def completed_scans_count
    mri_scans.completed.count
  end

  def average_dice
    results = segmentation_results.where.not(mean_dice: nil)
    return nil if results.empty?
    results.average(:mean_dice).round(4)
  end

  def to_s
    "#{name} (#{patient_id})"
  end

  private

  def upcase_patient_id
    self.patient_id = patient_id.upcase if patient_id.present?
  end
end