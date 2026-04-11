class MriScan < ApplicationRecord
  # Keep the real table name; only override routing/form names to match `resources :scans`
  self.table_name = "mri_scans"

  def self.model_name
    ActiveModel::Name.new(self, nil, "Scan")
  end

  belongs_to :patient
  has_one    :segmentation_result, foreign_key: "mri_scan_id", dependent: :destroy
  has_one_attached :image

  STATUSES   = %w[pending processing completed failed].freeze
  SCAN_TYPES = %w[ED ES].freeze

  validates :status,    inclusion: { in: STATUSES }
  validates :scan_type, inclusion: { in: SCAN_TYPES, allow_blank: true }

  scope :pending,    -> { where(status: "pending") }
  scope :processing, -> { where(status: "processing") }
  scope :completed,  -> { where(status: "completed") }
  scope :failed,     -> { where(status: "failed") }
  scope :recent,     -> { order(created_at: :desc) }
  scope :with_results, -> { joins(:segmentation_result) }

  def pending?    = status == "pending"
  def processing? = status == "processing"
  def completed?  = status == "completed"
  def failed?     = status == "failed"

  def mark_processing!
    update!(status: "processing")
  end

  def mark_completed!
    update!(status: "completed")
  end

  def mark_failed!
    update!(status: "failed")
  end

  def display_name
    parts = []
    parts << patient.name if patient
    parts << scan_type if scan_type.present?
    parts << scan_date.strftime("%d %b %Y") if scan_date
    parts.join(" — ")
  end

  def status_color
    case status
    when "completed"  then "green"
    when "processing" then "yellow"
    when "failed"     then "red"
    else "gray"
    end
  end

  def mean_dice
    segmentation_result&.mean_dice
  end
end