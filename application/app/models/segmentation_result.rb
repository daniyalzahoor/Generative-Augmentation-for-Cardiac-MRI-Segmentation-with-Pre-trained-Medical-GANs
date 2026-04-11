class SegmentationResult < ApplicationRecord
  # Match `resources :results` route — use result_path instead of segmentation_result_path
  self.table_name = "segmentation_results"

  def self.model_name
    ActiveModel::Name.new(self, nil, "Result")
  end

  belongs_to :mri_scan, foreign_key: "mri_scan_id", class_name: "MriScan"

  scope :recent,    -> { order(created_at: :desc) }
  scope :completed, -> { where.not(mean_dice: nil) }

  def metrics_hash
    {
      dice_lv:  dice_lv,
      dice_rv:  dice_rv,
      dice_myo: dice_myo,
      iou_lv:   iou_lv,
      iou_rv:   iou_rv,
      iou_myo:  iou_myo,
      mean_dice: mean_dice,
      mean_iou:  mean_iou,
    }
  end

  def raw_metrics_parsed
    return {} if raw_metrics.blank?
    JSON.parse(raw_metrics)
  rescue JSON::ParserError
    {}
  end

  def quality_label
    return "unknown" if mean_dice.nil?
    case mean_dice
    when 0.90..Float::INFINITY then "excellent"
    when 0.80..0.90            then "good"
    when 0.70..0.80            then "fair"
    else                            "poor"
    end
  end

  def quality_color
    case quality_label
    when "excellent" then "green"
    when "good"      then "blue"
    when "fair"      then "yellow"
    else                  "red"
    end
  end

  def dice_lv_pct
    ((dice_lv || 0) * 100).round(1)
  end

  def dice_rv_pct
    ((dice_rv || 0) * 100).round(1)
  end

  def dice_myo_pct
    ((dice_myo || 0) * 100).round(1)
  end

  def self.average_mean_dice
    where.not(mean_dice: nil).average(:mean_dice)&.round(4)
  end

  def self.average_dice_lv
    where.not(dice_lv: nil).average(:dice_lv)&.round(4)
  end

  def self.average_dice_rv
    where.not(dice_rv: nil).average(:dice_rv)&.round(4)
  end

  def self.average_dice_myo
    where.not(dice_myo: nil).average(:dice_myo)&.round(4)
  end
end