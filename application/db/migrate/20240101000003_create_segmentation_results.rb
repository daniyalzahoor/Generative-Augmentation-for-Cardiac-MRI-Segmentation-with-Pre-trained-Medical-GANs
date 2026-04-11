class CreateSegmentationResults < ActiveRecord::Migration[7.2]
  def change
    create_table :segmentation_results do |t|
      t.references :mri_scan,         null: false, foreign_key: true
      t.float      :dice_lv
      t.float      :dice_rv
      t.float      :dice_myo
      t.float      :iou_lv
      t.float      :iou_rv
      t.float      :iou_myo
      t.float      :mean_dice
      t.float      :mean_iou
      t.float      :processing_time
      t.string     :model_version
      t.text       :overlay_image     # base64 PNG
      t.text       :mask_image        # base64 PNG
      t.text       :raw_metrics       # JSON string

      t.timestamps
    end

    add_index :segmentation_results, :mean_dice
    add_index :segmentation_results, :created_at
  end
end