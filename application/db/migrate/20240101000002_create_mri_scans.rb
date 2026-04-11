class CreateMriScans < ActiveRecord::Migration[7.2]
  def change
    create_table :mri_scans do |t|
      t.references :patient,          null: false, foreign_key: true
      t.date       :scan_date
      t.string     :scan_type,         default: "ED"    # ED or ES
      t.string     :status,            default: "pending"  # pending/processing/completed/failed
      t.string     :original_filename
      t.text       :phase_info
      t.string     :notes

      t.timestamps
    end

    add_index :mri_scans, :status
    add_index :mri_scans, :scan_date
  end
end