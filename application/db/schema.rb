# This file is auto-generated from the current state of the database. Instead
# of editing this file, please use the migrations feature of Active Record to
# incrementally modify your database, and then regenerate this schema definition.
#
# This file is the source Rails uses to define your schema when running `bin/rails
# db:schema:load`. When creating a new database, `bin/rails db:schema:load` tends to
# be faster and is potentially less error prone than running all of your
# migrations from scratch. Old migrations may fail to apply correctly if those
# migrations use external dependencies or application code.
#
# It's strongly recommended that you check this file into your version control system.

ActiveRecord::Schema[7.2].define(version: 2026_03_16_220304) do
  create_table "active_storage_attachments", force: :cascade do |t|
    t.string "name", null: false
    t.string "record_type", null: false
    t.bigint "record_id", null: false
    t.bigint "blob_id", null: false
    t.datetime "created_at", null: false
    t.index ["blob_id"], name: "index_active_storage_attachments_on_blob_id"
    t.index ["record_type", "record_id", "name", "blob_id"], name: "index_active_storage_attachments_uniqueness", unique: true
  end

  create_table "active_storage_blobs", force: :cascade do |t|
    t.string "key", null: false
    t.string "filename", null: false
    t.string "content_type"
    t.text "metadata"
    t.string "service_name", null: false
    t.bigint "byte_size", null: false
    t.string "checksum"
    t.datetime "created_at", null: false
    t.index ["key"], name: "index_active_storage_blobs_on_key", unique: true
  end

  create_table "active_storage_variant_records", force: :cascade do |t|
    t.bigint "blob_id", null: false
    t.string "variation_digest", null: false
    t.index ["blob_id", "variation_digest"], name: "index_active_storage_variant_records_uniqueness", unique: true
  end

  create_table "mri_scans", force: :cascade do |t|
    t.integer "patient_id", null: false
    t.date "scan_date"
    t.string "scan_type", default: "ED"
    t.string "status", default: "pending"
    t.string "original_filename"
    t.text "phase_info"
    t.string "notes"
    t.datetime "created_at", null: false
    t.datetime "updated_at", null: false
    t.index ["patient_id"], name: "index_mri_scans_on_patient_id"
    t.index ["scan_date"], name: "index_mri_scans_on_scan_date"
    t.index ["status"], name: "index_mri_scans_on_status"
  end

  create_table "patients", force: :cascade do |t|
    t.string "name", null: false
    t.string "patient_id", null: false
    t.integer "age"
    t.string "gender"
    t.text "notes"
    t.datetime "created_at", null: false
    t.datetime "updated_at", null: false
    t.index ["patient_id"], name: "index_patients_on_patient_id", unique: true
  end

  create_table "segmentation_results", force: :cascade do |t|
    t.integer "mri_scan_id", null: false
    t.float "dice_lv"
    t.float "dice_rv"
    t.float "dice_myo"
    t.float "iou_lv"
    t.float "iou_rv"
    t.float "iou_myo"
    t.float "mean_dice"
    t.float "mean_iou"
    t.float "processing_time"
    t.string "model_version"
    t.text "overlay_image"
    t.text "mask_image"
    t.text "raw_metrics"
    t.datetime "created_at", null: false
    t.datetime "updated_at", null: false
    t.index ["created_at"], name: "index_segmentation_results_on_created_at"
    t.index ["mean_dice"], name: "index_segmentation_results_on_mean_dice"
    t.index ["mri_scan_id"], name: "index_segmentation_results_on_mri_scan_id"
  end

  add_foreign_key "active_storage_attachments", "active_storage_blobs", column: "blob_id"
  add_foreign_key "active_storage_variant_records", "active_storage_blobs", column: "blob_id"
  add_foreign_key "mri_scans", "patients"
  add_foreign_key "segmentation_results", "mri_scans"
end
