# db/seeds.rb - Demo seed data for CardiacSeg AI
# Creates 3 demo patients with scans and pre-populated segmentation results.

puts "Seeding CardiacSeg AI demo data..."

# -- Patients ----------------------------------------------------------------

patients_data = [
  { name: "James Thornton",    patient_id: "PT001", age: 52, gender: "Male",   notes: "Dilated Cardiomyopathy (DCM). Referred for cardiac function assessment." },
  { name: "Sarah Mitchell",    patient_id: "PT002", age: 44, gender: "Female", notes: "Normal (NOR). Routine cardiac screening. No significant findings." },
  { name: "Robert Chen",       patient_id: "PT003", age: 61, gender: "Male",   notes: "Hypertrophic Cardiomyopathy (HCM). Follow-up scan after medication change." },
]

patients = patients_data.map do |attrs|
  patient = Patient.find_or_initialize_by(patient_id: attrs[:patient_id])
  patient.assign_attributes(attrs)
  patient.save!
  puts "  Patient: #{patient.name} (#{patient.patient_id})"
  patient
end

# -- Scans + Results ---------------------------------------------------------

scans_data = [
  # Patient 1 - DCM patient, both phases
  {
    patient: patients[0],
    scan_date: Date.new(2025, 11, 14),
    scan_type: "ED",
    notes: "End-Diastole phase",
    result: { dice_lv: 0.9132, dice_rv: 0.8791, dice_myo: 0.8563, iou_lv: 0.8401, iou_rv: 0.7838, iou_myo: 0.7493, processing_time: 0.187 },
  },
  {
    patient: patients[0],
    scan_date: Date.new(2025, 11, 14),
    scan_type: "ES",
    notes: "End-Systole phase",
    result: { dice_lv: 0.9041, dice_rv: 0.8624, dice_myo: 0.8412, iou_lv: 0.8254, iou_rv: 0.7582, iou_myo: 0.7261, processing_time: 0.193 },
  },
  # Patient 2 - Normal patient
  {
    patient: patients[1],
    scan_date: Date.new(2025, 12, 3),
    scan_type: "ED",
    notes: "End-Diastole phase - excellent segmentation",
    result: { dice_lv: 0.9287, dice_rv: 0.9103, dice_myo: 0.8891, iou_lv: 0.8671, iou_rv: 0.8347, iou_myo: 0.8012, processing_time: 0.154 },
  },
  # Patient 3 - HCM patient, single scan
  {
    patient: patients[2],
    scan_date: Date.new(2026, 1, 22),
    scan_type: "ED",
    notes: "Hypertrophic myocardium - thicker walls expected",
    result: { dice_lv: 0.8973, dice_rv: 0.8512, dice_myo: 0.8234, iou_lv: 0.8141, iou_rv: 0.7408, iou_myo: 0.7002, processing_time: 0.201 },
  },
  # Pending scan (no result yet)
  {
    patient: patients[1],
    scan_date: Date.today,
    scan_type: "ES",
    notes: "Just uploaded, pending segmentation",
    result: nil,
  },
]

scans_data.each do |sd|
  scan = MriScan.find_or_initialize_by(
    patient: sd[:patient],
    scan_date: sd[:scan_date],
    scan_type: sd[:scan_type],
  )

  if scan.new_record?
    scan.assign_attributes(
      notes:             sd[:notes],
      original_filename: "#{sd[:patient].patient_id}_#{sd[:scan_type]}_#{sd[:scan_date]}.png",
      status:            sd[:result] ? "completed" : "pending",
    )
    scan.save!
    puts "  Scan: #{scan.display_name} [#{scan.status}]"

    if sd[:result]
      r = sd[:result]
      result = scan.build_segmentation_result(
        dice_lv:         r[:dice_lv],
        dice_rv:         r[:dice_rv],
        dice_myo:        r[:dice_myo],
        iou_lv:          r[:iou_lv],
        iou_rv:          r[:iou_rv],
        iou_myo:         r[:iou_myo],
        mean_dice:       ((r[:dice_lv] + r[:dice_rv] + r[:dice_myo]) / 3.0).round(4),
        mean_iou:        ((r[:iou_lv]  + r[:iou_rv]  + r[:iou_myo])  / 3.0).round(4),
        processing_time: r[:processing_time],
        model_version:   "CardiacSeg-v1.0",
        raw_metrics:     r.to_json,
      )
      result.save!
      puts "    Result: mean_dice=#{result.mean_dice}"
    end
  else
    puts "  Scan already exists: #{scan.display_name}"
  end
end

puts "\nSeed complete!"
puts "  #{Patient.count} patients"
puts "  #{MriScan.count} scans"
puts "  #{SegmentationResult.count} results"
avg = SegmentationResult.average_mean_dice
puts "  Average mean Dice: #{avg ? "#{(avg*100).round(1)}%" : "-"}"
