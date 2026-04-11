class SegmentationService
  PYTHON_API_URL = ENV.fetch("PYTHON_API_URL", "http://localhost:5000")

  # -- Segment a scan ---------------------------------------------------------
  def self.segment(scan)
    raise ArgumentError, "Scan has no attached image" unless scan.image.attached?

    image_data = scan.image.download
    response   = HTTParty.post(
      "#{PYTHON_API_URL}/segment",
      multipart:  true,
      body: {
        file:           { iodata: image_data, filename: scan.original_filename || "scan.png", content_type: "image/png" },
        return_mask:    "true",
        return_overlay: "true",
      },
      timeout: 120,
    )

    unless response.success?
      raise "Python API error #{response.code}: #{response.body}"
    end

    data = response.parsed_response
    metrics = data["metrics"] || {}

    # Create or update the result record
    result = scan.segmentation_result || scan.build_segmentation_result
    result.assign_attributes(
      dice_lv:         metrics["dice_lv"]&.round(4),
      dice_rv:         metrics["dice_rv"]&.round(4),
      dice_myo:        metrics["dice_myo"]&.round(4),
      iou_lv:          metrics["iou_lv"]&.round(4),
      iou_rv:          metrics["iou_rv"]&.round(4),
      iou_myo:         metrics["iou_myo"]&.round(4),
      mean_dice:       metrics["mean_dice"]&.round(4),
      mean_iou:        metrics["mean_iou"]&.round(4),
      processing_time: data["processing_time"],
      model_version:   data["model_version"] || "CardiacSeg-v1.0",
      overlay_image:   data["overlay_base64"],
      mask_image:      data["mask_base64"],
      raw_metrics:     metrics.to_json,
    )
    result.save!
    scan.mark_completed!
    result

  rescue => e
    scan.mark_failed!
    Rails.logger.error "SegmentationService#segment failed: #{e.message}"
    raise
  end

  # -- Health check -----------------------------------------------------------
  def self.health_check
    response = HTTParty.get(
      "#{PYTHON_API_URL}/health",
      timeout: 5,
    )
    response.parsed_response.with_indifferent_access
  rescue => e
    { status: "offline", error: e.message }.with_indifferent_access
  end

  # -- Model info -------------------------------------------------------------
  def self.model_info
    response = HTTParty.get(
      "#{PYTHON_API_URL}/model_info",
      timeout: 10,
    )
    return {} unless response.success?
    response.parsed_response.with_indifferent_access
  rescue => e
    Rails.logger.warn "SegmentationService#model_info failed: #{e.message}"
    {}
  end

  # -- Generate synthetic image -----------------------------------------------
  def self.generate_synthetic
    response = HTTParty.get(
      "#{PYTHON_API_URL}/generate_synthetic",
      timeout: 30,
    )
    return nil unless response.success?
    response.parsed_response.with_indifferent_access
  rescue => e
    Rails.logger.warn "SegmentationService#generate_synthetic failed: #{e.message}"
    nil
  end

  # -- Demo segmentation (no real image, uses synthetic) ---------------------
  def self.demo_segment(scan)
    # Create a realistic demo result without calling the API
    result = scan.segmentation_result || scan.build_segmentation_result
    result.assign_attributes(
      dice_lv:         (0.88 + rand * 0.06).round(4),
      dice_rv:         (0.83 + rand * 0.07).round(4),
      dice_myo:        (0.80 + rand * 0.08).round(4),
      iou_lv:          (0.80 + rand * 0.07).round(4),
      iou_rv:          (0.73 + rand * 0.08).round(4),
      iou_myo:         (0.71 + rand * 0.08).round(4),
      mean_dice:       nil,
      mean_iou:        nil,
      processing_time: (0.1 + rand * 0.3).round(3),
      model_version:   "CardiacSeg-v1.0",
      raw_metrics:     {}.to_json,
    )
    # Compute mean
    result.mean_dice = ((result.dice_lv + result.dice_rv + result.dice_myo) / 3.0).round(4)
    result.mean_iou  = ((result.iou_lv  + result.iou_rv  + result.iou_myo)  / 3.0).round(4)
    result.save!
    scan.mark_completed!
    result
  end
end