class SegmentationJob < ApplicationJob
  queue_as :default

  retry_on StandardError, attempts: 3, wait: :polynomially_longer

  def perform(scan_id)
    scan = MriScan.find(scan_id)

    Rails.logger.info "SegmentationJob: starting for scan #{scan_id}"

    if scan.image.attached?
      SegmentationService.segment(scan)
    else
      # No image attached — use demo mode
      Rails.logger.warn "SegmentationJob: scan #{scan_id} has no image, using demo mode"
      SegmentationService.demo_segment(scan)
    end

    Rails.logger.info "SegmentationJob: completed for scan #{scan_id}, status=#{scan.reload.status}"
  rescue ActiveRecord::RecordNotFound => e
    Rails.logger.error "SegmentationJob: scan #{scan_id} not found — #{e.message}"
  rescue => e
    Rails.logger.error "SegmentationJob: failed for scan #{scan_id} — #{e.message}"
    raise  # re-raise for retry_on
  end
end