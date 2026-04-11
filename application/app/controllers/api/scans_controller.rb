module Api
  class ScansController < ApplicationController
    skip_before_action :verify_authenticity_token
    skip_before_action :set_api_status

    def status
      scan   = MriScan.find(params[:id])
      result = scan.segmentation_result

      render json: {
        id:      scan.id,
        status:  scan.status,
        metrics: result&.metrics_hash,
        overlay: result&.overlay_image,
      }
    rescue ActiveRecord::RecordNotFound
      render json: { error: "Scan not found" }, status: :not_found
    end
  end
end