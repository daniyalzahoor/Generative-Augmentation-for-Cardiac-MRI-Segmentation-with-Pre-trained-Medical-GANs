class ApplicationController < ActionController::Base
  before_action :set_api_status

  private

  def set_api_status
    @api_online = check_api_health
  rescue
    @api_online = false
  end

  def check_api_health
    result = SegmentationService.health_check
    result[:status] == "healthy"
  rescue
    false
  end
end