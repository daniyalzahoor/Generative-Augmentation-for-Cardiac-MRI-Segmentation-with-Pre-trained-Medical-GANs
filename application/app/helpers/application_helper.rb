module ApplicationHelper
  def dice_color_class(dice_value)
    return "text-slate-500" if dice_value.nil?
    case dice_value
    when 0.90..1.0  then "text-green-400"
    when 0.80..0.90 then "text-blue-400"
    when 0.70..0.80 then "text-yellow-400"
    else                 "text-red-400"
    end
  end

  def pct(value, decimals: 1)
    return "—" if value.nil?
    "#{(value * 100).round(decimals)}%"
  end

  def status_badge(status)
    content_tag(:span, status.to_s.capitalize, class: "badge-#{status}")
  end

  def processing_time_ms(seconds)
    return "—" if seconds.nil?
    "#{(seconds * 1000).round(0)} ms"
  end
end
