# Be sure to restart your server when you modify this file.

# Version of your assets, change this if you want to expire all your assets.
Rails.application.config.assets.version = "1.0"

# Tailwind build output (tailwindcss-rails)
Rails.application.config.assets.paths << Rails.root.join("app/assets/builds")

Rails.application.config.assets.precompile += %w[
  tailwind.css
  application.css
]