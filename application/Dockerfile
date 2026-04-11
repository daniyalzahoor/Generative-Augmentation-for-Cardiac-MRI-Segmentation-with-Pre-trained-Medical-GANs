# CardiacSeg Rails app (production)
FROM ruby:3.3.4-slim

RUN apt-get update -qq && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    imagemagick \
    libsqlite3-dev \
    libyaml-dev \
    nodejs \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /rails
ENV APP_ROOT=/rails \
    RAILS_ENV=production \
    BUNDLE_PATH="/usr/local/bundle"

COPY Gemfile Gemfile.lock ./
RUN bundle config set --local without 'development test' && \
    bundle install --jobs 4 --retry 3

COPY . .

# Asset pipeline (Tailwind / Sprockets) — dummy key only for compile-time
RUN SECRET_KEY_BASE=precompile_placeholder_not_used_at_runtime \
    RAILS_SERVE_STATIC_FILES=1 \
    bundle exec rails assets:precompile

COPY bin/docker-entrypoint-web.sh /usr/bin/docker-entrypoint-web.sh
RUN chmod +x /usr/bin/docker-entrypoint-web.sh

EXPOSE 3000

ENTRYPOINT ["docker-entrypoint-web.sh"]
CMD ["bundle", "exec", "puma", "-C", "config/puma.rb"]
