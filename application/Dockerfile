# CardiacSeg Rails web application
FROM ruby:3.3.4-slim

RUN apt-get update -qq && \
    apt-get install -y --no-install-recommends \
      build-essential \
      libsqlite3-dev \
      nodejs \
      curl \
      git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /rails

COPY Gemfile Gemfile.lock ./
RUN bundle config set --local without 'development test' && \
    bundle install

COPY . .

# Asset pipeline (SECRET_KEY_BASE must be >= 32 chars for Rails)
ARG SECRET_KEY_BASE=dummy_for_docker_build_asset_precompile_only_32chars
ENV SECRET_KEY_BASE=${SECRET_KEY_BASE}
RUN bundle exec rails assets:precompile

COPY bin/docker-entrypoint-web.sh /usr/local/bin/docker-entrypoint-web.sh
RUN chmod +x /usr/local/bin/docker-entrypoint-web.sh

# DB is prepared at container start (see entrypoint) so named volumes on ./db work.
EXPOSE 3000

ENTRYPOINT ["/usr/local/bin/docker-entrypoint-web.sh"]
CMD ["bundle", "exec", "puma", "-C", "config/puma.rb"]
