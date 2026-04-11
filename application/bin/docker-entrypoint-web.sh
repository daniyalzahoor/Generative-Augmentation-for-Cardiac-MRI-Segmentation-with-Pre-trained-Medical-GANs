#!/usr/bin/env bash
# Prepare DB on the mounted volume (migrations + create) then start Puma.
set -euo pipefail

cd "${APP_ROOT:-/rails}"

export RAILS_LOG_TO_STDOUT="${RAILS_LOG_TO_STDOUT:-1}"

./bin/rails db:prepare

exec "$@"
