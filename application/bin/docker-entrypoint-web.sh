#!/bin/sh
# Ensures SQLite DB exists when /rails/db is an empty named volume (migrations from image
# are not visible if the volume hid a DB baked at build time).
set -e
cd /rails
mkdir -p tmp/pids log
./bin/rails db:prepare
exec "$@"
