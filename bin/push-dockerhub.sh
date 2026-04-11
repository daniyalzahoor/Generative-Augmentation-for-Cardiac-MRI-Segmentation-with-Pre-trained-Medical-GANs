#!/usr/bin/env bash
# Multi-arch buildx push for CardiacSeg images (linux/amd64 + linux/arm64).
#
# Usage:
#   export DOCKERHUB_USER=isammalik   # or rely on auto-detect below
#   ./bin/push-dockerhub.sh
#
# After first push, set each repository Visibility → Public on Docker Hub
# so anonymous `docker pull` works.

set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APP_DIR="${ROOT_DIR}/application"
BUILDER_NAME="${BUILDX_BUILDER:-cardiacseg-buildx}"
PROJECT_SLUG="${PROJECT_SLUG:-cardiacseg}"

die() { echo "ERROR: $*" >&2; exit 1; }

detect_dockerhub_user() {
  if [[ -n "${DOCKERHUB_USER:-}" ]]; then
    echo "$DOCKERHUB_USER"
    return 0
  fi

  python3 <<'PY'
import base64, json, subprocess
from pathlib import Path

cfg_path = Path.home() / ".docker/config.json"
if not cfg_path.exists():
    raise SystemExit("DOCKERHUB_USER is not set and ~/.docker/config.json is missing")

cfg = json.loads(cfg_path.read_text())

def from_auth_b64(blob):
    if not blob:
        return None
    try:
        raw = base64.b64decode(blob).decode("utf-8", errors="replace")
        user, _, _ = raw.partition(":")
        return user or None
    except Exception:
        return None

# 1) auths entries (base64 user:password)
for key, val in (cfg.get("auths") or {}).items():
    if "docker.io" in key or "index.docker.io" in key:
        u = from_auth_b64((val or {}).get("auth") or "")
        if u and u != "":
            print(u)
            raise SystemExit(0)

# 2) credHelpers for docker.io
helpers = cfg.get("credHelpers") or {}
helper = helpers.get("docker.io") or helpers.get("https://index.docker.io/v1/")
if helper:
    try:
        proc = subprocess.run(
            ["docker-credential-" + helper, "get"],
            input="https://index.docker.io/v1/\n",
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            u = data.get("Username") or data.get("username")
            if u:
                print(u)
                raise SystemExit(0)
    except FileNotFoundError:
        pass
    except Exception:
        pass

# 3) global credsStore
store = cfg.get("credsStore")
if store:
    try:
        proc = subprocess.run(
            ["docker-credential-" + store, "get"],
            input="https://index.docker.io/v1/\n",
            text=True,
            capture_output=True,
            check=False,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            data = json.loads(proc.stdout)
            u = data.get("Username") or data.get("username")
            if u:
                print(u)
                raise SystemExit(0)
    except FileNotFoundError:
        pass
    except Exception:
        pass

raise SystemExit(
    "Could not detect Docker Hub username. Run: export DOCKERHUB_USER=your_username"
)
PY
}

USER_NAME="$(detect_dockerhub_user)" || die "Set DOCKERHUB_USER or log in with docker login"

echo "Using Docker Hub user: ${USER_NAME}"

if ! docker buildx version >/dev/null 2>&1; then
  die "docker buildx is required"
fi

if ! docker buildx inspect "$BUILDER_NAME" >/dev/null 2>&1; then
  echo "Creating buildx builder: $BUILDER_NAME"
  docker buildx create --name "$BUILDER_NAME" --driver docker-container --use
else
  docker buildx use "$BUILDER_NAME"
fi

docker buildx inspect --bootstrap >/dev/null

TAG_ML="${USER_NAME}/${PROJECT_SLUG}-ml-api:latest"
TAG_WEB="${USER_NAME}/${PROJECT_SLUG}-rails-app:latest"

echo ""
echo "Building & pushing: $TAG_ML"
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  --file "${APP_DIR}/ml/Dockerfile" \
  --tag "$TAG_ML" \
  --push \
  --provenance=false \
  "${APP_DIR}"

echo ""
echo "Building & pushing: $TAG_WEB"
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  --file "${APP_DIR}/Dockerfile" \
  --tag "$TAG_WEB" \
  --push \
  --provenance=false \
  "${APP_DIR}"

echo ""
echo "Done. Images pushed:"
echo "  - $TAG_ML"
echo "  - $TAG_WEB"
echo ""
echo "Docker Hub — set Visibility to Public (for anonymous pull):"
echo "  https://hub.docker.com/repository/docker/${USER_NAME}/${PROJECT_SLUG}-ml-api/settings"
echo "  https://hub.docker.com/repository/docker/${USER_NAME}/${PROJECT_SLUG}-rails-app/settings"
echo ""
echo "General repositories page:"
echo "  https://hub.docker.com/repositories"
