#!/usr/bin/env bash
# Build and push multi-arch CardiacSeg images to Docker Hub (linux/amd64 + linux/arm64).
#
# Usage:
#   export DOCKERHUB_USER=isammalik   # optional if detectable from Docker config
#   ./bin/push-dockerhub.sh
#
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
APPLICATION_DIR="${ROOT_DIR}/application"
BUILDER_NAME="${BUILDX_BUILDER:-cardiacseg-buildx}"

DOCKER_CONFIG_JSON="${DOCKER_CONFIG:-$HOME/.docker}/config.json"

detect_dockerhub_user_from_config() {
  [[ -f "$DOCKER_CONFIG_JSON" ]] || return 1
  _DOCKER_JSON="$DOCKER_CONFIG_JSON" python3 <<'PY'
import json, base64, os, subprocess, sys

def which(cmd: str):
    for d in os.environ.get("PATH", "").split(os.pathsep):
        p = os.path.join(d, cmd)
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None

def helper_user(name: str, server_url: str):
    exe = which("docker-credential-" + name)
    if not exe:
        return None
    try:
        out = subprocess.run(
            [exe, "get"],
            input=json.dumps({"ServerURL": server_url}),
            text=True,
            capture_output=True,
            timeout=15,
            check=False,
        )
        if out.returncode != 0 or not out.stdout.strip():
            return None
        data = json.loads(out.stdout)
        u = (data.get("Username") or "").strip()
        if u and u != "<token>":
            return u
    except Exception:
        return None
    return None

def main():
    path = os.environ.get("_DOCKER_JSON", "")
    if not path:
        sys.exit(1)
    with open(path) as f:
        cfg = json.load(f)

    auths = cfg.get("auths") or {}
    for key in (
        "https://index.docker.io/v1/",
        "https://hub.docker.com/",
        "https://docker.io",
        "docker.io",
    ):
        entry = auths.get(key) or {}
        auth = entry.get("auth")
        if not auth:
            continue
        try:
            raw = base64.b64decode(auth).decode("utf-8", errors="replace")
            user = raw.split(":", 1)[0].strip()
            if user and user not in ("<token>", ""):
                print(user)
                return
        except Exception:
            pass

    helpers = cfg.get("credHelpers") or {}
    creds_store = cfg.get("credsStore")
    server_urls = [
        "https://index.docker.io/v1/",
        "https://hub.docker.com/",
        "docker.io",
    ]

    for url in server_urls:
        for server_key, helper in helpers.items():
            if "docker.io" in server_key or "hub.docker" in server_key:
                u = helper_user(helper, url)
                if u:
                    print(u)
                    return

    if creds_store:
        for url in server_urls:
            u = helper_user(creds_store, url)
            if u:
                print(u)
                return

    sys.exit(1)

if __name__ == "__main__":
    main()
PY
}

if [[ -z "${DOCKERHUB_USER:-}" ]]; then
  if DETECTED="$(detect_dockerhub_user_from_config 2>/dev/null)"; then
    export DOCKERHUB_USER="${DETECTED}"
    echo "Detected DOCKERHUB_USER=${DOCKERHUB_USER} from Docker config."
  fi
fi

if [[ -z "${DOCKERHUB_USER:-}" ]]; then
  echo "ERROR: Set DOCKERHUB_USER to your Docker Hub username, e.g.:" >&2
  echo "  export DOCKERHUB_USER=isammalik" >&2
  exit 1
fi

ML_IMAGE="${DOCKERHUB_USER}/cardiacseg-ml-api:latest"
WEB_IMAGE="${DOCKERHUB_USER}/cardiacseg-rails-app:latest"

echo "==> Ensuring buildx builder: ${BUILDER_NAME}"
if ! docker buildx inspect "${BUILDER_NAME}" >/dev/null 2>&1; then
  docker buildx create --name "${BUILDER_NAME}" --driver docker-container --use
else
  docker buildx use "${BUILDER_NAME}"
fi
docker buildx inspect --bootstrap >/dev/null

echo "==> Building & pushing ${ML_IMAGE}"
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  --push \
  --provenance=false \
  -t "${ML_IMAGE}" \
  -f "${APPLICATION_DIR}/Dockerfile.ml" \
  "${APPLICATION_DIR}"

echo "==> Building & pushing ${WEB_IMAGE}"
docker buildx build \
  --platform linux/amd64,linux/arm64 \
  --push \
  --provenance=false \
  -t "${WEB_IMAGE}" \
  -f "${APPLICATION_DIR}/Dockerfile" \
  "${APPLICATION_DIR}"

echo ""
echo "Pushed:"
echo "  ${ML_IMAGE}"
echo "  ${WEB_IMAGE}"
echo ""
echo "Docker Hub — set Visibility to Public (so anonymous docker pull works):"
echo "  https://hub.docker.com/repository/docker/${DOCKERHUB_USER}/cardiacseg-ml-api/settings"
echo "  https://hub.docker.com/repository/docker/${DOCKERHUB_USER}/cardiacseg-rails-app/settings"
echo ""
echo "Pull and run:"
echo "  export DOCKERHUB_USER=${DOCKERHUB_USER}"
echo "  docker compose -f docker-compose.hub.yml pull && docker compose -f docker-compose.hub.yml up"
