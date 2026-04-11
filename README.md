# CardiacSeg (Daniyal dissertation repo)

The runnable application code lives in **`application/`** (Rails + `application/ml/`). **Docker Compose files are at this repository root** so paths line up with `build.context: ./application`.

Detailed setup, training, and API docs: [application/README.md](application/README.md).

---

## Docker

### Prerequisites

- [Docker](https://docs.docker.com/get-docker/) with Compose v2 (`docker compose`).

### Local build (from this directory)

```bash
docker compose up --build
```

- **Web:** http://localhost:3000  
- **ML API:** http://localhost:5000  

The web container uses **named volumes** for `db/` and `storage/`. A database file created only at **image build time** would be hidden when the volume mounts an empty directory, so the Rails image runs **`bin/docker-entrypoint-web.sh`**, which executes `rails db:prepare` before Puma starts.

Set a real secret for anything beyond local smoke tests:

```bash
export SECRET_KEY_BASE="$(openssl rand -hex 64)"
docker compose up --build
```

### Pull pre-built images from Docker Hub

Images are tagged `cardiacseg-ml-api` and `cardiacseg-rails-app` under **your** Docker Hub namespace. Set your username (example: `isammalik`):

```bash
export DOCKERHUB_USER=isammalik
docker compose -f docker-compose.hub.yml pull
docker compose -f docker-compose.hub.yml up
```

For **anonymous** `docker pull` to work, each repository must be **Public** on Docker Hub (see links printed by the push script below).

### Build and push multi-arch images (maintainers)

From the repository root:

```bash
export DOCKERHUB_USER=isammalik   # optional if detectable from ~/.docker/config.json
./bin/push-dockerhub.sh
```

This uses **buildx** with `linux/amd64` and `linux/arm64`, `--push`, and `--provenance=false`. The script prints **Settings** URLs reminding you to set **Visibility → Public** on:

- `https://hub.docker.com/repository/docker/${DOCKERHUB_USER}/cardiacseg-ml-api/settings`
- `https://hub.docker.com/repository/docker/${DOCKERHUB_USER}/cardiacseg-rails-app/settings`

### Optional checks

```bash
docker compose config
DOCKERHUB_USER=isammalik docker compose -f docker-compose.hub.yml config
```

---

## Layout

| Path | Purpose |
|------|---------|
| `application/` | Rails app, `Dockerfile`, `Dockerfile.ml`, `ml/` Python package |
| `docker-compose.yml` | Local **build** (`build:`) |
| `docker-compose.hub.yml` | **Pull-only** (`image:` + `${DOCKERHUB_USER:?…}`) |
| `bin/push-dockerhub.sh` | Multi-arch buildx push to Docker Hub |

Training weights under `application/ml/checkpoints/*.pth` are tracked with **Git LFS** (GitHub file limit). After `git clone`, run `git lfs pull` (with [Git LFS](https://git-lfs.github.com/) installed) to fetch the U-Net checkpoints. Other generated data (`application/ml/data/processed/`, etc.) can be committed when small; the full ACDC corpus under `ml/data/acdc/` remains gitignored—see `.gitignore`.
