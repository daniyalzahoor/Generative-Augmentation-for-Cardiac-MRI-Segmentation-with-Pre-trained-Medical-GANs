# Daniyal — CardiacSeg monorepo

The Rails app and Python ML stack live under **`application/`**. Full documentation (setup, Docker, API) is in **[application/README.md](application/README.md)**.

**Docker (from this directory):**

```bash
docker compose up --build
```

**Docker Hub pulls:**

```bash
export DOCKERHUB_USER=isammalik
docker compose -f docker-compose.hub.yml pull && docker compose -f docker-compose.hub.yml up
```

See `application/README.md` for `bin/push-dockerhub.sh`, volumes, and database entrypoint behaviour.
