# Deploying the fraud decision API + dashboard

Same-origin app: FastAPI serves the dashboard at `/dashboard/` (no CORS needed). Single worker process.

## What was verified (and what was not)
| Check | Status |
|---|---|
| `pytest` (31 tests: API, auth, schemas, determinism, artifact hashes, readiness, demo mode, CORS, leakage, artifact loading without research packages) | **passed**, 0 warnings (`docs/test_results.txt`) |
| App in a clean venv built **only** from `requirements-app.txt` (29 packages; no torch/xgboost/catboost/shap/pyarrow), served by uvicorn on `$PORT` in production mode, curl + real headless-Chromium run (desktop 1280px and mobile 390px: 0 console errors, 0 failed requests, 0 px horizontal overflow) | **passed** |
| `docker build`, `docker compose up`, container HEALTHCHECK, non-root run, PostgreSQL | **NOT run**: no container runtime or Postgres in the build environment. Dockerfile/compose/render YAML parse and use only paths/commands exercised above, but treat the first real build as untested. |
| Render deployment | **not performed** (needs your Render account); `render.yaml` is unverified against Render's current plan names |

## Local (Docker)
```bash
cp .env.example .env                 # set API_KEY and POSTGRES_PASSWORD (e.g. openssl rand -hex 32)
docker compose up --build -d         # API + PostgreSQL, volumes: pgdata (predictions/labels), apidata (scored CSVs)
curl localhost:8000/health           # {"status":"ok","checks":{...}}
open http://localhost:8000/dashboard/   # paste the API key, click Connect
docker compose logs -f api ; docker compose down      # (add -v to also delete data volumes)
```
Single container without Postgres (SQLite inside the container, lost when the container is removed unless you mount `/srv/data`):
```bash
docker build -t fraud-platform .
docker run -d -p 8000:8000 -e APP_ENV=production -e API_KEY=$(openssl rand -hex 32) \
  -e DATABASE_URL=sqlite:////srv/data/app.db -v fraud_data:/srv/data fraud-platform
```
Without Docker: `python -m venv .venv && . .venv/bin/activate && pip install -r requirements-app.txt && API_KEY=dev uvicorn app.main:app`

## Smoke test any deployment
```bash
B=https://YOUR-URL; K="X-API-Key: YOUR_KEY"
curl -s $B/health ; curl -s $B/model-card | head -c 300
curl -s -X POST $B/predict -H "$K" -H 'content-type: application/json' -d '{"features":{"TransactionAmt":120.0}}'   # valid: missing features use training medians
curl -s -X POST $B/predict -H "$K" -H 'content-type: application/json' -d '{"features":{"bogus":1,"TransactionAmt":5}}'  # 422 unknown feature
curl -s -o /dev/null -w "%{http_code}\n" -X POST $B/predict -H 'content-type: application/json' -d '{"features":{"TransactionAmt":5}}'  # 401 no key
```

## Cloud: Render (via GitHub)
1. Push this repo to GitHub (it is currently **private**; Render can deploy private repos after you authorise its GitHub app).
2. Render dashboard -> **New -> Blueprint** -> pick the repo. `render.yaml` creates the Docker web service and a managed Postgres, and wires `DATABASE_URL` (postgres:// URLs are normalised to `postgresql+psycopg2://` by the app).
3. Open the service -> Environment: copy the generated `API_KEY` (used as the `X-API-Key` header and in the dashboard).
4. Wait for the health check (`/health`) to turn green, then run the smoke test above against the `onrender.com` URL.
Other hosts (Railway, Fly.io, any Docker host) can run the same image: set the variables below, provide `PORT` if the host does (the CMD honours it), and point the health check at `/health`.

## Environment variables (set in the cloud dashboard; never commit values)
| Variable | Required | Purpose |
|---|---|---|
| `APP_ENV` | yes (`production`) | production refuses to start with the default API key |
| `API_KEY` | **yes, secret** | value clients send as `X-API-Key` |
| `DATABASE_URL` | yes | managed Postgres URL (Render injects it); omit for local SQLite |
| `RATE_LIMIT_PER_MIN` | no (120) | per key (or client IP), in-process, per replica |
| `LOG_LEVEL` | no (INFO) | |
| `CORS_ORIGINS` | no (empty) | comma-separated origins; empty = same-origin only |
| `DEMO_MODE` | no (false) | true: read-only GET routes (metrics, monitoring, results) need no key; scoring and label routes still do |
| `MAX_UPLOAD_MB`, `MAX_BATCH_ROWS` | no | batch limits (40 MB / 50,000 rows) |
| `DATA_DIR` | no | scored-batch CSV directory (`/srv/data` in the image, `/tmp/batches` in render.yaml) |
| `PORT` | set by host | listen port (default 8000) |
`/health` and `/model-card` are public by design; everything else needs the key (except GET routes in `DEMO_MODE`).

## Caveats
- **Persistence:** SQLite inside a container is ephemeral on most hosts; use managed Postgres for predictions/labels. Scored-batch download files are on local disk (ephemeral on Render without a paid disk): download them promptly.
- **Free tiers:** instances sleep when idle, so the first request after idle has a cold start (image start + model load; measure it on your host). Free Postgres instances may expire.
- **Scaling:** the rate limiter and latency counters are in-process, so run one worker per replica; with several replicas limits apply per replica.
- **Latency:** about 80-120 ms per single prediction on the build machine (pandas pre-processing of 456 columns + DB write); batch about 8,000 rows/s.
- **Model:** research demonstration trained on public IEEE-CIS data with assumed costs; not validated for real decisions. Artifacts in `models/` are joblib pickles: only deploy files you built.
- **Sandbox:** the labelled sample bank (`models/samples.json`) is not distributed (data licence), so deployments use manual-entry mode; run `make export` locally to rebuild it for local demos.
- **Proxies:** behind a proxy, set uvicorn `--proxy-headers`/`FORWARDED_ALLOW_IPS` if you rely on per-IP limits for unauthenticated traffic.
