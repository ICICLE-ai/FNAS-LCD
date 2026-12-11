# Developing FNAS-LCD

How to run FNAS-LCD yourself, its command-line pipeline, its configuration and
the code's layout. For using the hosted service, see the main `README.md`; for
how the service is put together, `architecture.md` in this folder; for running
it as an ICICLE pod, `deployment.md`.

## Run the web service with Docker Compose

**Prerequisites:** Docker installed and running (`docker --version` works).

1. From the repo root, start the full stack (app + Postgres + object storage):
   ```bash
   docker compose up --build -d
   docker compose ps   # all three services should show Up / healthy
   ```
2. Open `http://localhost:8000` in a browser.
3. Submitting a job needs a Tapis login, which the app reads from an
   `X-Tapis-Token` cookie (on an ICICLE pod, its login sets it). Locally, log in
   at https://icicleai.tapis.io/v3/oauth2/webapp, copy the access token it shows,
   and add it in your browser as a cookie named `X-Tapis-Token` for `localhost`.
4. On the **Search** page, pick the bundled toy dataset (100 classes), a target device
   (e.g. "Jetson GPU"), and a latency budget in milliseconds (e.g. `20`), then submit.
5. You'll land back on the dashboard with a "Submitted job #N" confirmation. Click
   through to the job page to watch it move live through
   `searching → training → exporting → completed` (status updates every second).
6. Once completed, click **Download Model (.pt)** to get the exported TorchScript model.

With `TAPIS_ENABLED=0` (Docker Compose's default), training is skipped and the
model is exported untrained; see [Remote training](#remote-training-tapis).

## Run the web service outside Docker
```bash
uv sync
POSTGRES_HOST=localhost POSTGRES_PORT=5432 ... \
S3_ENDPOINT_URL=http://localhost:9000 ... \
uv run python -m src.web.main --port 8000
```
The app reads all database and object-storage connection info from environment
variables (`POSTGRES_HOST/PORT/USER/PASSWORD/DB`, `S3_ENDPOINT_URL/ACCESS_KEY/SECRET_KEY/BUCKET`)
— point them at any reachable Postgres and S3-compatible endpoint. See `.env.example`
for the full list and the defaults used by `docker-compose.yml`.

## Run a search from the command line

**Prerequisites:** [`uv`](https://docs.astral.sh/uv/) installed.

```bash
uv sync
uv run python -m src.pipeline.interactive
```
This prompts for a dataset path (defaults to the bundled toy dataset), a latency
budget, epoch count, and output path, then runs search → train → export end to end,
on this machine.

To run it non-interactively (scriptable):
```bash
uv run python -m src.pipeline.auto_nas \
    --data-dir /path/to/imagefolder \
    --latency-budget-ms 20 \
    --output model.pt \
    --epochs 100 \
    --gpu 0
```
The dataset must be in **ImageFolder format**: a directory with `train/` and `val/`
subfolders (and optionally `test/`), one class per subdirectory.

## Uploads and the API

The upload page sends a dataset in pieces with
[tus-js-client](https://github.com/tus/tus-js-client), so an upload survives dropped
connections; one that stops can be continued for a day by choosing the same file again
in the same browser. The service then checks the archive (no absolute paths, `..`, links
or special files, and it must fit in the free disk space), extracts it, and checks that
`train/`, `val/` and (if present) `test/` hold the same class folders, each with images,
as training needs, and counts the training images for the training-time estimate. Failed
uploads are removed after two days. Scripts can upload in one request instead, with
`POST /api/datasets/upload`. Only a dataset's uploader, and the admins in `ADMIN_USERS`
(`src/web/config.py`), can see it and search, train with or delete it, on the site and on
Expanse. A dataset can be deleted (`DELETE /api/datasets/{id}`) only while no job has
used it.

Jobs can be submitted with `POST /api/jobs` too; see `/docs` on a running service.

## Remote training (Tapis)
Training runs as a real GPU job on SDSC Expanse via
[Tapis](https://tapis-project.org/), not in this container. With
`TAPIS_ENABLED=0` (the default), nothing runs on Expanse: jobs skip training
and export an untrained model. With `TAPIS_ENABLED=1` (see `.env.example` for
the related settings):

- Each user's jobs are submitted with their own Tapis login, the token in
  their `X-Tapis-Token` cookie. Each user's newest token is kept in memory
  only, to track their jobs.
- A training that Expanse's time limit stops (800 minutes;
  `TAPIS_MAX_MINUTES` can only lower it) continues in a new job, from the
  checkpoint of its last epoch, until all its epochs are done.
- Since tokens last only a few hours, the service keeps a user's login while
  their training runs, if they allow it: a refresh token of its own OAuth
  client (`TAPIS_CLIENT_ID`/`TAPIS_CLIENT_KEY`, registered with
  `tapis/register_client.py`), in memory only. Without one, work waits for the
  user's next visit. The service doesn't start without the client's settings.
- After the search, the service estimates the training time
  (`src/web/services/training_time.py`) and refuses a training expected to
  take longer than `MAX_TRAINING_DAYS` (7, in `src/web/config.py`).
- Jobs run through the two Tapis apps in `tapis/`, which must be registered
  (see `tapis/README.md`). On Expanse they run as a shared account, so other
  ICICLE users can read the data there.
- Tapis downloads each uploaded dataset from a temporary link under
  `PUBLIC_URL` (`/upload-links/...`), so that path must be reachable without
  logging in.
- Expanse runs at most 10 of a user's jobs at a time per queue, and SDSC
  deletes datasets 90 days after they're uploaded. The site shows these
  limits.

**Hosted behind a login portal (e.g. an ICICLE pod).** If the platform
logs users in and passes their Tapis token to the app as an `X-Tapis-Token`
cookie, set `REQUIRE_TAPIS_TOKEN=1`. Every page and API route except
`/health`, `/static` and the upload links then requires a valid token
(checked against Tapis). Leave it `0` (the default) for local use.

Datasets must exist on Expanse: this container's own dataset paths mean
nothing there. Uploaded datasets are copied there automatically. A built-in
dataset is offered for training only if it names its location on Expanse
with `remote_path` in `src/web/config.py`; for the toy dataset, set
`TOY_DATASET_REMOTE_PATH` to the dataset folder of an upload of it.

## Persist data across container restarts
`docker compose down` stops containers but keeps the named volumes (Postgres data,
object storage, dataset uploads/checkpoints) — `docker compose up` afterward picks up
right where you left off. Use `docker compose down -v` for a full wipe.

## Pipeline stages
1. **Search** (`src/enumeration/`, `src/scoring/`) — given a latency budget and a
   dataset's class count, enumerate architectures stage by stage, keeping a frontier of
   the best-scoring candidates per latency bucket, until a full architecture (stem →
   4 stages → classifier head) is assembled under budget.
2. **Train** — the original recipe (auto_augment, random_erase, mixup, label smoothing,
   cosine LR with warmup) trains the selected architecture. The CLI
   (`src.pipeline.auto_nas`) trains locally; the web service submits real jobs to
   SDSC Expanse through Tapis and polls them to completion (see
   [Remote training](#remote-training-tapis)) — with `TAPIS_ENABLED=0` it instead
   exports a freshly-initialized (untrained) model, for demo/deployment-validation
   purposes.
3. **Export** — the trained (or freshly-initialized, with `TAPIS_ENABLED=0`) model is
   traced and saved as a TorchScript `.pt` file.

## Web service architecture
FastAPI app (`src/web/`), server-rendered Jinja2 templates (no frontend build step),
Postgres for job/dataset metadata, S3-compatible object storage for exported models
(MinIO locally; a config change, not a code change, points it at real S3/ICICLE
storage later). Jobs run in a background thread per submission, with the UI polling
`/api/jobs/{id}/status` every second for live updates. See `architecture.md` for more.

## Repository layout
- `src/pipeline/` — CLI entrypoints (`auto_nas.py`, `interactive.py`)
- `src/enumeration/`, `src/scoring/` — frontier search and analytic scoring core
- `src/model/` — PlainNet/MasterNet architecture definitions
- `src/DataLoader/` — ImageFolder dataset loading
- `src/training/` — trainer (`timm_trainer.py`) and the entry point of the jobs on
  Expanse (`expanse_job.py`)
- `src/web/` — the FastAPI web service (UI + JSON API)
- `tapis/` — the Tapis apps the jobs on Expanse run through, and the scripts that
  register them and the service's login client
- `data/block_lookup/` — precomputed per-block cost/score lookup table
- `data/toy_dataset/` — small bundled ImageFolder dataset for smoke testing
- `docs/` — this guide, the architecture, and the ICICLE deployment
