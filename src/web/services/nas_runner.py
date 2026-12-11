"""NAS pipeline runner — executes a job end-to-end (search → train → export).

Called from a background thread by job_manager. Each step updates the job
row in Postgres so the web UI can poll for progress.
"""

from __future__ import annotations

import datetime
import re
import sys
import threading
import time
from pathlib import Path

# ── path setup (must come before local imports that touch PlainNet) ────────
_PROJ = Path(__file__).resolve().parents[2]
for _p in (str(_PROJ), str(_PROJ / "model"), str(_PROJ / "utils")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from ..config import settings
from ..database import get_connection


def _safe_filename_part(name: str | None, fallback: str = "anonymous") -> str:
    """Sanitize a Tapis username for use in a filename / S3 object key."""
    if not name:
        return fallback
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name).strip("_")
    return cleaned or fallback


def _write_structure(save_dir: Path, structure_str: str) -> Path:
    """Record the architecture next to the exported model, for reference.

    Duplicates pipeline.auto_nas._write_structure rather than importing it:
    auto_nas imports torch at module scope, and pulling that into the web
    application's import graph for a three-line file write is not worth it now
    that training happens remotely. torch is only needed on the legacy export
    fallback below, where it is imported inside the function.
    """
    structure_txt_path = save_dir / "structure.txt"
    structure_txt_path.write_text(structure_str + "\n", encoding="utf-8")
    return structure_txt_path


def _export_fresh_model(structure_str: str, num_classes: int, output_path: Path,
                         input_image_size: int = 224) -> None:
    """Build the searched architecture with freshly-initialized weights and
    export it directly to TorchScript — no training (demo mode)."""
    import torch
    from Masternet import MasterNet  # noqa: E402

    model = MasterNet(plainnet_struct=structure_str, num_classes=num_classes, no_create=False)
    model.init_parameters(method="xavier")
    model.eval()

    dummy = torch.randn(1, 3, input_image_size, input_image_size)
    with torch.no_grad():
        traced = torch.jit.trace(model, dummy)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output_path))


def _export_trained_model(structure_str: str, num_classes: int, checkpoint: Path,
                          output_path: Path, input_image_size: int = 224) -> None:
    """Load trained weights into the searched architecture and TorchScript it.

    Used when the training job returns only a raw checkpoint. Container builds
    that support `--export` emit a ready-made model.pt and this is skipped
    entirely; keeping both paths means the service works against either.
    """
    import torch
    from Masternet import MasterNet  # noqa: E402

    model = MasterNet(plainnet_struct=structure_str, num_classes=num_classes, no_create=False)
    ck = torch.load(str(checkpoint), map_location="cpu", weights_only=False)
    state_dict = ck.get("state_dict", ck)
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if missing or unexpected:
        # Not fatal — but it means the checkpoint and the architecture disagree,
        # which would silently yield a partly-random model.
        print(f"WARNING: checkpoint/architecture mismatch: "
              f"{len(missing)} missing, {len(unexpected)} unexpected keys")
    model.eval()

    dummy = torch.randn(1, 3, input_image_size, input_image_size)
    with torch.no_grad():
        traced = torch.jit.trace(model, dummy)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    traced.save(str(output_path))


def _update_status(job_id: int, **kwargs):
    """Update job row columns. Thread-safe: each call opens its own connection."""
    if not kwargs:
        return

    set_parts = []
    values = []
    for k, v in kwargs.items():
        set_parts.append(f"{k}=%s")
        values.append(v)

    values.append(job_id)

    conn = get_connection()
    try:
        conn.execute(
            f"UPDATE jobs SET {', '.join(set_parts)} WHERE id=%s",
            values,
        )
        conn.commit()
    finally:
        conn.close()


def _load_job(job_id: int) -> dict | None:
    """Load a single job row as a dict."""
    conn = get_connection()
    try:
        row = conn.execute("SELECT * FROM jobs WHERE id=%s", (job_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()


def _fetch_trained_model(username: str, uuid: str, structure_str: str, num_classes: int,
                         save_dir: Path, output_path: Path) -> float | None:
    """Retrieve the trained model from a finished Tapis job, with the newest
    token of the user who submitted it, waiting out Tapis outages
    (tapis_service.read_output).

    Prefers a TorchScript model exported by the training job itself, which
    needs nothing from us. Container builds without that support return only a
    checkpoint, so fall back to rebuilding the architecture and loading the
    weights here.

    Returns the best validation accuracy if the job reported it.
    """
    import json

    from . import tapis_service

    # Preferred: the job exported a ready-to-serve model.
    data = tapis_service.read_output(uuid, username, tapis_service.MODEL_FILE)
    if data:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_bytes(data)
    else:
        # Fallback: raw checkpoint -> rebuild + trace locally.
        data = tapis_service.read_output(uuid, username, tapis_service.CHECKPOINT_FILE)
        if not data:
            raise RuntimeError(
                f"training job {uuid} produced neither {tapis_service.MODEL_FILE} "
                f"nor {tapis_service.CHECKPOINT_FILE}"
            )
        ckpt_path = save_dir / tapis_service.CHECKPOINT_FILE
        ckpt_path.write_bytes(data)
        _export_trained_model(
            structure_str=structure_str,
            num_classes=num_classes,
            checkpoint=ckpt_path,
            output_path=output_path,
        )

    # Metrics are optional: older training containers do not emit them.
    metrics = tapis_service.read_output(uuid, username, tapis_service.METRICS_FILE)
    if not metrics:
        return None
    try:
        parsed = json.loads(metrics)
    except (ValueError, TypeError):
        return None
    (save_dir / tapis_service.METRICS_FILE).write_bytes(metrics)
    acc = parsed.get("best_acc1")
    return float(acc) if acc is not None else None


def _fail(job_id: int, message: str) -> None:
    _update_status(
        job_id,
        status="failed",
        error_message=message,
        finished_at=datetime.datetime.now().isoformat(),
    )


def _flops(job: dict, num_classes: int) -> float:
    """The architecture's FLOPs per image: the search's count or, for an
    architecture given with the job, the model's own (within 0.5% of it)."""
    if job.get("search_flops"):
        return job["search_flops"]
    from Masternet import MasterNet  # noqa: E402

    model = MasterNet(plainnet_struct=job["structure_str"], num_classes=num_classes, no_create=True)
    return model.get_FLOPs(224)


def _too_long(job_id: int, job: dict, ds_row) -> str | None:
    """Estimate the training's time on Expanse and record it. Returns why
    it's refused if that's longer than settings.max_training_days. Datasets
    uploaded before their images were counted aren't estimated, nor are demo
    runs (max_iters), which train only a few steps."""
    from . import training_time

    if not ds_row["train_images"] or job.get("max_iters"):
        return None
    try:
        flops = _flops(job, ds_row["num_classes"])
    except Exception as e:  # noqa: BLE001
        return f"Couldn't read the architecture: {e}"
    hours = training_time.hours(job["epochs"], ds_row["train_images"], flops)
    _update_status(job_id, estimated_hours=hours)
    limit = settings.max_training_days * 24
    if hours <= limit:
        return None
    most = training_time.max_epochs(ds_row["train_images"], flops, limit)
    return (f"Training {job['epochs']:,} epochs would take about {hours / 24:.1f} days on Expanse "
            f"(a rough estimate), more than the {settings.max_training_days}-day limit for the "
            f"shared allocation. Choose at most {most:,} epochs.")


# How often to read how many epochs a running training job has done, for the
# progress bar on the job page.
_PROGRESS_SECONDS = 300
# When an Expanse job of a training never started (e.g. Expanse's scheduler
# refused it), the minutes to wait before each new try, as for renewing a kept
# login (user_tokens). If the last try doesn't start either, the training fails.
_START_RETRY_MINUTES = (5, 5, 5, 60, 60)


def _progress_recorder(job_id: int, uuid: str, username: str, epochs_done: int | None):
    """For the progress bar on the job page: a callback for
    tapis_service.watch (on_state) that records the state of the training's
    Expanse job `uuid` when it changes and, while the job runs, how many
    epochs the training has done, read every _PROGRESS_SECONDS. Best effort:
    what fails is tried again later, and never stops the training."""
    from . import tapis_service, user_tokens

    last_state, next_read = None, 0.0

    def record(state: str) -> None:
        nonlocal last_state, next_read, epochs_done
        try:
            if state != last_state:
                _update_status(job_id, remote_state=state)
                last_state = state
            if state == "RUNNING" and time.time() >= next_read:
                next_read = time.time() + _PROGRESS_SECONDS
                token = user_tokens.current(username)
                done = tapis_service.epochs_so_far(token, uuid) if token else None
                if done is not None and done > (epochs_done or 0):
                    _update_status(job_id, epochs_done=done)
                    epochs_done = done
        except Exception:  # noqa: BLE001 - progress only
            pass

    return record


def _run_remote_training(job_id: int, job: dict, cancel_event: threading.Event) -> str | None:
    """Train on SDSC Expanse and wait for it. A training that Expanse's time
    limit stops (settings.tapis_max_minutes per job) continues in a new job,
    from the checkpoint of its last epoch, until it finishes. An Expanse job
    that never starts, as when Expanse's scheduler refuses it, is sent again
    a few times (_START_RETRY_MINUTES). Returns the UUID of the job that
    finished it, or None if it failed (in which case the job row is already
    marked failed) or was cancelled.

    Runs with the submitter's own Tapis login (see user_tokens). If their
    token expires, no login of theirs is kept, and they haven't opened
    FNAS-LCD since, this waits for their next visit to go on.
    """
    from . import dataset_service, tapis_service, user_tokens

    conn = get_connection()
    try:
        ds_row = conn.execute(
            "SELECT * FROM datasets WHERE id=%s", (job["dataset_id"],)
        ).fetchone()
    finally:
        conn.close()

    if ds_row is None:
        _fail(job_id, f"Dataset not found: {job['dataset_id']}")
        return None

    submitted_by = job.get("submitted_by")
    if not submitted_by:
        _fail(job_id, "This job has no Tapis login to run with.")
        return None

    uuid = job.get("tapis_job_uuid")
    if not uuid:
        problem = (dataset_service.training_problem(ds_row, submitted_by)
                   or _too_long(job_id, job, ds_row))
        if problem:
            _fail(job_id, problem)
            return None

    part = job.get("train_part") or 1  # which Expanse job of the training
    done = job.get("epochs_done")      # how many epochs it has done, as last read
    resume_from = None
    tries = 0                          # new tries of this Expanse job that never started
    while True:
        if not uuid:
            token = user_tokens.wait_for(submitted_by, cancel_event)
            if token is None:
                return None  # cancelled meanwhile
            try:
                uuid = tapis_service.submit_training(
                    token,
                    submitted_by=submitted_by,
                    name=f"fnas-lcd-{_safe_filename_part(submitted_by)}-job-{job_id}",
                    structure_str=job["structure_str"],
                    num_classes=ds_row["num_classes"],
                    remote_dataset_path=ds_row["remote_path"],
                    epochs=job["epochs"],
                    max_iters=job["max_iters"],
                    batch_size=job["batch_size"],
                    workers=job["workers"],
                    lr=job["lr"],
                    warmup=job["warmup"],
                    resume_from=resume_from,
                )
            except Exception as e:  # noqa: BLE001
                _fail(job_id, f"Training submission failed: {e}")
                return None
            _update_status(job_id, tapis_job_uuid=uuid, train_part=part)

        try:
            state = tapis_service.watch(uuid, submitted_by, stop=cancel_event,
                                        on_state=_progress_recorder(job_id, uuid, submitted_by, done))
        except Exception as e:  # noqa: BLE001
            _fail(job_id, f"Lost contact with the training job {uuid}: {e}")
            return None

        if state is None:  # cancelled (job_manager.cancel): stop the job on Expanse too
            token = user_tokens.current(submitted_by)
            if token:
                try:
                    tapis_service.cancel(token, uuid)
                except Exception:  # noqa: BLE001
                    pass
            return None

        if state == "FINISHED":
            return uuid

        ending = tapis_service.ending(uuid, submitted_by, cancel_event) if state == "FAILED" else None
        if ending == tapis_service.TIME_LIMIT:
            try:
                done = tapis_service.epochs_done(uuid, submitted_by, cancel_event)
            except Exception as e:  # noqa: BLE001
                _fail(job_id, f"Couldn't read how far the training job {uuid} got: {e}")
                return None
            if cancel_event.is_set():
                return None
            if done is None:
                _fail(job_id, f"Training stopped: no epoch finished within one Expanse job "
                              f"({settings.tapis_max_minutes} minutes), so it can't continue "
                              f"in another job.")
                return None
            part += 1
            tries = 0
            _update_status(job_id, epochs_done=done)
            print(f"Job {job_id}: training continues in Expanse job {part} "
                  f"({done} of {job['epochs']} epochs done)", flush=True)
            resume_from, uuid = uuid, None
            continue

        if ending == tapis_service.NOT_STARTED and tries < len(_START_RETRY_MINUTES):
            minutes = _START_RETRY_MINUTES[tries]
            tries += 1
            print(f"Job {job_id}: Expanse job {part} couldn't start; trying again in "
                  f"{minutes} minutes", flush=True)
            if resume_from:
                # Meanwhile, point at the job it continues, so that a restart
                # continues from that job's checkpoints too.
                _update_status(job_id, tapis_job_uuid=resume_from, train_part=part - 1)
            if cancel_event.wait(minutes * 60):
                return None  # cancelled meanwhile
            uuid = None
            continue

        if cancel_event.is_set():  # cancelled while asking how the job ended
            return None
        detail = tapis_service.failure_detail(uuid, submitted_by, state)
        _fail(job_id, f"Training job {state}: {detail}")
        return None


def execute_job(job_id: int, cancel_event: threading.Event):
    """Run all steps: search, train, export.

    Args:
        job_id: Job row ID.
        cancel_event: Set to signal cancellation.
    """
    now = datetime.datetime.now().isoformat()
    _update_status(job_id, status="searching", started_at=now)

    job = _load_job(job_id)
    if job is None:
        return

    # ── Step 1: Search (if no structure provided) ──────────────────────
    if not job["structure_str"]:
        if cancel_event.is_set():
            return

        try:
            from .search_service import run_search

            # Determine constraint column from device_configs
            conn = get_connection()
            dev_row = conn.execute(
                "SELECT * FROM device_configs WHERE name=%s",
                (job["device_type"],),
            ).fetchone()
            ds_row = conn.execute(
                "SELECT * FROM datasets WHERE id=%s", (job["dataset_id"],)
            ).fetchone()
            conn.close()

            if dev_row is None:
                raise RuntimeError(f"Unknown device: {job['device_type']}")
            if ds_row is None:
                raise RuntimeError(f"Dataset not found: {job['dataset_id']}")

            result = run_search(
                lookup_csv=settings.lookup_csv,
                constraint_column=dev_row["constraint_column"],
                num_classes=ds_row["num_classes"],
                budget=job["budget"],
            )

            structure_str = result["structure_str"]
            _update_status(
                job_id,
                structure_str=structure_str,
                search_score=result["score"],
                search_constraint=result["constraint"],
                search_flops=result["flops"],
                search_params=result["params"],
            )
            job["structure_str"] = structure_str

        except Exception as e:
            _update_status(
                job_id,
                status="failed",
                error_message=f"Search failed: {e}",
                finished_at=datetime.datetime.now().isoformat(),
            )
            return

    # ── Step 2: Train ──────────────────────────────────────────────────
    # With Tapis enabled this submits a real GPU training job to the remote
    # HPC system and waits for it. Without it, training is a no-op and the
    # export below produces an untrained model (local/demo behaviour).
    if cancel_event.is_set():
        return

    _update_status(job_id, status="training")

    tapis_uuid = None
    if settings.tapis_enabled:
        tapis_uuid = _run_remote_training(job_id, job, cancel_event)
        if tapis_uuid is None:
            return  # failure already recorded
    else:
        time.sleep(1.5)  # otherwise this status is too brief to ever be seen

    # ── Step 3: Export ───────────────────────────────────────────────────
    if cancel_event.is_set():
        return

    _update_status(job_id, status="exporting")

    # Refresh job after status update
    job = _load_job(job_id)
    save_dir = Path(job["save_dir"])
    save_dir.mkdir(parents=True, exist_ok=True)

    conn = get_connection()
    ds_row = conn.execute(
        "SELECT * FROM datasets WHERE id=%s", (job["dataset_id"],)
    ).fetchone()
    conn.close()
    if ds_row is None:
        raise RuntimeError(f"Dataset not found: {job['dataset_id']}")

    num_classes = ds_row["num_classes"]
    structure_str = job["structure_str"]

    # Keep the structure on disk for reference alongside the export.
    _write_structure(save_dir, structure_str)

    # Export locally first (models_dir is a transient staging spot), then
    # upload to object storage — the DB's output_path stores the object key,
    # not a local path, once storage-backed download is live everywhere.
    submitter = _safe_filename_part(job.get("submitted_by"))
    model_filename = f"{submitter}_job_{job_id}.pt"
    local_output_path = settings.models_dir / model_filename
    object_key = f"models/{model_filename}"

    best_val_acc = None
    try:
        if tapis_uuid is not None:
            best_val_acc = _fetch_trained_model(
                job.get("submitted_by"), tapis_uuid, structure_str, num_classes,
                save_dir, local_output_path,
            )
        else:
            _export_fresh_model(
                structure_str=structure_str,
                num_classes=num_classes,
                output_path=local_output_path,
            )
        from .storage_service import upload_object
        upload_object(local_output_path, object_key)
        local_output_path.unlink(missing_ok=True)
    except Exception as e:
        _update_status(
            job_id,
            status="failed",
            error_message=f"Export failed: {e}",
            finished_at=datetime.datetime.now().isoformat(),
        )
        return

    # ── Done ──────────────────────────────────────────────────────────
    _update_status(
        job_id,
        status="completed",
        output_path=object_key,
        best_val_acc=best_val_acc,
        finished_at=datetime.datetime.now().isoformat(),
    )
