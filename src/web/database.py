"""Postgres database connection and initialization."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

import psycopg
import psycopg.rows

from .config import settings

# ── connection management ──────────────────────────────────────────────────


def _dsn() -> str:
    return (
        f"host={settings.postgres_host} port={settings.postgres_port} "
        f"user={settings.postgres_user} password={settings.postgres_password} "
        f"dbname={settings.postgres_db}"
    )


def get_connection() -> psycopg.Connection:
    """Get a new Postgres connection (for use in context managers).

    Uses dict_row so the `row["col"]` access patterns used throughout the
    app keep working unchanged.
    """
    return psycopg.connect(_dsn(), row_factory=psycopg.rows.dict_row)


@contextmanager
def get_db():
    """Context manager yielding a connection with auto-commit on success."""
    conn = get_connection()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ── schema ─────────────────────────────────────────────────────────────────

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    id              SERIAL PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    path            TEXT NOT NULL,
    remote_path     TEXT,
    num_classes     INTEGER NOT NULL DEFAULT 0,
    is_upload       INTEGER NOT NULL DEFAULT 0,
    is_ready        INTEGER NOT NULL DEFAULT 0,
    description     TEXT DEFAULT '',
    created_at      TEXT NOT NULL DEFAULT to_char(now(), 'YYYY-MM-DD HH24:MI:SS')
);

CREATE TABLE IF NOT EXISTS device_configs (
    id              SERIAL PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    lookup_csv      TEXT,
    constraint_column TEXT,
    display_name    TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS jobs (
    id              SERIAL PRIMARY KEY,
    dataset_id      INTEGER NOT NULL REFERENCES datasets(id),
    device_type     TEXT NOT NULL DEFAULT 'jetson_gpu',
    budget          REAL NOT NULL,
    metric          TEXT NOT NULL DEFAULT 'analytic_ssr_exp_proj_dw_mean',
    aggregate       TEXT NOT NULL DEFAULT 'sum',
    epochs          INTEGER NOT NULL DEFAULT 100,
    warmup          INTEGER NOT NULL DEFAULT 5,
    batch_size      INTEGER NOT NULL DEFAULT 64,
    workers         INTEGER NOT NULL DEFAULT 4,
    lr             REAL NOT NULL DEFAULT 0.1,
    gpu             INTEGER NOT NULL DEFAULT 0,
    max_iters       INTEGER,
    structure_str   TEXT,
    tapis_job_uuid  TEXT,
    status          TEXT NOT NULL DEFAULT 'pending',
    error_message   TEXT,
    best_val_acc    REAL,
    output_path     TEXT,
    save_dir        TEXT,
    search_score    REAL,
    search_constraint REAL,
    search_flops    REAL,
    search_params   REAL,
    submitted_by    TEXT,
    created_at      TEXT NOT NULL DEFAULT to_char(now(), 'YYYY-MM-DD HH24:MI:SS'),
    started_at      TEXT,
    finished_at     TEXT
);
"""

# Columns added after the initial schema; applied to pre-existing databases
# that were created before these columns existed.
_JOBS_MIGRATION_COLUMNS = {
    "search_score": "REAL",
    "search_constraint": "REAL",
    "search_flops": "REAL",
    "search_params": "REAL",
    "max_iters": "INTEGER",
    # UUID of the Tapis job doing the training. Persisted so a service restart
    # can re-attach to jobs still running on the HPC system.
    "tapis_job_uuid": "TEXT",
    # Tapis username of the submitter, whose login the training job runs
    # with. NULL for jobs submitted before this existed.
    "submitted_by": "TEXT",
    # A training longer than one Expanse job continues in new ones: which
    # one it is on (1, 2, ...; tapis_job_uuid is that job's), and how many
    # epochs it has done, as last read (nas_runner).
    "train_part": "INTEGER",
    "epochs_done": "INTEGER",
    # The training's estimated time on Expanse (services/training_time.py),
    # in hours; NULL when it couldn't be estimated.
    "estimated_hours": "REAL",
    # The Tapis state of the training's current Expanse job (QUEUED,
    # RUNNING, ...), as last seen.
    "remote_state": "TEXT",
}

_DATASETS_MIGRATION_COLUMNS = {
    # Path to this dataset on the Tapis execution system. Datasets without one
    # cannot be trained remotely — this container's paths do not exist there.
    "remote_path": "TEXT",
    # Tapis username of whoever uploaded the dataset; only they may delete it.
    # NULL for pre-configured datasets and for uploads made before this existed.
    "uploaded_by": "TEXT",
    # Progress of an upload: 'uploading' (resumable uploads, see
    # resumable_uploads.py) and 'checking', then copying it to Expanse so it
    # can be trained: 'copying', 'ready', 'deleting' or 'failed' (reason in
    # copy_error). NULL for pre-configured datasets, uploads made before this
    # existed, and uploads when Tapis is disabled.
    "copy_status": "TEXT",
    "copy_error": "TEXT",
    # When an upload failed; failed uploads are removed a while after that
    # (dataset_service.remove_failed_uploads). NULL for a failed delete.
    "failed_at": "TIMESTAMPTZ",
    # The Tapis job copying the upload to Expanse, or deleting it from there
    # ('deleting'), so a restart can pick it up again.
    "remote_job_uuid": "TEXT",
    # How many images train/ holds, for the training-time estimate. NULL for
    # uploads made before this existed.
    "train_images": "INTEGER",
}


def _migrate_table(conn: psycopg.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {
        row["column_name"]
        for row in conn.execute(
            "SELECT column_name FROM information_schema.columns WHERE table_name = %s",
            (table,),
        )
    }
    for column, col_type in columns.items():
        if column not in existing:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {col_type}")


def _migrate_jobs_table(conn: psycopg.Connection) -> None:
    _migrate_table(conn, "jobs", _JOBS_MIGRATION_COLUMNS)


def _migrate_datasets_table(conn: psycopg.Connection) -> None:
    _migrate_table(conn, "datasets", _DATASETS_MIGRATION_COLUMNS)


def init_db() -> None:
    """Create tables and seed initial data.  Idempotent."""
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    for d in (settings.uploads_dir, settings.checkpoints_dir, settings.models_dir):
        d.mkdir(parents=True, exist_ok=True)

    with get_db() as conn:
        conn.execute(_SCHEMA_SQL)
        _migrate_jobs_table(conn)
        _migrate_datasets_table(conn)

        for dc in settings.device_configs:
            conn.execute(
                "INSERT INTO device_configs (name, lookup_csv, constraint_column, display_name) "
                "VALUES (%s, %s, %s, %s) ON CONFLICT (name) DO NOTHING",
                (dc["name"], dc["lookup_csv"], dc["constraint_column"], dc["display_name"]),
            )

        for ds in settings.preconfigured_datasets:
            conn.execute(
                "INSERT INTO datasets (name, path, remote_path, num_classes, is_upload, is_ready, description) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s) ON CONFLICT (name) DO NOTHING",
                (ds["name"], ds["path"], ds.get("remote_path"), ds["num_classes"],
                 ds["is_upload"], ds["is_ready"], ds["description"]),
            )
            # The configuration is the source of truth for where a built-in
            # dataset is on Expanse, which can change between deployments
            # (ON CONFLICT DO NOTHING above keeps an existing row as it was).
            # With remote training on, one that isn't on Expanse isn't offered.
            ready = ds["is_ready"]
            if settings.tapis_enabled:
                from .services.tapis_service import dataset_job_uuid
                ready = 1 if dataset_job_uuid(ds.get("remote_path")) else 0
            from .services.dataset_service import count_train_images
            conn.execute(
                "UPDATE datasets SET remote_path=%s, is_ready=%s, train_images=%s "
                "WHERE name=%s AND is_upload=0",
                (ds.get("remote_path"), ready, count_train_images(Path(ds["path"])), ds["name"]),
            )
